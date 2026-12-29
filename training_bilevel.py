"""
Bilevel training of the TDV regularizer for denoising, with the final QSM recipe (RECIPE below):
our Tweedie pretraining, the alpha/scale fitting and the staged bilevel phase. With no arguments it
trains the blind TDV, with sigma uniform in [10, 40]/255 (the final 2D network, ciego_b). --noise fixed: the authors' fixed noise
(sigma 25.5/255).
"""

import subprocess

import torch
from training_methods import bilevel_training, score_training, bilevel_training_maid
from dataset import get_dataset
from priors import (
    ParameterLearningWrapper,
    WCRR,
    ICNNPrior,
    IDCNNPrior,
    LSR,
    TDV,
    LocalAR,
)
from torchvision.transforms import (
    RandomCrop,
    RandomVerticalFlip,
    Compose,
    RandomHorizontalFlip,
    CenterCrop,
    RandomApply,
    RandomRotation,
)
from operators import get_operator
from dataset.ldm3d import get_ldm3d_train, get_ldm3d_val
import logging
import datetime
import numpy as np
import os
from hyperparameters import get_bilevel_hyperparameters
from training_methods.utils import wandb_min
import argparse

if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"

# The final recipe (each value was measured):
RECIPE = dict(
    version="r2",  # tag in the output names
    # Tweedie (bf16 score step, batch 16): fixed in steps, not epochs (it only sets a stable starting
    # scale; the loss plateaus at ~50k steps). The lr decays to the bilevel's starting lr.
    pretrain_iterations=50000,
    pretrain_lr=(5e-4, 1e-4),  # start, end
    pretrain_val_every=220,  # validation interval of the Tweedie (it does not select: the last iteration is kept)
    pretrain_val_every_3d=2500,  # idem in 3D: validating the 12 volumes of 128^3 is expensive
    scale_init=1.0,  # initial s (log scale)
    fitting="IFT",  # alpha/scale fitting: exact hypergradient (JFB is biased in the scale), AdaBelief
    fitting_tol=1e-4,  # lower-level tolerance of the fitting
    fitting_epochs=5,  # it only sets a stable start: alpha and s stop moving by then, in 2D and 3D
    fitting_lr_decay=0.9,  # per epoch
    # bilevel stages: (epochs, lower-level nmAPG tol, bf16 solver)
    stages=((100, 1e-3, True), (200, 1e-3, False), (20, 1e-4, False)),
    val_every_epochs=25,  # bilevel validation (and at the end); the best one is kept
    sigma_val=(15, 25, 35),  # validation levels (0-255), every phase and both noise modes
)

parser = argparse.ArgumentParser(description="Choosing evaluation setting")
parser.add_argument("--problem", type=str, default="Denoising")
parser.add_argument("--hypergradient", type=str, default="JFB")
parser.add_argument("--regularizer_name", type=str, default="TDV")
# "True"/"False" as text (with type=bool any non-empty text, "False" included, was True)
parser.add_argument("--load_pretrain", type=lambda s: s.lower() in ("true", "1", "yes"), default=False)
parser.add_argument("--load_parameter_fitting", type=lambda s: s.lower() in ("true", "1", "yes"), default=False)
# blind: sigma uniform per sample in [--sigma_min, --sigma_max]/255 in every phase, lmbd = 1 (R is not
# told sigma); fixed: the authors' sigma (the operator's, 25.5/255; hyper_params.score_sigma in the Tweedie)
parser.add_argument("--noise", choices=("blind", "fixed"), default="blind")
parser.add_argument("--sigma_min", type=float, default=10.0)
parser.add_argument("--sigma_max", type=float, default=40.0)
parser.add_argument("--seed", type=int, default=0)
# with Denoising3D (3D TDV, cubes of the LDM-100k brains) too: stop after the Tweedie pretraining
parser.add_argument("--only_pretrain", type=lambda s: s.lower() in ("true", "1", "yes"), default=False)
# 3D: fraction of training cubes that cross the edge of the brain, masked as in the ADMM (Training-TDV's 0.3).
# It goes in the output names (_border30); 0: only cubes inside the brain, the names and data of the first 3D run
parser.add_argument("--border_fraction", type=float, default=0.3)
# go on with an interrupted bilevel from its last validation (<bilevel_prefix>_state.pt)
parser.add_argument("--resume", type=lambda s: s.lower() in ("true", "1", "yes"), default=False)
parser.add_argument("--wandb", choices=("no", "auto", "online", "offline"), default="auto")
inp = parser.parse_args()

torch.manual_seed(inp.seed)
np.random.seed(inp.seed)
torch.backends.cudnn.benchmark = True
blind = inp.noise == "blind"
assert not blind or 0 < inp.sigma_min <= inp.sigma_max
assert not blind or inp.hypergradient != "IFT-MAID", "variable noise is not implemented for MAID"
assert inp.regularizer_name == "TDV", "this script trains the TDV only"
sigma_range = (inp.sigma_min / 255, inp.sigma_max / 255) if blind else None
sigma_val = [s / 255 for s in RECIPE["sigma_val"]]
problem = inp.problem  # Denoising, Denoising3D or CT
is3d = problem == "Denoising3D"
# output names: the noise mode, 3D (with its border cubes) and the seed (the recipe is fixed)
border = f"_border{100 * inp.border_fraction:g}" if inp.border_fraction > 0 else ""
suffix = ((f"_blind{inp.sigma_min:g}-{inp.sigma_max:g}" if blind else "_fixed") + ("_3d" + border if is3d else "")
          + f"_seed{inp.seed}_{RECIPE['version']}")

hypergradient_computation = inp.hypergradient  # IFT or JFB
regularizer_name = inp.regularizer_name  # CRR, WCRR, ICNN, IDCNN, LAR, TDV or LSR
load_pretrain = inp.load_pretrain  # load pretrained weights given that they exist
load_parameter_fitting = (
    inp.load_parameter_fitting or inp.resume
)  # load pretrained weights and learned regularization and scaling parameter


hyper_params = get_bilevel_hyperparameters(regularizer_name, problem)

# Choose Regularizer
if regularizer_name == "CRR":
    reg = WCRR(
        sigma=0.1,
        weak_convexity=0.0,
    ).to(device)
elif regularizer_name == "WCRR":
    reg = WCRR(
        sigma=0.1,
        weak_convexity=1.0,
    ).to(device)
elif regularizer_name == "ICNN":
    reg = ICNNPrior(in_channels=1, channels=32, device=device, kernel_size=5).to(device)
elif regularizer_name == "IDCNN":
    reg = IDCNNPrior(in_channels=1, channels=32, device=device, kernel_size=5).to(
        device
    )
elif regularizer_name == "LAR":
    reg = LocalAR(
        in_channels=1,
        pad=True,
        use_bias=False,
        n_patches=-1,
        reduction="sum",
        output_factor=1 / 142**2,
        pretrained=None,
    ).to(device)
elif regularizer_name == "TDV":
    config = dict(
        in_channels=1,
        num_features=32,
        multiplier=1,
        num_mb=3,
        num_scales=3,
        zero_mean=True,
        k1_norm="spectral_joint",  # joint spectral norm of K1 <= 1
    )
    if is3d:
        # symmetric: a 48^3 training cube is brain up to its faces, and zeros there would be a false edge
        # (the grad of R at a voxel reaches ~85 voxels away)
        config.update(dim=3, pad_mode="symmetric")
    reg = TDV(**config).to(device)
elif regularizer_name == "LSR":
    reg = LSR(
        nc=[32, 64, 128, 256],
        pretrained_denoiser=False,
        alpha=1.0,
        sigma=hyper_params.score_sigma,
    ).to(device)

regularizer = ParameterLearningWrapper(reg, device=device, scale_init=RECIPE["scale_init"])
lmbd = 1.0

logger = logging.getLogger(__name__)
logging.basicConfig(
    filename="log_training_"
    + problem
    + "_"
    + regularizer_name
    + "_bilevel_"
    + hypergradient_computation
    + suffix
    + "_"
    + str(datetime.datetime.now())
    + ".log",
    level=logging.INFO,
    format="%(asctime)s: %(message)s",
)
if not os.path.isdir("weights"):
    os.mkdir("weights")
if not os.path.isdir(f"weights/score_for_{problem}"):
    os.mkdir(f"weights/score_for_{problem}")
if not os.path.isdir(f"weights/score_parameter_fitting_for_{problem}"):
    os.mkdir(f"weights/score_parameter_fitting_for_{problem}")
if not os.path.isdir(f"weights/bilevel_{problem}"):
    os.mkdir(f"weights/bilevel_{problem}")
pretrain_file = f"weights/score_for_{problem}/{regularizer_name}_score_training_for_{problem}{suffix}.pt"
fitting_file = (f"weights/score_parameter_fitting_for_{problem}/{regularizer_name}_fitted_parameters_with_"
                f"{RECIPE['fitting']}_for_{problem}{suffix}.pt")
bilevel_prefix = f"weights/bilevel_{problem}/{regularizer_name}_bilevel_{hypergradient_computation}_for_{problem}{suffix}"
# nothing is overwritten: every output this run will write must not exist yet
for f, written in ((pretrain_file, not load_pretrain and not load_parameter_fitting),
                   (fitting_file, not load_parameter_fitting and not inp.only_pretrain),
                   (bilevel_prefix + ".pt", not inp.only_pretrain),
                   (bilevel_prefix + "_it0.pt", not inp.only_pretrain and not inp.resume)):  # of an interrupted run
    assert not written or not os.path.exists(f), f"{f} exists: not overwritten"
params = 0
for p in regularizer.parameters():
    params += p.numel()
print(params)

logger.info(f"Train {regularizer_name} with {hypergradient_computation} on {problem}")
logger.info(f"The model has {params} parameters")
logger.info("Parameters:")
logger.info(f"{vars(inp)}, recipe: {RECIPE}")
# W&B config: the flags, the recipe, the learning rates and the code version (commit; "+" if modified)
try:
    _commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    _dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True,
                            text=True).stdout.strip()
    _commit += "+" if _dirty else ""
except Exception:
    _commit = "?"
wandb_config = {**vars(inp), **{f"recipe/{k}": v for k, v in RECIPE.items()}, "commit": _commit,
                "fitting_lr": hyper_params.fitting_lr, "lr": hyper_params.lr, "parameters": params}
logger.info(
    f"load_pretrain: {load_pretrain}, load_parameter_fitting: {load_parameter_fitting}, score_sigma: {hyper_params.score_sigma}"
)
logger.info(
    f"adabelief: {hyper_params.adabelief}, fitting_lr: {hyper_params.fitting_lr}, lr: {hyper_params.lr}"
)
logger.info(
    f"jacobian_regularization: {hyper_params.jacobian_regularization}, jacobian_regularization_parameter: {hyper_params.jacobian_regularization_parameter}, lmbd: {lmbd}"
)

physics, data_fidelity = get_operator(problem, device)

rotation_flip_transform = Compose(
    [
        RandomCrop(128),
        RandomHorizontalFlip(p=0.5),
        RandomVerticalFlip(p=0.5),
        RandomApply([RandomRotation((90, 90))], p=0.5),
    ]
)

if problem == "Denoising":
    train_dataset = get_dataset(
        "BSDS500_gray", test=False, transform=rotation_flip_transform
    )

    val_dataset = get_dataset("BSDS500_gray", test=False, transform=CenterCrop(321))
    # splitting in training and validation set
    test_ratio = 0.1
    test_len = int(len(train_dataset) * 0.1)
    train_len = len(train_dataset) - test_len
    train_set = torch.utils.data.Subset(train_dataset, range(train_len))
    if hypergradient_computation == "IFT-MAID":
        train_dataset_MAID = get_dataset("BSDS500_gray", test=False)
        train_set_MAID = torch.utils.data.Subset(train_dataset_MAID, range(train_len))
    pretrain_dataset = train_set
    val_set = torch.utils.data.Subset(val_dataset, range(train_len, len(train_dataset)))
    train_dataloader = torch.utils.data.DataLoader(
        train_set, batch_size=8, shuffle=True, drop_last=True, num_workers=8
    )
    fitting_dataloader = train_dataloader

elif is3d:
    # cubes of 48^3, inside the brain and across its edge, of all the training volumes with a mask, as
    # items (x, M). Sequential reading of an index pool longer than the pretraining: each epoch of the
    # dataset (lote_epoca = batch) is a permutation of the volumes, one cube each, so a batch holds 16
    # different volumes
    PATCH_3D, BATCH_3D, POOL_3D = 48, 16, 2**22  # pool: 2^22 cubes >> 50 000 steps x 16
    pretrain_dataloader = torch.utils.data.DataLoader(
        get_ldm3d_train(PATCH_3D, BATCH_3D, POOL_3D, border_fraction=inp.border_fraction),
        batch_size=BATCH_3D, shuffle=False, drop_last=True, num_workers=8,
    )
    val_set = get_ldm3d_val()  # 12 volumes of 128^3, items (M * (v - c), M)
    # alpha/scale fitting and bilevel: the 2D epoch (45 batches of 8), each one a fresh random draw of cubes
    # from the same pool (indexing the brains again would take minutes)
    FIT_BATCH_3D, FIT_STEPS_3D = 8, 45
    fitting_pool = pretrain_dataloader.dataset
    fitting_dataloader = torch.utils.data.DataLoader(
        fitting_pool, batch_size=FIT_BATCH_3D, drop_last=True, num_workers=8,
        sampler=torch.utils.data.RandomSampler(fitting_pool, num_samples=FIT_BATCH_3D * FIT_STEPS_3D),
    )
    train_dataloader = fitting_dataloader

elif problem == "CT":
    train_dataset = get_dataset("LoDoPaB", test=False)
    pretrain_dataset = get_dataset(
        "LoDoPaB", test=False, transform=rotation_flip_transform
    )
    val_dataset = get_dataset("LoDoPaB", test=False)
    # splitting in training and validation set
    test_ratio = 0.1
    test_len = int(len(train_dataset) * 0.1)
    train_len = len(train_dataset) - test_len
    train_set = torch.utils.data.Subset(train_dataset, range(train_len))
    val_set = torch.utils.data.Subset(val_dataset, range(train_len, len(train_dataset)))
    train_dataloader = torch.utils.data.DataLoader(
        train_set, batch_size=8, shuffle=True, drop_last=True, num_workers=8
    )
    fitting_set = get_dataset("LoDoPaB_val")
    # use smaller dataset for parameter fitting
    fitting_dataloader = torch.utils.data.DataLoader(
        fitting_set, batch_size=5, shuffle=True, drop_last=True, num_workers=8
    )


val_dataloader = torch.utils.data.DataLoader(
    val_set, batch_size=1, shuffle=False, drop_last=True, num_workers=0 if is3d else 8
)
if not is3d:
    pretrain_dataloader = torch.utils.data.DataLoader(
        pretrain_dataset, batch_size=16, shuffle=True, drop_last=True, num_workers=8
    )

if load_pretrain and not load_parameter_fitting:
    regularizer.load_state_dict(torch.load(pretrain_file))
elif not load_parameter_fitting and not hyper_params.pretrain_epochs == 0:
    # our Tweedie pretraining: by iterations, bf16 score step, the noise of the bilevel phase
    for p in regularizer.parameters():
        p.requires_grad_(True)
    if (
        regularizer_name == "IDCNN" and problem == "CT"
    ):  # to ensure that the variational problem has a solution after pretraining, we enforce convexity of the IDCNN in the pretraining
        regularizer.regularizer.icnn2.wz.weight.data.fill_(0)
        regularizer.regularizer.icnn2.wz.weight.requires_grad_(False)
    regularizer.alpha.requires_grad_(hyper_params.pretrain_alpha)
    regularizer.scale.requires_grad_(hyper_params.pretrain_scale)
    pretrain_run = wandb_min.open_run(wandb_config, inp.wandb, name=f"{regularizer_name}_pretrain{suffix}",
                                  project="learnedreg-tdv3d" if is3d else "learnedreg-tdv2d")
    regularizer = score_training.score_training_iterations(
        regularizer,
        pretrain_dataloader,
        val_dataloader,
        RECIPE["pretrain_iterations"],
        sigma=hyper_params.score_sigma,
        sigma_range=sigma_range,
        sigma_val=sigma_val,
        lr=RECIPE["pretrain_lr"][0],
        lr_end=RECIPE["pretrain_lr"][1],
        weight_decay=hyper_params.pretrain_weight_decay,
        device=device,
        val_every_iterations=RECIPE["pretrain_val_every_3d" if is3d else "pretrain_val_every"],
        logger=logger,
        wandb_run=pretrain_run,
        channels_last=True,
        bf16=True,
    )
    wandb_min.close(pretrain_run)
    torch.save(regularizer.state_dict(), pretrain_file)

if inp.only_pretrain:
    raise SystemExit(0)

if load_parameter_fitting:
    regularizer.load_state_dict(torch.load(fitting_file))
else:
    for p in regularizer.parameters():
        p.requires_grad_(False)
    regularizer.alpha.requires_grad_(True)
    regularizer.scale.requires_grad_(True)
    regularizer.alpha.data = regularizer.alpha.data + np.log(
        hyper_params.parameter_fitting_init
    )

    if (
        regularizer_name == "WCRR" and problem == "Denoising"
    ):  # don't tune the regularization parameter for the WCRR to ensure 1-weak convexity, use beta instead
        regularizer.alpha.requires_grad_(False)
        regularizer.regularizer.beta.requires_grad_(True)
    if hyper_params.do_parameter_fitting:
        fit_run = wandb_min.open_run(wandb_config, inp.wandb, name=f"{regularizer_name}_fitting{suffix}",
                                     project="learnedreg-tdv3d" if is3d else "learnedreg-tdv2d")
        regularizer, loss_train, loss_val, psnr_train, psnr_val = bilevel_training(
            regularizer,
            physics,
            data_fidelity,
            lmbd,
            fitting_dataloader,
            val_dataloader,
            epochs=100 if problem == "CT" else RECIPE["fitting_epochs"],
            mode=RECIPE["fitting"],
            lower_level_step_size=1e-1,
            lower_level_max_iter=1500,
            lower_level_tol_train=RECIPE["fitting_tol"],
            lower_level_tol_val=1e-4,
            lr=hyper_params.fitting_lr,
            momentum_optim=(0.5, 0.9),
            adabelief=hyper_params.adabelief,
            reg=False,  # jacobian_regularization,
            reg_para=hyper_params.jacobian_regularization_parameter,
            lr_decay=RECIPE["fitting_lr_decay"],
            device=device,
            verbose=False,
            dynamic_range_psnr=problem == "CT",
            validation_epochs=25 if problem == "CT" else 5,
            logger=logger,
            sigma_range=sigma_range,
            sigma_val=sigma_val,
            wandb_run=fit_run,
        )
        wandb_min.close(fit_run)
    torch.save(regularizer.state_dict(), fitting_file)

# bilevel training: the stages of RECIPE; the lr is constant in the first two and decays to lr/10 over the last.
# 3D: only the first two, so the lr stays constant

per_epoch = len(train_dataloader)
recipe_stages = RECIPE["stages"][:2] if is3d else RECIPE["stages"]
stage_ends = np.cumsum([epochs for epochs, _, _ in recipe_stages]) * per_epoch
stages = [(int(end), tol, bf16) for end, (_, tol, bf16) in zip(stage_ends, recipe_stages)]
for p in regularizer.parameters():
    p.requires_grad_(True)
if regularizer_name == "WCRR":  # fix regularization parameter to ensure 1-weak convexit
    regularizer.alpha.requires_grad_(False)
run = None
if not hypergradient_computation == "IFT-MAID":
    run = wandb_min.open_run(wandb_config, inp.wandb, name=f"{regularizer_name}{suffix}",
                             project="learnedreg-tdv3d" if is3d else "learnedreg-tdv2d")
    regularizer, loss_train, loss_val, psnr_train, psnr_val = bilevel_training(
        regularizer,
        physics,
        data_fidelity,
        lmbd,
        train_dataloader,
        val_dataloader,
        mode=hypergradient_computation,
        lower_level_step_size=1e-1,
        lower_level_max_iter=1500,
        lower_level_tol_val=1e-4,
        lr=hyper_params.lr,
        reg=hyper_params.jacobian_regularization,
        reg_batch=2 if is3d else None,  # 3D: the batch of 8 cubes does not fit in 16 GB at once
        reg_para=hyper_params.jacobian_regularization_parameter,
        device=device,
        verbose=False,
        logger=logger,
        adabelief=hyper_params.adabelief,
        dynamic_range_psnr=problem == "CT",
        sigma_range=sigma_range,
        sigma_val=sigma_val,
        stages=stages,
        lower_lr_from=None if is3d else int(stage_ends[1]),
        val_every_iterations=RECIPE["val_every_epochs"] * per_epoch,
        wandb_run=run,
        channels_last=True,
        savestr=bilevel_prefix,
        resume=inp.resume,
    )
else:
    # Define patch parameters for data augmentation
    regularizer, loss_train, loss_val, psnr_train, psnr_val, _, _, _ = (
        bilevel_training_maid(
            regularizer,
            physics,
            data_fidelity,
            lmbd,
            train_set_MAID,
            PATCH_SIZE=64,
            STRIDE=64,
            SUBSET=hyper_params.subset,
            val_dataloader=val_dataloader,
            epochs=hyper_params.epochs_maid,
            lower_level_step_size=1e-1,
            lower_level_max_iter=1500,
            lower_level_tol_train=hyper_params.eps,
            lower_level_tol_val=1e-4,
            CG_tol=hyper_params.eps,
            lr=hyper_params.alpha,
            lr_decay=0.5,
            device=device,
            precondition=True,  # Use preconditioned upper-level optimization (AdaGrad)
            verbose=True,
            logger=logger,
            validation_epochs=20,
        )
    )

torch.save(regularizer.state_dict(), bilevel_prefix + ".pt")
wandb_min.close(run)
