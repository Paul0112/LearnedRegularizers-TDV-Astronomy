"""
Bilevel training of the TDV regularizer for denoising, with the training plan for QSM (TRAINING_PLAN
below): our Tweedie pretraining, the alpha/scale fitting and the staged bilevel phase. With no arguments
it trains the blind TDV with the noise of tdv/noise.py: by zones and correlated, sigma log-uniform in [10, 40]/255 (3D: [5, 25]).
--noise blind: white noise, one sigma per sample, uniform in [10, 40]/255 (the final 2D network, ciego_b).
--noise fixed: the authors' fixed noise (sigma 25.5/255).
"""

import subprocess

import torch
import qsm_tdv3d
from tdv import score_training, wandb_min
from tdv.bilevel_training import bilevel_training
from tdv.datasets import get_dataset
from tdv.ldm3d import get_ldm3d_train, get_ldm3d_val
from tdv.model import TDV
from tdv.noise import rms
from tdv.operators import get_operator
from tdv.parameter_learning_wrapper import ParameterLearningWrapper
from torchvision.transforms import (
    RandomCrop,
    RandomVerticalFlip,
    Compose,
    RandomHorizontalFlip,
    CenterCrop,
    RandomApply,
    RandomRotation,
)
import logging
import datetime
import numpy as np
import os
import argparse

if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"

# The training plan: what each of the three phases trains, for how long and with which learning rate.
# This is the only place that sets them. The data (crop, batch) and the
# lower-level solver are set where they are used, below.
TRAINING_PLAN = dict(
    version="r2",  # tag in the output names
    adabelief=True,  # optimizer of the fitting and the bilevel (False: Adam)
    sigma_range=(10, 40),  # training noise (0-255) with --noise zones and blind; --sigma_min and --sigma_max override it
    sigma_range_3d=(5, 25),  # in the 3D ADMM (alpha 1.73) the network sees 6 to 13
    sigma_val=(15, 25, 35),  # validation levels (0-255), every phase and every noise mode
    sigma_val_3d=(5, 15, 25),  # inside the training range: the best network is chosen by their mean PSNR
    # 1. Tweedie pretraining (bf16 score step, batch 16): fixed in steps, not epochs (it only sets a stable
    # starting scale; the loss plateaus at ~50k steps). The lr decays to the bilevel's starting lr.
    pretrain_iterations=50000,
    pretrain_lr=(5e-4, 1e-4),  # start, end
    pretrain_weight_decay=0,
    pretrain_val_every=220,  # validation interval of the Tweedie (it does not select: the last iteration is kept)
    pretrain_val_every_3d=2500,  # idem in 3D
    score_sigma=3e-2,  # noise of the Tweedie with --noise fixed (blind: the range of the flags)
    scale_init=1.0,  # initial s (log scale)
    # 2. alpha/scale fitting: only alpha and s are trained
    fitting="IFT",  # exact hypergradient (JFB is biased in the scale)
    fitting_tol=1e-4,  # lower-level tolerance of the fitting
    fitting_epochs=5,  # it only sets a stable start: alpha and s stop moving by then, in 2D and 3D
    fitting_lr=0.005,
    fitting_lr_decay=0.9,  # per epoch
    # 3. bilevel: every parameter, in stages (epochs, lower-level nmAPG tol, bf16 solver). The lr is constant and
    # decays to lr/10 over the last stage
    lr=1e-4,
    jacobian_weight=1e-4,  # weight of the Jacobian regularization of the bilevel
    stages=((100, 1e-3, True), (200, 1e-3, False), (20, 1e-4, False)),
    stages_3d=((25, 1e-3, True), (25, 1e-3, False)),  # no third stage: past epoch 25 the QSM got worse (contexto.md)
    val_every_epochs=25,  # bilevel validation (and at the end); the best one is kept
    val_tol=1e-4,  # nmAPG tol of the fitting and bilevel validations, always in TF32
    # 3D: the first 3 volumes of the list and the tol of the training, more often. With the 12 volumes and 1e-4
    # each validation took from 1 to 3 hours; its PSNR is not comparable with that of the runs before 29-12-2026
    val_every_epochs_3d=5,
    val_volumes_3d=3,
    val_tol_3d=1e-3,
    # ADMM on COSMOS and Sim2 during the bilevel, only reported: with each validation. 3D: ~4 min
    qsm_every_epochs=25,
    qsm_every_epochs_3d=5,
)

parser = argparse.ArgumentParser(description="Choosing evaluation setting")
parser.add_argument("--problem", choices=("Denoising", "Denoising3D"), default="Denoising")
parser.add_argument("--hypergradient", type=str, default="JFB")
parser.add_argument("--regularizer_name", type=str, default="TDV")
# "True"/"False" as text (with type=bool any non-empty text, "False" included, was True)
parser.add_argument("--load_pretrain", type=lambda s: s.lower() in ("true", "1", "yes"), default=False)
parser.add_argument("--load_parameter_fitting", type=lambda s: s.lower() in ("true", "1", "yes"), default=False)
# zones: noise by zones and correlated (tdv/noise.py), sigma log-uniform in [--sigma_min, --sigma_max]/255; blind: white,
# sigma uniform per sample in that range. Both in every phase, with lmbd = 1 (R is not told sigma);
# fixed: the authors' sigma (the operator's, 25.5/255; TRAINING_PLAN["score_sigma"] in the Tweedie)
parser.add_argument("--noise", choices=("zones", "blind", "fixed"), default="zones")
parser.add_argument("--sigma_min", type=float, default=None)  # default: sigma_range of the plan
parser.add_argument("--sigma_max", type=float, default=None)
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
is3d = inp.problem == "Denoising3D"
plan_range = TRAINING_PLAN["sigma_range_3d" if is3d else "sigma_range"]
inp.sigma_min = plan_range[0] if inp.sigma_min is None else inp.sigma_min
inp.sigma_max = plan_range[1] if inp.sigma_max is None else inp.sigma_max

torch.manual_seed(inp.seed)
np.random.seed(inp.seed)
torch.backends.cudnn.benchmark = True
zones = inp.noise == "zones"
blind = inp.noise != "fixed"  # sigma changes and R is not told it
assert not blind or 0 < inp.sigma_min <= inp.sigma_max
assert inp.regularizer_name == "TDV", "this script trains the TDV only"
sigma_range = (inp.sigma_min / 255, inp.sigma_max / 255) if blind else None
sigma_val = [s / 255 for s in TRAINING_PLAN["sigma_val_3d" if is3d else "sigma_val"]]
problem = inp.problem  # Denoising or Denoising3D
# output names: the noise mode, 3D (with its border cubes) the seed and the version of the plan
border = f"_border{100 * inp.border_fraction:g}" if inp.border_fraction > 0 else ""
suffix = ((f"_{inp.noise}{inp.sigma_min:g}-{inp.sigma_max:g}" if blind else "_fixed") + ("_3d" + border if is3d else "")
          + f"_seed{inp.seed}_{TRAINING_PLAN['version']}")

hypergradient_computation = inp.hypergradient  # IFT or JFB
regularizer_name = inp.regularizer_name  # TDV
load_pretrain = inp.load_pretrain  # load pretrained weights given that they exist
load_parameter_fitting = (
    inp.load_parameter_fitting or inp.resume
)  # load pretrained weights and learned regularization and scaling parameter


# Choose Regularizer
if regularizer_name == "TDV":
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

regularizer = ParameterLearningWrapper(reg, device=device, scale_init=TRAINING_PLAN["scale_init"])
lmbd = 1.0

logger = logging.getLogger(__name__)
os.makedirs("resultados/logs", exist_ok=True)  # every output but the weights goes under resultados/
logging.basicConfig(
    filename="resultados/logs/log_training_"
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
                f"{TRAINING_PLAN['fitting']}_for_{problem}{suffix}.pt")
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
logger.info(f"{vars(inp)}, plan: {TRAINING_PLAN}")
# W&B config: the flags, the training plan and the code version (commit; "+" if modified)
try:
    _commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    _dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True,
                            text=True).stdout.strip()
    _commit += "+" if _dirty else ""
except Exception:
    _commit = "?"
wandb_config = {**vars(inp), **{f"plan/{k}": v for k, v in TRAINING_PLAN.items()}, "commit": _commit,
                "parameters": params}
logger.info(f"load_pretrain: {load_pretrain}, load_parameter_fitting: {load_parameter_fitting}, lmbd: {lmbd}")

physics, data_fidelity = get_operator(problem, device)
tol_val = TRAINING_PLAN["val_tol_3d" if is3d else "val_tol"]
# before any training: without the QSM data it fails here. The noise: the root mean square of sigma
sigma_rms = rms(sigma_range, zones) if blind else 25.5 / 255
evaluate_qsm = None if inp.only_pretrain else qsm_tdv3d.evaluador(is3d, sigma_rms)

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
    test_len = int(len(train_dataset) * 0.1)
    train_len = len(train_dataset) - test_len
    train_set = torch.utils.data.Subset(train_dataset, range(train_len))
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
    val_set = get_ldm3d_val(TRAINING_PLAN["val_volumes_3d"])  # volumes of 128^3, items (M * (v - c), M)
    # alpha/scale fitting and bilevel: the 2D epoch (45 batches of 8), each one a fresh random draw of cubes
    # from the same pool (indexing the brains again would take minutes)
    FIT_BATCH_3D, FIT_STEPS_3D = 8, 45
    fitting_pool = pretrain_dataloader.dataset
    fitting_dataloader = torch.utils.data.DataLoader(
        fitting_pool, batch_size=FIT_BATCH_3D, drop_last=True, num_workers=8,
        sampler=torch.utils.data.RandomSampler(fitting_pool, num_samples=FIT_BATCH_3D * FIT_STEPS_3D),
    )
    train_dataloader = fitting_dataloader


val_dataloader = torch.utils.data.DataLoader(
    val_set, batch_size=1, shuffle=False, drop_last=True, num_workers=0 if is3d else 8
)
if not is3d:
    pretrain_dataloader = torch.utils.data.DataLoader(
        pretrain_dataset, batch_size=16, shuffle=True, drop_last=True, num_workers=8
    )

if load_pretrain and not load_parameter_fitting:
    regularizer.load_state_dict(torch.load(pretrain_file))
elif not load_parameter_fitting:
    # our Tweedie pretraining: by iterations, bf16 score step, the noise of the bilevel phase
    for p in regularizer.parameters():  # alpha and s included
        p.requires_grad_(True)
    pretrain_run = wandb_min.open_run(wandb_config, inp.wandb, name=f"{regularizer_name}_pretrain{suffix}",
                                  project="learnedreg-tdv3d" if is3d else "learnedreg-tdv2d")
    regularizer = score_training.score_training_iterations(
        regularizer,
        pretrain_dataloader,
        val_dataloader,
        TRAINING_PLAN["pretrain_iterations"],
        sigma=TRAINING_PLAN["score_sigma"],
        sigma_range=sigma_range,
        zones=zones,
        sigma_val=sigma_val,
        lr=TRAINING_PLAN["pretrain_lr"][0],
        lr_end=TRAINING_PLAN["pretrain_lr"][1],
        weight_decay=TRAINING_PLAN["pretrain_weight_decay"],
        device=device,
        val_every_iterations=TRAINING_PLAN["pretrain_val_every_3d" if is3d else "pretrain_val_every"],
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

    fit_run = wandb_min.open_run(wandb_config, inp.wandb, name=f"{regularizer_name}_fitting{suffix}",
                                 project="learnedreg-tdv3d" if is3d else "learnedreg-tdv2d")
    regularizer, loss_train, loss_val, psnr_train, psnr_val = bilevel_training(
        regularizer,
        physics,
        data_fidelity,
        lmbd,
        fitting_dataloader,
        val_dataloader,
        epochs=TRAINING_PLAN["fitting_epochs"],
        mode=TRAINING_PLAN["fitting"],
        lower_level_step_size=1e-1,
        lower_level_max_iter=1500,
        lower_level_tol_train=TRAINING_PLAN["fitting_tol"],
        lower_level_tol_val=tol_val,
        lr=TRAINING_PLAN["fitting_lr"],
        momentum_optim=(0.5, 0.9),
        adabelief=TRAINING_PLAN["adabelief"],
        reg=False,  # no Jacobian regularization in the fitting
        reg_para=TRAINING_PLAN["jacobian_weight"],
        lr_decay=TRAINING_PLAN["fitting_lr_decay"],
        device=device,
        verbose=False,
        validation_epochs=5,
        logger=logger,
        sigma_range=sigma_range,
        zones=zones,
        sigma_val=sigma_val,
        wandb_run=fit_run,
    )
    wandb_min.close(fit_run)
    torch.save(regularizer.state_dict(), fitting_file)

# bilevel training: the stages of the plan; the lr is constant and decays to lr/10 over the last one

per_epoch = len(train_dataloader)
plan_stages = TRAINING_PLAN["stages_3d" if is3d else "stages"]
stage_ends = np.cumsum([epochs for epochs, _, _ in plan_stages]) * per_epoch
stages = [(int(end), tol, bf16) for end, (_, tol, bf16) in zip(stage_ends, plan_stages)]
for p in regularizer.parameters():
    p.requires_grad_(True)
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
    lower_level_tol_val=tol_val,
    lr=TRAINING_PLAN["lr"],
    reg=True,
    reg_batch=2 if is3d else None,  # 3D: the batch of 8 cubes does not fit in 16 GB at once
    reg_para=TRAINING_PLAN["jacobian_weight"],
    device=device,
    verbose=False,
    logger=logger,
    adabelief=TRAINING_PLAN["adabelief"],
    sigma_range=sigma_range,
    zones=zones,
    sigma_val=sigma_val,
    stages=stages,
    lower_lr_from=int(stage_ends[-2]),
    val_every_iterations=TRAINING_PLAN["val_every_epochs_3d" if is3d else "val_every_epochs"] * per_epoch,
    wandb_run=run,
    channels_last=True,
    savestr=bilevel_prefix,
    resume=inp.resume,
    evaluate_qsm=evaluate_qsm,
    qsm_every_epochs=TRAINING_PLAN["qsm_every_epochs_3d" if is3d else "qsm_every_epochs"],
)

torch.save(regularizer.state_dict(), bilevel_prefix + ".pt")
wandb_min.close(run)
