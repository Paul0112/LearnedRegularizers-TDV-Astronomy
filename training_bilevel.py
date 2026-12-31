"""Train TDV for 2D Gaussian or Poisson denoising with quadratic fidelity."""

import subprocess

import torch
import math
from tdv import score_training, wandb_min
from tdv.bilevel_training import bilevel_training
from tdv.datasets import get_dataset
from tdv.model import TDV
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
    sigma_range=(10, 40),  # levels in [0,255] for --noise blind
    peak_range=(5, 100),
    peak_val=(5, 20, 50, 100),
    sigma_val=(15, 25, 35),  # validation levels (0-255), Gaussian modes
    # 1. One-step pretraining (bf16, batch 16) for a stable
    # starting scale. The lr decays to the bilevel's starting lr.
    pretrain_iterations=50000,
    pretrain_lr=(5e-4, 1e-4),  # start, end
    pretrain_weight_decay=0,
    pretrain_val_every=220,  # validation interval of the Tweedie (it does not select: the last iteration is kept)
    score_sigma=3e-2,  # noise of the Tweedie with --noise fixed (blind: the range of the flags)
    scale_init=1.0,  # initial s (log scale)
    # 2. alpha/scale fitting: only alpha and s are trained
    fitting="IFT",  # exact hypergradient (JFB is biased in the scale)
    fitting_tol=1e-4,  # lower-level tolerance of the fitting
    fitting_epochs=5,
    fitting_lr=0.005,
    fitting_lr_decay=0.9,  # per epoch
    # 3. bilevel: every parameter, in stages (epochs, lower-level nmAPG tol, bf16 solver). The lr is constant and
    # decays to lr/10 over the last stage
    lr=1e-4,
    jacobian_weight=1e-4,  # weight of the Jacobian regularization of the bilevel
    stages=((100, 1e-3, True), (200, 1e-3, False), (20, 1e-4, False)),
    val_every_epochs=25,  # bilevel validation (and at the end); the best one is kept
    val_tol=1e-4,  # nmAPG tol of the fitting and bilevel validations, always in TF32
)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--problem", choices=("Denoising",), default="Denoising")
    parser.add_argument("--hypergradient", choices=("JFB", "IFT"), default="JFB")
    parser.add_argument("--regularizer_name", type=str, default="TDV")
    # "True"/"False" as text (with type=bool any non-empty text, "False" included, was True)
    parser.add_argument("--load_pretrain", type=lambda s: s.lower() in ("true", "1", "yes"), default=False)
    parser.add_argument("--load_parameter_fitting", type=lambda s: s.lower() in ("true", "1", "yes"), default=False)
    parser.add_argument("--noise", choices=("poisson", "blind", "fixed"), default="poisson")
    parser.add_argument("--peak_min", type=float, default=TRAINING_PLAN["peak_range"][0])
    parser.add_argument("--peak_max", type=float, default=TRAINING_PLAN["peak_range"][1])
    parser.add_argument("--peak_val", type=float, nargs="+", default=list(TRAINING_PLAN["peak_val"]))
    parser.add_argument("--workers", type=int, default=0 if os.name == "nt" else 8)
    parser.add_argument("--sigma_min", type=float, default=None)  # default: sigma_range of the plan
    parser.add_argument("--sigma_max", type=float, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--only_pretrain", type=lambda s: s.lower() in ("true", "1", "yes"), default=False)
    # go on with an interrupted bilevel from its last validation (<bilevel_prefix>_state.pt)
    parser.add_argument("--resume", type=lambda s: s.lower() in ("true", "1", "yes"), default=False)
    parser.add_argument("--wandb", choices=("no", "auto", "online", "offline"), default="auto")
    inp = parser.parse_args()
    poisson = inp.noise == "poisson"
    if poisson and (inp.sigma_min is not None or inp.sigma_max is not None):
        parser.error("Poisson uses --peak_min and --peak_max, not sigma")
    if not 0 < inp.peak_min <= inp.peak_max < math.inf or not all(0 < p < math.inf for p in inp.peak_val):
        parser.error("Require 0 < peak_min <= peak_max and positive finite validation peaks")
    plan_range = TRAINING_PLAN["sigma_range"]
    inp.sigma_min = plan_range[0] if inp.sigma_min is None else inp.sigma_min
    inp.sigma_max = plan_range[1] if inp.sigma_max is None else inp.sigma_max

    torch.manual_seed(inp.seed)
    np.random.seed(inp.seed)
    torch.backends.cudnn.benchmark = True
    blind = inp.noise == "blind"
    assert not blind or 0 < inp.sigma_min <= inp.sigma_max
    assert inp.regularizer_name == "TDV", "this script trains the TDV only"
    sigma_range = (inp.sigma_min / 255, inp.sigma_max / 255) if blind else None
    sigma_val = None if poisson else [s / 255 for s in TRAINING_PLAN["sigma_val"]]
    peak_range = (inp.peak_min, inp.peak_max) if poisson else None
    peak_val = inp.peak_val if poisson else None
    problem = inp.problem
    dataset_key = "BSDS500_rgb" if poisson else "BSDS500_gray"
    tag = f"blind{inp.sigma_min:g}-{inp.sigma_max:g}" if blind else "fixed"
    if poisson:
        tag = f"pl2_rgb_p{inp.peak_min:g}-{inp.peak_max:g}"
    suffix = f"_{tag}_seed{inp.seed}_{TRAINING_PLAN['version']}"

    hypergradient_computation = inp.hypergradient  # IFT or JFB
    regularizer_name = inp.regularizer_name  # TDV
    load_pretrain = inp.load_pretrain  # load pretrained weights given that they exist
    load_parameter_fitting = (
        inp.load_parameter_fitting or inp.resume
    )  # load pretrained weights and learned regularization and scaling parameter


    # Choose Regularizer
    if regularizer_name == "TDV":
        config = dict(
            in_channels=3 if poisson else 1,
            num_features=32,
            multiplier=1,
            num_mb=3,
            num_scales=3,
            zero_mean=True,
            k1_norm="spectral_joint",  # joint spectral norm of K1 <= 1
        )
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
        + datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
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
        if written and os.path.exists(f):
            raise FileExistsError(f"{f} exists: not overwritten")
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
    tol_val = TRAINING_PLAN["val_tol"]

    rotation_flip_transform = Compose(
        [
            RandomCrop(128),
            RandomHorizontalFlip(p=0.5),
            RandomVerticalFlip(p=0.5),
            RandomApply([RandomRotation((90, 90))], p=0.5),
        ]
    )

    train_dataset = get_dataset(dataset_key, test=False, transform=rotation_flip_transform)
    val_dataset = get_dataset(dataset_key, test=False, transform=CenterCrop(321))
    train_len = len(train_dataset) - int(len(train_dataset) * 0.1)
    train_set = torch.utils.data.Subset(train_dataset, range(train_len))
    val_set = torch.utils.data.Subset(val_dataset, range(train_len, len(train_dataset)))
    train_dataloader = torch.utils.data.DataLoader(
        train_set, batch_size=8, shuffle=True, drop_last=True, num_workers=inp.workers
    )
    fitting_dataloader = train_dataloader
    val_dataloader = torch.utils.data.DataLoader(val_set, batch_size=1, num_workers=inp.workers)
    pretrain_dataloader = torch.utils.data.DataLoader(
        train_set, batch_size=16, shuffle=True, drop_last=True, num_workers=inp.workers
    )
    if not len(pretrain_dataloader) or not len(val_dataloader):
        raise ValueError("Insufficient BSDS500 data for training or validation")

    if load_pretrain and not load_parameter_fitting:
        regularizer.load_state_dict(torch.load(pretrain_file, map_location=device, weights_only=True))
    elif not load_parameter_fitting:
        # One-step pretraining: by iterations, bf16 score step, the noise of the bilevel phase
        for p in regularizer.parameters():  # alpha and s included
            p.requires_grad_(True)
        pretrain_run = wandb_min.open_run(wandb_config, inp.wandb, name=f"{regularizer_name}_pretrain{suffix}",
                                      project="learnedreg-tdv2d")
        regularizer = score_training.score_training_iterations(
            regularizer,
            pretrain_dataloader,
            val_dataloader,
            TRAINING_PLAN["pretrain_iterations"],
            sigma=TRAINING_PLAN["score_sigma"],
            sigma_range=sigma_range,
            peak_range=peak_range,
            peak_val=peak_val,
            sigma_val=sigma_val,
            lr=TRAINING_PLAN["pretrain_lr"][0],
            lr_end=TRAINING_PLAN["pretrain_lr"][1],
            weight_decay=TRAINING_PLAN["pretrain_weight_decay"],
            device=device,
            val_every_iterations=TRAINING_PLAN["pretrain_val_every"],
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
        regularizer.load_state_dict(torch.load(fitting_file, map_location=device, weights_only=True))
    else:
        for p in regularizer.parameters():
            p.requires_grad_(False)
        regularizer.alpha.requires_grad_(True)
        regularizer.scale.requires_grad_(True)

        fit_run = wandb_min.open_run(wandb_config, inp.wandb, name=f"{regularizer_name}_fitting{suffix}",
                                     project="learnedreg-tdv2d")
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
            peak_range=peak_range,
            peak_val=peak_val,
            sigma_val=sigma_val,
            wandb_run=fit_run,
        )
        wandb_min.close(fit_run)
        torch.save(regularizer.state_dict(), fitting_file)

    # bilevel training: the stages of the plan; the lr is constant and decays to lr/10 over the last one

    per_epoch = len(train_dataloader)
    plan_stages = TRAINING_PLAN["stages"]
    stage_ends = np.cumsum([epochs for epochs, _, _ in plan_stages]) * per_epoch
    stages = [(int(end), tol, bf16) for end, (_, tol, bf16) in zip(stage_ends, plan_stages)]
    for p in regularizer.parameters():
        p.requires_grad_(True)
    run = wandb_min.open_run(wandb_config, inp.wandb, name=f"{regularizer_name}{suffix}",
                             project="learnedreg-tdv2d")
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
        reg_para=TRAINING_PLAN["jacobian_weight"],
        device=device,
        verbose=False,
        logger=logger,
        adabelief=TRAINING_PLAN["adabelief"],
        sigma_range=sigma_range,
        peak_range=peak_range,
        peak_val=peak_val,
        sigma_val=sigma_val,
        stages=stages,
        lower_lr_from=int(stage_ends[-2]),
        val_every_iterations=TRAINING_PLAN["val_every_epochs"] * per_epoch,
        wandb_run=run,
        channels_last=True,
        savestr=bilevel_prefix,
        resume=inp.resume,
    )

    torch.save(regularizer.state_dict(), bilevel_prefix + ".pt")
    wandb_min.close(run)


if __name__ == "__main__":
    main()
