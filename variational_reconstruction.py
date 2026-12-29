"""
Evaluation of a TDV checkpoint as a denoiser on BSD68 (Experiment 1 of the chapter).
We solve the variational problem
d(Hx,y)+lmbd*R(x)
where d is the data fidelity term and R the regularizer, and report the mean PSNR.

How to use it: section "Evaluar el denoiser en BSD68" of the readme.
"""

import os

import torch
import argparse
from tdv.model import TDV, k1_norm_for
from tdv.parameter_learning_wrapper import ParameterLearningWrapper
from tdv.operators import get_evaluation_setting
from tdv.evaluate import evaluate
from deepinv.utils.plotting import plot
from deepinv.physics import GaussianNoise
import logging
import datetime

if torch.backends.mps.is_available():
    # mps backend is used in Apple Silicon chips
    device = "mps"
elif torch.cuda.is_available():
    device = "cuda"
else:
    device = "cpu"

torch.random.manual_seed(1)  # make results deterministic

parser = argparse.ArgumentParser(description="Choosing evaluation setting")
parser.add_argument("--evaluation_mode", type=str, default="IFT")
parser.add_argument("--problem", type=str, default="Denoising")
parser.add_argument("--regularizer_name", type=str, default="TDV")
# "True"/"False" as text (with type=bool any non-empty text, "False" included, was True)
parser.add_argument("--only_first", type=lambda s: s.lower() in ("true", "1", "yes"), default=False)
parser.add_argument("--save_results", type=lambda s: s.lower() in ("true", "1", "yes"), default=False)
# --sigma (0-255): test noise, lmbd stays 1 (blind use); --weights: checkpoint to load. Without them:
# the chapter's setting (the operator's noise). Our TDV checkpoints (training_bilevel.py) have K1 spectral_joint;
# the authors' files (named ..._for_<problem>.pt) the chapter's per-filter l2.
parser.add_argument("--sigma", type=float, default=None)
parser.add_argument("--weights", type=str, default=None)
inp = parser.parse_args()

problem = inp.problem  # Denoising
evaluation_mode = inp.evaluation_mode  # IFT, JFB or Score
regularizer_name = (
    inp.regularizer_name
)  # TDV
only_first = inp.only_first
save_results = inp.save_results  # If True, save the first 10 image reconstructions

if save_results:
    save_path = f"resultados/denoising/{evaluation_mode}"
    space = evaluation_mode
    logging_path = save_path + "/logging"
    os.makedirs(save_path, exist_ok=True)
    os.makedirs(logging_path, exist_ok=True)

    logger = logging.getLogger(__name__)
    logging.basicConfig(
        filename=logging_path
        + "/log_eval_"
        + problem
        + "_"
        + regularizer_name
        + "_"
        + space
        + "_"
        + str(datetime.datetime.now())
        + ".log",
        level=logging.INFO,
        format="%(asctime)s: %(message)s",
    )
    logger.info(f"Evaluation {regularizer_name} with {evaluation_mode} on {problem}!!!")

# define regularizer
assert regularizer_name == "TDV", "only the TDV regularizer is kept in this fork"
config = dict(
    in_channels=1,
    num_features=32,
    multiplier=1,
    num_mb=3,
    num_scales=3,
    zero_mean=True,
)
reg = TDV(**config, k1_norm=k1_norm_for(inp.weights, problem)).to(device)


if inp.weights is not None:
    weights = torch.load(inp.weights, map_location=device, weights_only=True)
elif evaluation_mode == "Score":
    weights = torch.load(
        f"weights/score_parameter_fitting_for_{problem}/{regularizer_name}_fitted_parameters_with_IFT_for_{problem}.pt",
        map_location=device,
        weights_only=True,
    )
else:
    weights = torch.load(
        f"weights/bilevel_{problem}/{regularizer_name}_bilevel_{evaluation_mode}_for_{problem}.pt",
        map_location=device,
        weights_only=True,
    )

regularizer = ParameterLearningWrapper(reg, device=device)
regularizer.load_state_dict(weights)
lmbd = 1.0

# Define forward operator
dataset, physics, data_fidelity = get_evaluation_setting(problem, device)
if inp.sigma is not None:
    assert problem == "Denoising", "--sigma is only defined for Denoising"
    physics.noise_model = GaussianNoise(sigma=inp.sigma / 255)
step_size = 1e-1  # step size in the solver
max_iter = 1000  # maximum number of iterations in the solver
tol = 1e-4  # tolerance for the relative error (stopping criterion)

# Call unified evaluation routine
mean_psnr, x_out, y_out, recon_out = evaluate(
    physics=physics,
    data_fidelity=data_fidelity,
    dataset=dataset,
    regularizer=regularizer,
    lmbd=lmbd,
    step_size=step_size,
    max_iter=max_iter,
    tol=tol,
    only_first=only_first,
    device=device,
    verbose=True,
    save_path=save_path if save_results else None,
    logger=logger if save_results else None,
)

# plot ground truth, observation and reconstruction for the first image from the test dataset
plot([x_out, y_out, recon_out])
