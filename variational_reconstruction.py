"""
This script provides the main evaluation routine of the learned regularizers in the chapter.
We solve the variational problem
d(Hx,y)+lmbd*R(x)
where d is the data fidelity term and R the regularizer.

A description how to use this script (and to define the input arguments) is given in the readme file
within the section "Reproduce the Evaluation Runs (Experiment 1)".
"""

import os
import sys

parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

import torch
import argparse
from priors import TDV, ParameterLearningWrapper
from operators import get_operator, get_evaluation_setting
from evaluation import evaluate
from deepinv.utils.plotting import plot
from priors.tdv.model import k1_norm_for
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
parser.add_argument("--only_first", type=bool, default=False)
parser.add_argument("--save_results", type=bool, default=False)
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
    save_path = f"savings/{problem}/{regularizer_name}/{evaluation_mode}"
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
