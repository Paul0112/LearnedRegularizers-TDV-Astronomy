"""
Here, we define the forward operators, noise levels and data-fidelity terms used in the experiments of the chapter.
We provide two functions:
For training, we use the get_operator function which returns the physics and data fidelity term.
For evaluation, we use the get_evaluation_setting function which additionally returns the test dataset.
"""

from deepinv.physics import Denoising, GaussianNoise
from deepinv.optim import L2
from .datasets import get_dataset


def get_evaluation_setting(problem, device, root=None):
    """
    Defines dataset, physics (i.e. forward operator and noise model) and data fidelity term for the evaluation
    of the learned regularizers.

    Input arguments:
    problem - defines which experiment should be evaluated. Use "Denoising" for Experiment 1 of the chapter.
    device - used device ("cpu" or "cuda")
    root - optional argument to define the root directory of the dataset (by default None, which means that the
        dataset will be loaded from "." if it exists, otherwise it will be downloaded to ".")
    """
    physics, data_fidelity = get_operator(problem, device)
    if problem == "Denoising":
        dataset = get_dataset("BSD68")
    return dataset, physics, data_fidelity


def get_operator(problem, device):
    """
    Defines physics (i.e. forward operator and noise model) and data fidelity term for the evaluation
    of the learned regularizers.

    Input arguments:
    problem - defines which experiment should be evaluated. Use "Denoising" for Experiment 1 of the chapter.
    device - used device ("cpu" or "cuda")
    """

    if problem in ("Denoising", "Denoising3D"):  # deepinv is dimension agnostic
        noise_level = 0.1
        physics = Denoising(noise_model=GaussianNoise(sigma=noise_level))
        data_fidelity = L2(sigma=1.0)
    return physics, data_fidelity
