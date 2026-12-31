"""Identity forward model and unit-weight quadratic fidelity for denoising."""
import torch


class Denoising:
    def __init__(self, sigma=0.1):
        self.sigma = sigma

    def A(self, x):
        return x

    def A_dagger(self, y):
        return y

    def __call__(self, x):
        return x + self.sigma * torch.randn_like(x)


class L2:
    def __call__(self, x, y, physics):
        return 0.5 * (x - y).square().flatten(1).sum(1)

    def grad(self, x, y, physics):
        return x - y


def psnr(x, target):
    """Per-image PSNR in dB with a fixed unit data range."""
    return -10 * torch.log10((x - target).square().flatten(1).mean(1))


def get_operator(problem, device):
    if problem != "Denoising":
        raise ValueError("Only Denoising is supported")
    return Denoising(), L2()
