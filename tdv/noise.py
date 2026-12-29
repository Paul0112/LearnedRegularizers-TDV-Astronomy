"""Training noise like the one the denoiser sees in the ADMM: its size changes across the image (zones) and part of it is
shared by neighbouring voxels (correlated).

    y(r) = x(r) + sigma(r) * n(r)
    log sigma(r) = log sigma_0 + ZONE_SPREAD * g(r)          sigma_0 log-uniform in [sigma_min, sigma_max], one per sample
    n = sqrt(1 - CORRELATED) * white + sqrt(CORRELATED) * smooth                                               (variance 1)

g and smooth are white noise blurred with a Gaussian and brought back to variance 1. log sigma(r) is reflected at the ends of
the range: sigma(r) stays inside it and, voxel by voxel, is still exactly log-uniform."""
import math

import torch

# Measured 29-12-2026 on the error of the denoiser's input, alpha * (chi + s) - alpha * chi_ref, in the 2nd iteration of the
# non-linear ADMM: 2D and 3D blind networks, COSMOS and Sim2 (four cases). In voxels, the same for pixels in 2D.
ZONE_WIDTH = 5.0  # the size of the zones: log sigma(r) loses half its correlation at 1.67 * 5 = 8 voxels (measured 7 to 11)
ZONE_SPREAD = 0.3  # std of log sigma(r) inside the brain: 0.23, 0.27, 0.39, 0.39
CORRELATED = 0.33  # share of the variance that is not white: 0.18, 0.29, 0.33, 0.51
CORRELATED_WIDTH = 3.0  # blur of that part: 2.5, 2.2, 4.0, 3.3


def smooth_noise(x, width):
    """White noise of the shape of x (sample, channel, space...) blurred with a Gaussian of `width` voxels, variance 1."""
    dims = tuple(range(2, x.ndim))
    f2 = sum(f ** 2 for f in torch.meshgrid(*[torch.fft.fftfreq(n, device=x.device) for n in x.shape[2:]], indexing="ij"))
    H = torch.exp(-2 * (math.pi * width) ** 2 * f2)
    return torch.fft.ifftn(H * torch.fft.fftn(torch.randn_like(x), dim=dims), dim=dims).real / H.square().mean().sqrt()


def sigma_map(x, sigma_range):
    """sigma(r) for a batch x: a sigma_0 and a map of zones per sample."""
    lo, width = math.log(sigma_range[0]), math.log(sigma_range[1] / sigma_range[0])
    u = torch.rand(len(x), *[1] * (x.ndim - 1), device=x.device) + ZONE_SPREAD / width * smooth_noise(x, ZONE_WIDTH)
    return torch.exp(lo + width * (1 - (u % 2 - 1).abs()))  # u reflected into [0, 1]


def zone_noise(x, sigma_range):
    """sigma(r) * n(r) for a batch x."""
    n = (1 - CORRELATED) ** 0.5 * torch.randn_like(x) + CORRELATED ** 0.5 * smooth_noise(x, CORRELATED_WIDTH)
    return sigma_map(x, sigma_range) * n


def rms(sigma_range, zones):
    """Root mean square of sigma: log-uniform with zones, uniform without."""
    a, b = sigma_range
    return ((b * b - a * a) / (2 * math.log(b / a)) if zones else (a * a + a * b + b * b) / 3) ** 0.5
