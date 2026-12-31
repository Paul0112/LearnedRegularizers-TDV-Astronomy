"""Poisson noise on normalized 2D patches. The data term stays quadratic."""
import math
import torch


def poisson_observation(x, peak_range, generator=None):
    """One uniform peak per patch, shared by its channels. Do not clip counts."""
    lo, hi = peak_range
    if not 0 < lo <= hi < math.inf:
        raise ValueError("Expected finite peaks with 0 < min <= max")
    peak = lo
    if lo != hi:
        peak = lo + (hi - lo) * torch.rand(
            len(x), 1, 1, 1, device=x.device, dtype=x.dtype, generator=generator
        )
    return torch.poisson(x * peak, generator=generator) / peak


def validation_levels(peak_range, peak_val, sigma_range, sigma_val):
    if peak_range is None:
        if peak_val is not None:
            raise ValueError("peak_val requires peak_range")
        return sigma_val
    if sigma_range is not None or sigma_val is not None:
        raise ValueError("Choose either Poisson peaks or Gaussian sigmas")
    levels = list(dict.fromkeys(peak_range if peak_val is None else peak_val))
    if not levels or not all(0 < p < math.inf for p in levels):
        raise ValueError("Expected positive finite validation peaks")
    return levels


def level_name(level, poisson):
    return f"peak{level:g}" if poisson else f"sigma{255 * level:.3g}"
