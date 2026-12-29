import time

import torch
from tqdm import tqdm
from deepinv.loss.metric import PSNR
import copy
from . import wandb_min
from .noise import zone_noise
from .adabelief import AdaBelief


def score_training_iterations(
    regularizer,
    train_dataloader,
    val_dataloader,
    iterations,
    sigma=3e-2,  # fixed noise level, used when sigma_range is None
    sigma_range=None,  # (sigma_min, sigma_max): blind sigma, uniform per sample
    zones=False,  # with sigma_range: the noise of noise.py (zones and correlated) instead of white
    sigma_val=None,  # validation levels (default: [sigma], or the ends and geometric middle of sigma_range)
    lr=4e-4,
    lr_end=None,  # lr at the last iteration (default lr/10, the original's decay)
    weight_decay=0,
    adabelief=True,
    device="cuda",
    val_every_iterations=None,  # validate (no checkpoint) every N iterations; always at the end
    log_every=500,  # training log (and W&B tracking) interval, in iterations
    logger=None,
    wandb_run=None,
    channels_last=False,
    bf16=False,  # forward and backward of the score step under bfloat16 autocast; loss and validation in fp32
    loss_fn=lambda x, y: torch.sum((x - y) ** 2),
):
    """Score-matching pretraining (Tweedie, x_hat = y - grad R(y)) by iterations, for our own runs.
    Same loss and optimizer as score_training. Blind noise: with sigma_range, each sample gets its
    own sigma and R is not told it. The lr decays geometrically per iteration from lr to lr_end
    (default lr/10, the original's x0.1 over the whole run): the first step uses lr and the last
    lr_end. Validation with isolated RNG (same noise every time) at each level of sigma_val, every val_every_iterations and at the end; it does
    not select. Returns the regularizer at the last iteration (as the original, model_selection=False)."""
    lr_end = lr / 10 if lr_end is None else lr_end

    if adabelief:
        optimizer = AdaBelief([{"params": regularizer.parameters(), "lr": lr}], lr=lr,
                              betas=(0.5, 0.9), weight_decay=weight_decay)
    else:
        optimizer = torch.optim.Adam(regularizer.parameters(), lr=lr, weight_decay=weight_decay)
    psnr = PSNR()
    if sigma_val is None:
        sigma_val = ([sigma] if sigma_range is None else
                     [sigma_range[0], (sigma_range[0] * sigma_range[1]) ** 0.5, sigma_range[1]])
    device_type = torch.device(device).type
    # channels_last: 4D tensors (2D images) or 5D (3D volumes, channels_last_3d); the model's dimension
    # is read off its weights
    fmt = torch.channels_last_3d if any(p.ndim == 5 for p in regularizer.parameters()) else torch.channels_last
    if channels_last:
        regularizer.to(memory_format=fmt)

    def prep(x):
        x = x.to(device).to(torch.float32)
        return x.contiguous(memory_format=fmt) if channels_last else x

    def masked_psnr(xhat, x, m):
        # PSNR (max 1) of the voxels inside the mask m, per sample
        dims = tuple(range(1, x.ndim))
        mse = (m * (xhat - x) ** 2).sum(dim=dims) / m.sum(dim=dims).clamp(min=1)
        return 10 * torch.log10(1.0 / mse)

    clock = {"val_s": 0.0}  # wall time spent validating: train_hours and s/it exclude it

    def train_seconds():
        return time.time() - t0 - clock["val_s"]

    def validate(it):
        tv = time.time()
        regularizer.eval()
        res = {}
        with torch.random.fork_rng(devices=[device] if device_type == "cuda" else []):
            torch.manual_seed(0)
            with torch.no_grad():
                for s in sigma_val:
                    tot = 0.0
                    for x_val in val_dataloader:
                        # items (x, m): noise on x, the input is masked and PSNR is measured inside m
                        m = None
                        if isinstance(x_val, (list, tuple)):
                            x_val, m = x_val
                            m = prep(m)
                        x_val = prep(x_val)
                        y = x_val + s * torch.randn_like(x_val)
                        if m is None:
                            tot += psnr(y - regularizer.grad(y), x_val).mean().item()
                        else:
                            y = y * m
                            tot += masked_psnr(y - regularizer.grad(y), x_val, m).mean().item()
                    res[s] = tot / len(val_dataloader)
        regularizer.train()
        clock["val_s"] += time.time() - tv
        hours = (time.time() - t0) / 3600
        train_hours = hours - clock["val_s"] / 3600
        mean = sum(res.values()) / len(res)
        msg = (f"[it {it}] Val PSNR mean {mean:.3f} | "
               + ", ".join(f"sigma {255 * s:.3g}: {p:.3f}" for s, p in res.items())
               + f" | {hours:.3f} h ({train_hours:.3f} h training), {time.time() - tv:.1f} s validating, "
               f"lr {optimizer.param_groups[0]['lr']:.3E}")
        print(msg, flush=True)
        if logger is not None:
            logger.info(msg)
        metrics = {"val/psnr": mean, "wall_hours": hours, "train_hours": train_hours}
        metrics.update({f"val/psnr_sigma{255 * s:.3g}": p for s, p in res.items()})
        wandb_min.log(wandb_run, metrics, it)

    t0 = time.time()
    it, loss_acc, psnr_acc, n_acc, t_win = 0, 0.0, 0.0, 0, 0.0
    track = wandb_min.ParamTracker(regularizer) if wandb_run is not None else None
    last_grads = {}
    regularizer.train()
    while it < iterations:
        for x in train_dataloader:
            if it >= iterations:
                break
            for group in optimizer.param_groups:
                group["lr"] = lr * (lr_end / lr) ** (it / max(iterations - 1, 1))
            m = None  # items (x, m), 3D: as in validate, the noisy input is masked and only the inside counts
            if isinstance(x, (list, tuple)):
                x, m = (prep(t) for t in x)
            x = prep(x)
            if zones:
                noise = zone_noise(x, sigma_range)
            elif sigma_range is None:
                s = torch.full((x.shape[0],), sigma, device=x.device)
            else:
                s = sigma_range[0] + (sigma_range[1] - sigma_range[0]) * torch.rand(x.shape[0], device=x.device)
            y = x + (noise if zones else s.view(-1, *([1] * (x.ndim - 1))) * torch.randn_like(x))
            if m is not None:
                y = y * m
            with torch.autocast(device_type=device_type, dtype=torch.bfloat16, enabled=bf16):
                g = regularizer.grad(y)
            xhat = y - g.to(torch.float32)
            loss = loss_fn(xhat, x) if m is None else loss_fn(m * xhat, m * x)
            optimizer.zero_grad()
            loss.backward()
            if wandb_run is not None and (it + 1) % log_every == 0:
                last_grads = wandb_min.grad_norms(regularizer)
            optimizer.step()
            it += 1
            loss_acc += loss.item()
            psnr_acc += (psnr(xhat.detach(), x) if m is None else masked_psnr(xhat.detach(), x, m)).mean().item()
            n_acc += 1
            if it % log_every == 0:
                dt = (train_seconds() - t_win) / n_acc
                msg = (f"[it {it}] Train Loss: {loss_acc / n_acc:.2E}, PSNR: {psnr_acc / n_acc:.2f}, "
                       f"lr {optimizer.param_groups[0]['lr']:.3E}, {dt:.3f} s/it")
                print(msg, flush=True)
                if logger is not None:
                    logger.info(msg)
                wandb_min.log(wandb_run, {"train/loss": loss_acc / n_acc, "train/psnr": psnr_acc / n_acc,
                                          "train/lr": optimizer.param_groups[0]["lr"], "train/s_per_it": dt,
                                          "wall_hours": (time.time() - t0) / 3600,
                                          **last_grads, **(track() if track else {})}, it)
                loss_acc, psnr_acc, n_acc, t_win = 0.0, 0.0, 0, train_seconds()
            if it >= iterations:
                break
            if val_every_iterations and it % val_every_iterations == 0:
                validate(it)
    validate(it)
    return regularizer
