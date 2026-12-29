"""Minimal Weights & Biases tracking: open a run, log metrics with step = iteration, close.
It never stalls or stops the training: wandb is imported only when asked for, online without
credentials falls back to offline (wandb.init would otherwise prompt for the key), any error
returns None / switches W&B off with a warning. All functions are no-ops on a None run."""
import math
import netrc
import os

import torch

from priors.tdv.conv import joint_gain

_dead = set()  # ids of runs that already failed once


def _has_key():
    if os.environ.get("WANDB_API_KEY"):
        return True
    try:
        entry = netrc.netrc(os.path.expanduser(os.environ.get("NETRC", "~/.netrc"))).authenticators("api.wandb.ai")
    except Exception:
        return False
    return entry is not None and bool(entry[2])


def open_run(config, mode="auto", project="learnedreg-tdv2d", name=None):
    if mode == "no":
        return None
    try:
        import wandb

        online = mode in ("auto", "online") and _has_key()
        if mode in ("auto", "online") and not online:
            print("wandb: no credentials, running offline", flush=True)
        settings = wandb.Settings(
            console="off", x_disable_stats=True, x_disable_meta=True, x_disable_machine_info=True, x_save_requirements=False,
            disable_code=True, disable_git=True, save_code=False, init_timeout=30.0, host="-",
        )
        return wandb.init(project=project, name=name, config=dict(config), settings=settings,
                          mode="online" if online else "offline")
    except Exception as e:
        print(f"wandb: not opened ({type(e).__name__}: {e}); training goes on without it", flush=True)
        return None


def _guard(run, what, fn):
    if run is None or id(run) in _dead:
        return
    try:
        fn()
    except Exception as e:
        _dead.add(id(run))
        print(f"wandb: {what} failed ({type(e).__name__}: {e}); W&B is off, training goes on", flush=True)


def log(run, metrics, step):
    _guard(run, "log", lambda: run.log(dict(metrics), step=int(step)))


def close(run):
    _guard(run, "close", lambda: run.finish())


def grad_norms(regularizer):
    """Norm of the (hyper)gradient after backward: the whole model, and alpha / scale alone."""
    out, sq = {}, 0.0
    for name, p in regularizer.named_parameters():
        if p.grad is None:
            continue
        g = p.grad.detach().float()
        sq += float((g * g).sum())
        if name in ("alpha", "scale"):
            out[f"grad/{name}"] = float(g.abs().sum())
    out["grad/norm"] = sq ** 0.5
    return out


class ParamTracker:
    """alpha and scale (log and exp), the network's weight norm, the joint gain of K1 (<= 1 with the
    spectral_joint norm) and the relative change of the weights since the previous call."""

    def __init__(self, regularizer):
        self.reg, self.prev = regularizer, None

    def __call__(self):
        out = {}
        with torch.no_grad():
            for name in ("alpha", "scale"):
                if hasattr(self.reg, name):
                    v = float(getattr(self.reg, name))
                    out[f"params/{name}"] = v
                    out[f"params/exp_{name}"] = math.exp(v)
            w = torch.cat([p.detach().float().flatten() for n, p in self.reg.named_parameters()
                           if n not in ("alpha", "scale")])
            out["params/weight_norm"] = float(w.norm())
            if self.prev is not None:
                out["params/rel_update"] = float((w - self.prev).norm() / self.prev.norm().clamp(min=1e-12))
            self.prev = w.clone()
            k1 = getattr(getattr(self.reg, "regularizer", None), "K1", None)
            if k1 is not None and hasattr(k1, "get_weight"):
                weight = k1.get_weight().detach().double()
                # joint_gain: 2D kernels (n = 256) or 3D (n = 32, 3D FFTs of 256^3 would be huge)
                out["params/k1_joint_gain"] = float(joint_gain(weight, 256 if weight.ndim == 4 else 32))
        return out
