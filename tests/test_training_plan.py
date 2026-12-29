"""training_bilevel.py uses its TRAINING_PLAN: the script runs whole, on CPU, with fake data and without training."""
import os
import runpy
import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import qsm_tdv3d
import tdv.bilevel_training
import tdv.datasets
import tdv.ldm3d
from tdv import score_training


def calls_of(problem):
    """The arguments of the Tweedie, of the fitting and of the bilevel; epochs of 45 batches, as the real ones."""
    calls = []

    def fake(regularizer, *args, **kw):
        calls.append({"args": args, **kw})
        return regularizer if "lr_end" in kw else (regularizer, [], [], [], [])

    data = torch.utils.data.TensorDataset(torch.zeros(400, 1))
    changes = [(score_training, "score_training_iterations", fake), (tdv.bilevel_training, "bilevel_training", fake),
               (tdv.datasets, "get_dataset", lambda *a, **k: data), (tdv.ldm3d, "get_ldm3d_train", lambda *a, **k: data),
               (tdv.ldm3d, "get_ldm3d_val", lambda volumes: calls.append(volumes) or data),
               (qsm_tdv3d, "evaluador", lambda is3d, sigma: (is3d, sigma))]
    before, argv, cwd = [(o, n, getattr(o, n)) for o, n, _ in changes], sys.argv, os.getcwd()
    with tempfile.TemporaryDirectory() as d:
        try:
            for o, n, f in changes:
                setattr(o, n, f)
            sys.argv = ["training_bilevel.py", "--problem", problem, "--wandb", "no"]
            os.chdir(d)  # it writes its weights and logs in the current folder
            runpy.run_path(str(ROOT / "training_bilevel.py"), run_name="__main__")
        finally:
            os.chdir(cwd)
            sys.argv = argv
            for o, n, f in before:
                setattr(o, n, f)
    return calls


def check(problem, stages, lower_lr_from, qsm_every):
    *volumes, tweedie, fitting, bilevel = calls_of(problem)
    is3d = problem == "Denoising3D"
    assert volumes == ([3] if is3d else [])
    lo, hi, val = (5, 25, [5, 15, 25]) if is3d else (10, 40, [15, 25, 35])  # 3D: author, 29-12
    for phase in (tweedie, fitting, bilevel):
        assert phase["sigma_range"] == (lo / 255, hi / 255) and phase["sigma_val"] == [s / 255 for s in val]
    for phase in (fitting, bilevel):  # 3D (author, 29-12): 3 volumes and tol 1e-3, every 5 epochs
        assert phase["lower_level_tol_val"] == (1e-3 if is3d else 1e-4)
    assert tweedie["args"][2] == 50000 and (tweedie["lr"], tweedie["lr_end"]) == (5e-4, 1e-4)
    assert (fitting["mode"], fitting["epochs"], fitting["lr"]) == ("IFT", 5, 0.005)
    assert tweedie["zones"] and fitting["zones"] and bilevel["zones"]  # the default noise, in every phase
    assert bilevel["stages"] == stages, bilevel["stages"]
    assert bilevel["lower_lr_from"] == lower_lr_from and bilevel["lr"] == 1e-4 and bilevel["mode"] == "JFB"
    assert bilevel["val_every_iterations"] == (5 if is3d else 25) * 45
    assert bilevel["evaluate_qsm"][0] == is3d
    sigma = bilevel["evaluate_qsm"][1]
    assert abs(255 * sigma - (13.65 if is3d else 23.26)) < 0.01, sigma
    assert bilevel["qsm_every_epochs"] == qsm_every and "evaluate_qsm" not in fitting


def test_plan_2d():
    # 100 + 200 + 20 epochs; the lr decays over the last 20
    check("Denoising", [(4500, 1e-3, True), (13500, 1e-3, False), (14400, 1e-4, False)], 13500, 25)


def test_plan_3d():
    # author, 29-12: 25 epochs in bf16 + 25 in TF32 with the lr decaying over them; no third stage
    check("Denoising3D", [(1125, 1e-3, True), (2250, 1e-3, False)], 1125, 5)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
