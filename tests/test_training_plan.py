"""training_bilevel.py uses its TRAINING_PLAN: the script runs whole, on CPU, with fake data and without training."""
import os
import logging
import runpy
import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import tdv.bilevel_training
import tdv.datasets
from tdv import score_training


def calls_of(noise):
    """The arguments of the Tweedie, of the fitting and of the bilevel; epochs of 45 batches, as the real ones."""
    calls = []

    def fake(regularizer, *args, **kw):
        calls.append({"args": args, **kw})
        return regularizer if "lr_end" in kw else (regularizer, [], [], [], [])

    data = torch.utils.data.TensorDataset(torch.zeros(400, 1))
    changes = [(score_training, "score_training_iterations", fake), (tdv.bilevel_training, "bilevel_training", fake),
               (tdv.datasets, "get_dataset", lambda *a, **k: calls.append(a[0]) or data)]
    before, argv, cwd = [(o, n, getattr(o, n)) for o, n, _ in changes], sys.argv, os.getcwd()
    handlers = set(logging.root.handlers)
    with tempfile.TemporaryDirectory() as d:
        try:
            for o, n, f in changes:
                setattr(o, n, f)
            sys.argv = ["training_bilevel.py", "--noise", noise, "--wandb", "no"]
            os.chdir(d)  # it writes its weights and logs in the current folder
            runpy.run_path(str(ROOT / "training_bilevel.py"), run_name="__main__")
        finally:
            for handler in set(logging.root.handlers) - handlers:
                logging.root.removeHandler(handler)
                handler.close()
            os.chdir(cwd)
            sys.argv = argv
            for o, n, f in before:
                setattr(o, n, f)
    return calls


def check(noise):
    train, val, pretrain, fitting, bilevel = calls_of(noise)
    assert train == val == ("BSDS500_rgb" if noise == "poisson" else "BSDS500_gray")
    for phase in (pretrain, fitting, bilevel):
        if noise == "poisson":
            assert phase["peak_range"] == (5, 100) and phase["peak_val"] == [5, 20, 50, 100]
            assert phase["sigma_range"] is None and phase["sigma_val"] is None
        else:
            assert phase["sigma_range"] == (10 / 255, 40 / 255)
            assert phase["sigma_val"] == [s / 255 for s in (15, 25, 35)]
    for phase in (fitting, bilevel):
        assert phase["lower_level_tol_val"] == 1e-4
    assert pretrain["args"][2] == 50000 and (pretrain["lr"], pretrain["lr_end"]) == (5e-4, 1e-4)
    assert (fitting["mode"], fitting["epochs"], fitting["lr"]) == ("IFT", 5, 0.005)
    assert bilevel["stages"] == [(4500, 1e-3, True), (13500, 1e-3, False), (14400, 1e-4, False)]
    assert bilevel["lower_lr_from"] == 13500 and bilevel["lr"] == 1e-4 and bilevel["mode"] == "JFB"
    assert bilevel["val_every_iterations"] == 25 * 45


def test_plan_2d():
    check("blind")
    check("poisson")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
