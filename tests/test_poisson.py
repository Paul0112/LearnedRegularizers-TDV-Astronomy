"""Poisson observations used by the 2D P-L2 pipeline."""
from pathlib import Path
import sys
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tdv.noise import poisson_observation


def test_poisson():
    x = torch.ones(4, 3, 32, 32)
    x[:, 0] = 0
    g = torch.Generator().manual_seed(12)
    y = poisson_observation(x, (5., 100.), generator=g)
    g.manual_seed(12)
    peak = 5. + 95. * torch.rand(4, 1, 1, 1, generator=g)
    assert torch.equal(y, torch.poisson(x * peak, generator=g) / peak)
    assert y.max() > 1 and not y[:, 0].any()
    g.manual_seed(12)
    fixed = poisson_observation(x, (50., 50.), generator=g)
    g.manual_seed(12)
    assert torch.equal(fixed, torch.poisson(x * 50., generator=g) / 50.)


def test_rgb_evaluation():
    import tempfile
    import numpy as np
    from PIL import Image
    from tdv import datasets
    from tdv.model import TDV
    from tdv.operators import get_operator
    from tdv.evaluate import evaluate
    from tdv.parameter_learning_wrapper import ParameterLearningWrapper

    before = datasets.DATASET
    with tempfile.TemporaryDirectory() as tmp:
        try:
            datasets.DATASET = Path(tmp)
            folder = Path(tmp) / "BSD68"
            folder.mkdir()
            Image.fromarray(np.arange(16 * 16 * 3, dtype=np.uint8).reshape(16, 16, 3)).save(folder / "1.jpg")
            ds = datasets.get_dataset("CBSD68")
            assert ds[0].shape == (3, 16, 16) and .5 < ds[0].max() <= 1.
            net = ParameterLearningWrapper(TDV(in_channels=3, num_features=4, num_mb=1, num_scales=2), device="cpu")
            p, x, y, r = evaluate(*get_operator("Denoising", "cpu"), ds, net, 1., .1, 4, 1e-4,
                                  device="cpu", peak=20, seed=0)
            assert torch.isfinite(r).all() and np.isfinite(p)
            g = torch.Generator().manual_seed(0)
            assert torch.equal(y, torch.poisson(x * 20, generator=g) / 20)
        finally:
            datasets.DATASET = before


if __name__ == "__main__":
    test_poisson()
    test_rgb_evaluation()
