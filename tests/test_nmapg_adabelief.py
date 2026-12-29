"""CPU tests of the solver (nmAPG) and the optimizer (AdaBelief) against known answers."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tdv.adabelief import AdaBelief
from tdv.nmAPG import nmAPG


def test_nmapg_minimizes_a_quadratic():
    # min 1/2 |x - y|^2 + 1/2 <x, h x>, curvatures from 1 to 51: x = y / (1 + h), each sample of the batch on its own
    torch.manual_seed(0)
    y = torch.randn(3, 1, 8, 8, dtype=torch.float64) * torch.tensor([1.0, 10.0, 0.1]).view(3, 1, 1, 1)
    h = 50 * torch.rand(1, 1, 8, 8, dtype=torch.float64)

    def f(x, y, s):
        return (0.5 * (x - y) ** 2 + 0.5 * h * x ** 2).flatten(1).sum(1)

    def grad(x, y, s):
        return x - y + h * x

    x, _, _, converged = nmAPG(y, y, f, grad, lambda x, y, s: (f(x, y, s), grad(x, y, s)), max_iter=1000, L_init=10.0,
                               tol=1e-9)
    ref = y / (1 + h)
    assert converged.all() and ((x - ref).flatten(1).norm(dim=1) / ref.flatten(1).norm(dim=1)).max() < 1e-6


def test_nmapg_fallback_step():
    # one step of 2 x^2 with 1/L = 1 and one trial: z = x - 4 x = -3 x raises the energy, so L becomes 1 / rho and the
    # plain gradient step v = x - 0.9 * 4 x = -2.6 x, of lower energy, is kept
    x0 = torch.rand(2, 1, 4, 4, dtype=torch.float64)

    def f(x, y, s):
        return 2 * (x ** 2).flatten(1).sum(1)

    x = nmAPG(x0, x0, f, lambda x, y, s: 4 * x, lambda x, y, s: (f(x, y, s), 4 * x), max_iter=1, L_init=1.0, max_ls=1)[0]
    assert torch.allclose(x, -2.6 * x0, rtol=1e-12)


def test_adabelief_formula():
    # Zhuang et al. 2020: m = b1 m + (1 - b1) g, s = b2 s + (1 - b2) (g - m)^2, step lr m^ / sqrt(s^)
    torch.manual_seed(0)
    p = torch.nn.Parameter(torch.randn(5, dtype=torch.float64))
    ref, m, s, lr, b1, b2 = p.detach().clone(), 0.0, 0.0, 1e-2, 0.5, 0.9
    opt = AdaBelief([p], lr=lr, betas=(b1, b2))
    for t in range(1, 6):
        g = torch.randn(5, dtype=torch.float64)
        p.grad = g.clone()
        opt.step()
        m = b1 * m + (1 - b1) * g
        s = b2 * s + (1 - b2) * (g - m) ** 2
        ref = ref - lr * (m / (1 - b1 ** t)) / (s / (1 - b2 ** t)).sqrt()
        assert torch.allclose(p.detach(), ref, rtol=1e-8), t


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
