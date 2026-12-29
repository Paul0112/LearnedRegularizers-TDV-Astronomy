"""
3D brain T1 cubes (LDM-100k volumes keep the skull; separate brain masks) for the Denoising3D problem. The data code is
ddr/data3d.py; here only the glue. The volumes are read from datasets/ldm100k3d.
"""

import os
from pathlib import Path

import numpy as np
import torch

from ddr import data3d

# TDV_DATASET: the data folder, if it is not the repo's datasets/
DATASET = Path(os.environ.get("TDV_DATASET", Path(__file__).resolve().parents[1] / "datasets"))
ROOT = DATASET / "ldm100k3d"


def _subjects(list_file):
    # a bare file name is looked up in the dataset root, anything else is taken as a path
    path = Path(list_file)
    path = path if path.exists() else ROOT / list_file
    return [Path(n).stem for n in path.read_text().split()]


def _masks(root, split, subjects):
    paths = [root / "mascaras" / split / f"{s}.npy" for s in subjects]
    missing = [p for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} brain masks missing, first: {missing[0]}")
    return (np.load(p) for p in paths)  # one at a time: the dataset keeps the corners (and the mask in bits)


class MaskedCubes(torch.utils.data.Dataset):
    """The [2, P, P, P] cubes of PatchDataset3D with border cubes, as items (x, M) like those of BrainVal."""

    def __init__(self, cubes):
        self.cubes = cubes

    def __len__(self):
        return len(self.cubes)

    def __getitem__(self, i):
        t = self.cubes[i]
        return t[:1], t[1:]


def get_ldm3d_train(patch, batch, pool, train_list=None, seed=0, border_fraction=0.3, root=ROOT):
    """
    Random patch^3 cubes of brain with the 48 symmetries of the cube, as items (x, M). A `border_fraction`
    of them (0.3 in Training-TDV) crosses the edge of the brain and is what the ADMM gives the denoiser:
    x = M*(v - c), with c the clean value on the mask border, 5-25 % of the cube outside M, and M the brain
    mask eroded 0-5 voxels at random. The others are entirely inside the brain: x = v, M = 1. The noise and
    the loss are masked in the training loops. border_fraction=0: only inner cubes, without M.
    Subjects: every volume of images/train that has a mask in
    mascaras/train, or those of `train_list` (a text file of names). `batch` is PatchDataset3D's
    lote_epoca: an "epoch" is a random permutation of the volumes, one cube each, cut to a multiple of
    `batch`; read sequentially (no shuffling) a batch holds `batch` different volumes. `pool` is the
    dataset length: item i depends only on (seed, i), and pool / epoch-size epochs are available.
    """
    if train_list is None:
        subjects = sorted(f.stem for f in (root / "mascaras" / "train").glob("*.npy")
                          if (root / "images" / "train" / f.name).exists())
    else:
        subjects = _subjects(train_list)
    files = [root / "images" / "train" / f"{s}.npy" for s in subjects]
    cubes = data3d.PatchDataset3D(
        files, patch_size=patch, length=pool, seed=seed, lote_epoca=batch, fraccion_borde=border_fraction,
        mascaras=_masks(root, "train", subjects),
    )
    return MaskedCubes(cubes) if border_fraction > 0 else cubes


class BrainVal(torch.utils.data.Dataset):
    """Items (M*(v - c), M): the brain-masked input of Training-TDV's evaluate_denoising3d, with c the
    clean value on the mask border, so validation sees the same region as training."""

    def __init__(self, volumes):
        self.v = volumes  # a VolumeDataset3D loaded with masks

    def __len__(self):
        return len(self.v)

    def __getitem__(self, i):
        x = self.v[i][0]
        m = self.v.cerebro[i].astype(bool)
        c = data3d.valor_del_borde(x[0].numpy(), m)
        m = torch.from_numpy(m)[None].float()
        return (x - c) * m, m


def get_ldm3d_val(volumes=None, eval_list="lista_eval.txt", root=ROOT):
    """Fixed 128^3 crops of the eval volumes, as (M*(v - c), M) pairs: PSNR is measured inside the brain.
    volumes: only the first ones of the list (None: the 12)."""
    subjects = _subjects(eval_list)[:volumes]
    return BrainVal(data3d.VolumeDataset3D.from_root(
        root, "val", names=subjects, mascaras=root / "mascaras" / "val"
    ))
