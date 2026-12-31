"""
This file provides a unified evaluation routine of a learned regularizer on some dataset by solving the 
variational problem with nonmonotonic accelerated (proximal) gradient descent and reporting the 
mean PSNR (and some other stats).
The input arguments of the evaluate functions are specified as comments in the function header.
"""

import numpy as np
from torch.utils.data import DataLoader
from .nmAPG import reconstruct_nmAPG
import torch
from .operators import psnr
from .noise import poisson_observation
from tqdm import tqdm

from torchvision.utils import save_image
import os
import time


def evaluate(
    physics,
    data_fidelity,
    dataset,  # torch dataset object defining the used dataset on which we evaluate the regularizer
    regularizer,  # used regularizer
    lmbd,  # regularization parameter
    step_size,  # initial step size of the nmAPG
    max_iter,  # maximum number of iterations in the nmAPG
    tol,  # tolerance used in the stopping criterion of the nmAPG
    only_first=False,  # set to True for only evaluating the first image
    seed=1,
    peak=None,  # If provided, corrupt RGB with Poisson counts and keep the L2 data term.
    device="cuda" if torch.cuda.is_available() else "cpu",  # device
    verbose=False,  # set to True to print some stats (e.g. number of iterations used in the solver)
    save_path=None,  # specify a path to save the images (ground truth, measurements and reconstruction)
    logger=None,  # specify a Python logging logger to write a log file (e.g. with the PSNRs of the single images in the dataset)
):

    dataloader = DataLoader(dataset, batch_size=1, shuffle=False)
    generator = torch.Generator(device=device).manual_seed(seed) if peak is not None else None
    if logger is not None:
        logger.info(f"Number of test images: {len(dataloader)}.")
    regularizer.eval()
    for p in regularizer.parameters():
        p.requires_grad_(False)

    ## Evaluate on the test set
    psnrs = []
    iters = []
    Lip = []
    times = []  # List of recon durations for each test image
    x_out = None
    y_out = None
    recon_out = None
    for i, x in (progress_bar := tqdm(enumerate(dataloader), total=len(dataloader))):
        x = x.to(torch.float32).to(device)
        y = physics(x) if peak is None else poisson_observation(x, (peak, peak), generator=generator)

        t_start = time.time()
        recon, stats = reconstruct_nmAPG(
            y,
            physics,
            data_fidelity,
            regularizer,
            lmbd,
            step_size,
            max_iter,
            tol,
            return_stats=True,
            verbose=False,
        )
        t_end = time.time()
        times.append(t_end - t_start)
        iters.append(stats["steps"] + 1)
        Lip.append(stats["L"].mean().item())
        psnrs.append(psnr(recon, x).squeeze().item())

        if logger is not None:
            logger.info(f"Image {i} reconstructed, PSNR: {psnrs[-1]:.2f}")

        if save_path is not None and (i < 10):
            save_image(x, os.path.join(save_path, f"ground_truth_{i}.png"), padding=0)
            save_image(y, os.path.join(save_path, f"measurement_{i}.png"), padding=0)
            save_image(
                recon, os.path.join(save_path, f"reconstruction_{i}.png"), padding=0
            )

        if i == 0:
            y_out = y
            x_out = x
            recon_out = recon

        progress_bar.set_description(
            f"Mean PSNR: {np.mean(psnrs):.2f}, Last PSNR: {psnrs[-1]:.2f}, steps: {iters[-1]}"
        )
        if only_first:
            break
    mean_psnr = np.mean(psnrs)
    print_psnr = "Mean PSNR over the test set: {0:.2f}".format(mean_psnr)
    print(print_psnr)
    mean_iters = np.mean(iters)
    print_iters = "Mean iterations over the test set: {0:.2f}".format(mean_iters)
    print(print_iters)
    mean_Lip = np.mean(Lip)
    print_Lip = "Mean L over the test set: {0:.2f}".format(mean_Lip)
    print(print_Lip)
    mean_time = np.mean(times)
    print_time = "Mean reconstruction time over the test set: {0:.2f} seconds".format(
        mean_time
    )
    print(print_time)

    if logger is not None:
        logger.info(print_psnr)
        logger.info(print_iters)
        logger.info(print_Lip)
        logger.info(print_time)

    return mean_psnr, x_out, y_out, recon_out
