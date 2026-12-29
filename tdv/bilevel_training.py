"""
This file specifies the bilevel-JFB and bilevel-IFT routines for training the learned regularizers.
The input arguments are defined by the comments in the function header.

We refer to Section 3.1 of the paper and the references therein for theoretical backgrounds.
"""

import torch
import numpy as np
from tqdm import tqdm
from deepinv.loss.metric import PSNR
from deepinv.optim.utils import minres
from .nmAPG import reconstruct_nmAPG
import copy
import os
import time
from .adabelief import AdaBelief
from . import wandb_min
from .noise import zone_noise


def lr_at(it, lr0, n0, n_total):
    """Learning rate of iteration `it` (0-based): constant lr0 up to n0, then a smooth decay to
    lr0 / 10 at the last iteration n_total - 1."""
    return lr0 if it <= n0 else lr0 * 0.1 ** ((it - n0) / max(n_total - 1 - n0, 1))


def bilevel_training(
    regularizer,  # regularizer to be trained
    physics,  # physics defining the forward operator and noise level (cf deepinv documentation for physics)
    data_fidelity,  # data fidelity term for the variational problem (cf deepinv documentation for data fidelity terms of type deepinv.optim.data_fidelity)
    lmbd,  # regularization parameter in the variational problem
    train_dataloader,  # torch.utils.data.DataLoader object for loading the training data
    val_dataloader,  # torch.utils.data.DataLoader object for loading the validation data
    epochs=100,  # number of epochs
    mode="IFT",  # hypergradient computation mode. Choices are "IFT" and "JFB"
    lower_level_step_size=1e-1,  # initial step size for the lower level problem
    lower_level_max_iter=1000,  # maximal number of iterations in the lower level problem
    lower_level_tol_train=1e-4,  # convergence tolerance for the lower level solver during training
    lower_level_tol_val=1e-4,  # convergence tolerance for the lower level solver during validation
    minres_max_iter=1000,  # maximal number of iterations in the linear system solver for mode == "IFT", no effect for mode "JFB"
    minres_tol=1e-6,  # convergence tolerance in the linear system solver for mode == "IFT", no effect for mode "JFB"
    jfb_step_size_factor=1.0,  # gradient scaling for mode == "JFB", no effect for mode == "IFT"
    lr=0.005,  # learning rate
    lr_decay=0.99,  # exponential learning rate decay factor applied after each epoch
    momentum_optim=None,  # defines the momentum parameters in the optimizer (None for using the defaults)
    reg=False,  # If reg is set to True, we apply Jacobian regularization
    reg_para=1e-5,  # regularization parameter for the Jacobian regularization
    reg_batch=None,  # samples per pass of the Jacobian regularization (None: the whole batch): same gradient, less memory
    adabelief=False,  # If True, we use Adabelief instead of Adam as an optimizer
    device="cuda" if torch.cuda.is_available() else "cpu",  # specifies the used device
    verbose=False,  # set True for a couple of debug prints during training
    validation_epochs=20,  # validation is done every validation_epochs epochs
    logger=None,  # a logger object using the standard Python logging utilities
    dynamic_range_psnr=False,  # use a PSNR with adaptive range for validation
    savestr=None,  # specify a path to save checkpoints
    upper_loss=lambda x, y: torch.sum(
        ((x - y) ** 2).view(x.shape[0], -1), -1
    ),  # loss function used in the upper level problem
    # (sigma_min, sigma_max): blind noise, sigma uniform per sample (lmbd unchanged); None keeps the
    # noise of physics
    sigma_range=None,
    zones=False,  # with sigma_range: the noise of noise.py (zones and correlated); the validation is always white
    sigma_val=None,  # noise levels of the validation (seeded, the same every time); selection by their mean PSNR
    wandb_run=None,  # a run from utils.wandb_min.open_run (None: no tracking)
    channels_last=False,  # NHWC memory format for the regularizer and the training batches
    # [(end_iteration, tol, bf16), ...]: the lower-level tol of TRAINING and the regularizer in bf16 by
    # iteration (overrides epochs, lower_level_tol_train and the ExponentialLR); the validation is
    # always TF32
    stages=None,
    # with stages: from this iteration N0 on, lr(it) = lr0 * 0.1^((it - N0) / (last - N0)), every iteration
    lower_lr_from=None,
    # validate every this many iterations and at the end (isolated RNG) instead of every validation_epochs
    val_every_iterations=None,
    # with val_every_iterations and savestr, every validation leaves in savestr + "_state.pt" (the last one only)
    # what is needed to go on from there; True: go on from that file. The validation must fall at an end of epoch
    resume=False,
    # regularizer -> dict of QSM metrics (qsm_tdv3d.evaluador), at the start and every qsm_every_epochs epochs. It only
    # reports: the best network is still chosen by PSNR. With savestr, the weights of each evaluation are kept
    evaluate_qsm=None,
    qsm_every_epochs=1,
):
    max_iterations = None
    if stages is not None:
        max_iterations = stages[-1][0]
        epochs = -(-max_iterations // len(train_dataloader))
    assert lower_lr_from is None or (max_iterations is not None and lower_lr_from < max_iterations)
    assert val_every_iterations is not None or validation_epochs <= epochs, (
        "validation_epochs cannot be greater than epochs. "
        "If validation_epochs > epochs, no validation will occur, "
        "best_regularizer_state will remain unchanged, and the returned model will be identical to the initial state."
    )

    def jac_pow_loss(x, M=50, tol=1e-2):
        eps = 1e-5
        dims = tuple(range(1, x.ndim))  # images or volumes
        x = x.requires_grad_(True)
        grad = regularizer.grad(x)
        with torch.no_grad():
            hvp = torch.randn_like(x)
            nu = torch.zeros(x.size(0), *(1,) * len(dims), device=x.device)
            for _ in range(M):
                nu_old = nu.clone()
                ev_norm = torch.nn.functional.normalize(hvp, dim=dims, eps=eps)
                hvp = torch.autograd.grad(
                    grad, x, grad_outputs=ev_norm, retain_graph=True, create_graph=False
                )[0]
                nu = (hvp * ev_norm).sum(dim=dims, keepdim=True)
                diff_nu = (nu.abs() - nu_old.abs()).abs() / nu.abs().clamp_min(eps)
                if diff_nu.max() < tol:
                    break
        ev_norm = (
            torch.nn.functional.normalize(hvp, dim=dims, eps=eps)
            .detach()
            .contiguous()
        )
        hvp = torch.autograd.grad(grad, x, grad_outputs=ev_norm, create_graph=True)[0]
        return torch.sum(hvp**2)

    if adabelief:
        momentum_optim = (0.5, 0.9) if momentum_optim is None else momentum_optim
        optimizer = AdaBelief(
            [
                {"params": regularizer.parameters(), "lr": lr},
            ],
            lr=lr,
            betas=(0.5, 0.9),
        )
    else:
        momentum_optim = (0.9, 0.999) if momentum_optim is None else momentum_optim
        optimizer = torch.optim.Adam(
            regularizer.parameters(), lr=lr, betas=momentum_optim
        )
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=lr_decay)
    it = 0  # completed optimizer steps
    t_start = time.time()
    # channels_last: NHWC for 2D images, NDHWC for 3D volumes (the model's dimension is read off its weights)
    fmt = torch.channels_last_3d if any(p.ndim == 5 for p in regularizer.parameters()) else torch.channels_last
    if channels_last:
        regularizer.to(memory_format=fmt)
    last_val_it = -1
    if dynamic_range_psnr:
        psnr = PSNR(max_pixel=None)
    else:
        psnr = PSNR()

    loss_train = []
    loss_val = []
    psnr_train = []
    psnr_val = []

    best_val_psnr = -float("inf")
    best_regularizer_state = copy.deepcopy(regularizer.state_dict())

    def masked_psnr(xhat, x, m):
        # PSNR (max 1) of the voxels inside the mask m, per sample
        dims = tuple(range(1, x.ndim))
        mse = (m * (xhat - x) ** 2).sum(dim=dims) / m.sum(dim=dims).clamp(min=1)
        return 10 * torch.log10(1.0 / mse)

    def observe(x, sigma, generator=None):
        """y = A x + sigma * n with one sigma per sample. Blind: sigma only generates the data, as in
        the chapter and in Kobler's TDV; the weight of R is the learned alpha alone (lmbd unchanged)."""
        Ax = physics.A(x)
        noise = torch.randn(Ax.shape, generator=generator, device=Ax.device, dtype=Ax.dtype)
        return Ax + sigma.view(-1, *([1] * (Ax.ndim - 1))) * noise

    def validate(epoch, it):
        nonlocal best_val_psnr, best_regularizer_state
        regularizer.eval()
        with torch.no_grad():
            # With variable noise: every validation at each level of sigma_val, with the same
            # noise each time (a seeded generator per level), and the mean over the levels.
            levels = [None] if sigma_val is None else list(sigma_val)
            val_loss_epoch = 0
            val_psnr_epoch = 0
            psnr_levels = []
            for k, level in enumerate(levels):
                if level is not None:
                    gen = torch.Generator(device=device).manual_seed(k)
                loss_level = 0
                psnr_level = 0
                for x_val in tqdm(
                    val_dataloader, desc=f"Epoch {epoch+1}/{epochs} - Val"
                ):
                    # items (x, m) (the 3D brains): the noisy input is masked, as in the ADMM, and the loss
                    # and PSNR count only the voxels inside m
                    m = None
                    if isinstance(x_val, (list, tuple)):
                        x_val, m = x_val
                        m = m.to(device).to(torch.float32)
                    x_val = x_val.to(device).to(torch.float32)
                    if level is None:
                        y_val = physics(x_val)
                    else:
                        sigma = torch.full((x_val.shape[0],), level, device=device)
                        y_val = observe(x_val, sigma, generator=gen)
                    if m is not None:
                        y_val = y_val * m
                    x_val_noisy = physics.A_dagger(y_val)

                    x_recon_val = reconstruct_nmAPG(
                        y_val,
                        physics,
                        data_fidelity,
                        regularizer,
                        lmbd,
                        lower_level_step_size,
                        lower_level_max_iter,
                        lower_level_tol_val,
                        verbose=verbose,
                        x_init=x_val_noisy,
                    )

                    if m is None:
                        loss_level += upper_loss(x_val, x_recon_val).mean().item()
                        psnr_level += psnr(x_recon_val, x_val).mean().item()
                    else:
                        loss_level += upper_loss(m * x_val, m * x_recon_val).mean().item()
                        psnr_level += masked_psnr(x_recon_val, x_val, m).mean().item()
                val_loss_epoch += loss_level / len(levels)
                val_psnr_epoch += psnr_level / len(levels)
                psnr_levels.append(psnr_level / len(val_dataloader))

            mean_val_loss = val_loss_epoch / len(val_dataloader)
            mean_val_psnr = val_psnr_epoch / len(val_dataloader)
            loss_val.append(mean_val_loss)
            psnr_val.append(mean_val_psnr)
            if sigma_val is not None:
                by_level = ", ".join(
                    f"sigma {255 * l:.1f}/255: {p:.2f}"
                    for l, p in zip(levels, psnr_levels)
                )
                print(f"[Epoch {epoch+1}] Val PSNR by level: {by_level}")
                if logger is not None:
                    logger.info(f"[Epoch {epoch+1}] Val PSNR by level: {by_level}")

            print_str = f"[Epoch {epoch+1}] Val Loss: {mean_val_loss:.2E}, PSNR: {mean_val_psnr:.2f}"
            hours = (time.time() - t_start) / 3600
            if val_every_iterations is not None:
                print_str += f", it {it}, {hours:.2f} h, lr {optimizer.param_groups[0]['lr']:.3E}"
            print(print_str)
            wandb_min.log(wandb_run, {"val/psnr": mean_val_psnr, "val/loss": mean_val_loss, "wall_hours": hours,
                                      **({f"val/psnr_sigma{255 * l:.3g}": p for l, p in zip(levels, psnr_levels)}
                                         if sigma_val is not None else {})}, it)

            if savestr is not None:
                torch.save(
                    regularizer.state_dict(),
                    savestr
                    + (f"_it{it}" if val_every_iterations is not None else "_epoch_" + str(epoch))
                    + ".pt",
                )

            if logger is not None:
                logger.info(print_str)

            # ---- Save best regularizer based on validation PSNR ----
            if mean_val_psnr > best_val_psnr:
                best_val_psnr = mean_val_psnr
                best_regularizer_state = copy.deepcopy(regularizer.state_dict())

    def validate_isolated(epoch, it):
        # the RNG of the training stays untouched and every validation uses the same noise
        devices = [device] if torch.device(device).type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(0)
            validate(epoch, it)

    def save_state():
        if savestr is None:
            return
        state = dict(
            it=it, model=regularizer.state_dict(), optimizer=optimizer.state_dict(),
            best_val_psnr=best_val_psnr, best_model=best_regularizer_state, rng=torch.get_rng_state(),
            rng_cuda=torch.cuda.get_rng_state(device) if torch.device(device).type == "cuda" else None,
        )
        torch.save(state, savestr + "_state.tmp")
        os.replace(savestr + "_state.tmp", savestr + "_state.pt")  # a cut while writing leaves the previous one

    def report_qsm(epoch, it):
        t0 = time.time()
        metrics = evaluate_qsm(regularizer)
        msg = f"[Epoch {epoch+1}] QSM: " + ", ".join(f"{k.removeprefix('qsm/')} {v:.4g}" for k, v in metrics.items())
        msg += f", it {it}, {time.time() - t0:.0f} s"
        print(msg, flush=True)
        if logger is not None:
            logger.info(msg)
        wandb_min.log(wandb_run, metrics, it)
        if savestr is not None:
            torch.save(regularizer.state_dict(), f"{savestr}_it{it}.pt")

    if evaluate_qsm is not None and not resume:
        report_qsm(-1, 0)  # the starting point, before the long validation
    if resume:
        state = torch.load(savestr + "_state.pt", map_location="cpu")
        it = last_val_it = state["it"]
        assert it % len(train_dataloader) == 0, "the state is not at an end of epoch"
        regularizer.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        best_val_psnr, best_regularizer_state = state["best_val_psnr"], state["best_model"]
        torch.set_rng_state(state["rng"])
        if state["rng_cuda"] is not None:
            torch.cuda.set_rng_state(state["rng_cuda"], device)
        print(f"resumed at iteration {it}", flush=True)
    elif val_every_iterations is not None:
        validate_isolated(-1, 0)  # the starting point
        save_state()
        regularizer.train()
    track = wandb_min.ParamTracker(regularizer)
    for epoch in range(it // len(train_dataloader), epochs):
        # ---- Training ----
        regularizer.train()
        train_loss_epoch = 0
        train_psnr_epoch = 0
        epoch_t0, val_time_epoch, steps_sum, caps = time.time(), 0.0, 0, 0
        grad_acc = {}

        train_step = 0
        for x in (
            progress_bar := tqdm(
                train_dataloader,
                desc=f"Epoch {epoch+1}/{epochs} - Train",
                total=len(train_dataloader),
            )
        ):
            train_step += 1
            if lower_lr_from is not None:
                for group in optimizer.param_groups:
                    group["lr"] = lr_at(it, lr, lower_lr_from, max_iterations)
            m = None  # items (x, m), 3D: as in validate, the noisy input is masked and only the inside counts
            if isinstance(x, (list, tuple)):
                x, m = x
                m = m.to(device).to(torch.float32)
            x = x.to(device).to(torch.float32)
            if channels_last:
                x = x.contiguous(memory_format=fmt)
            if sigma_range is None:
                y = physics(x)
            elif zones:
                Ax = physics.A(x)
                y = Ax + zone_noise(Ax, sigma_range)
            else:
                # blind sigma, uniform per sample
                sigma = sigma_range[0] + (sigma_range[1] - sigma_range[0]) * torch.rand(
                    x.shape[0], device=x.device
                )
                y = observe(x, sigma)
            if m is not None:
                y = y * m
            x_noisy = physics.A_dagger(y)

            tol_now, bf16_now = lower_level_tol_train, False
            if stages is not None:
                stage_now = next(k for k, st in enumerate(stages) if it < st[0])
                _, tol_now, bf16_now = stages[stage_now]
                if it == (0 if stage_now == 0 else stages[stage_now - 1][0]):
                    msg = (
                        f"[it {it}] stage {stage_now}: nmAPG tol {tol_now:g} in "
                        f"{'bf16' if bf16_now else 'TF32'}"
                    )
                    print(msg, flush=True)
                    if logger is not None:
                        logger.info(msg)

            x_recon, x_stats = reconstruct_nmAPG(
                y,
                physics,
                data_fidelity,
                regularizer,
                lmbd,
                lower_level_step_size,
                lower_level_max_iter,
                tol_now,
                verbose=verbose,
                x_init=x_noisy,
                return_stats=True,
                bf16=bf16_now,
            )
            steps_sum += x_stats["steps"] + 1
            caps += x_stats["steps"] + 1 == lower_level_max_iter

            optimizer.zero_grad()
            loss_fn = lambda x_in: (upper_loss(x, x_in) if m is None else upper_loss(m * x, m * x_in)).mean()
            train_loss_epoch += loss_fn(x_recon).item()
            train_psnr_epoch += (psnr(x_recon, x) if m is None else masked_psnr(x_recon, x, m)).mean().item()
            progress_bar.set_description(
                "used {0} of {1} steps, Loss: {2:.2E}, PSNR: {3:.2f}".format(
                    x_stats["steps"] + 1,
                    lower_level_max_iter,
                    train_loss_epoch / train_step,
                    train_psnr_epoch / train_step,
                )
            )
            if x_stats["steps"] + 1 == lower_level_max_iter:
                print("maxiter hit...")
                if logger is not None:
                    logger.info(f"maxiter hit in iteration {train_step}")

            x_recon = x_recon.detach()

            if reg and (train_step % 5) == 1:
                norm_sq = 0.0
                for part in x_recon.split(reg_batch or len(x_recon)):
                    part_sq = jac_pow_loss(part) / len(x_recon)
                    (reg_para * part_sq).backward()
                    norm_sq += part_sq.item()
                print(f"Jac_Loss: {norm_sq}")
                if logger is not None:
                    logger.info(f"Jac Loss {norm_sq}")
                if norm_sq < 200:  # only penalized above 200 (batch mean)
                    optimizer.zero_grad()

            if mode == "IFT":
                x_recon = x_recon.requires_grad_(True)
                grad_loss = torch.autograd.grad(
                    loss_fn(x_recon), x_recon, create_graph=False
                )[0].detach()

                inner_grad = data_fidelity.grad(
                    x_recon, y, physics
                ) + lmbd * regularizer.grad(x_recon)

                def hvp_fn(v):
                    return torch.autograd.grad(
                        inner_grad,
                        x_recon,
                        grad_outputs=v,
                        retain_graph=True,
                    )[0]

                q = minres(hvp_fn, grad_loss, max_iter=minres_max_iter, tol=minres_tol)

                params = [p for p in regularizer.parameters() if p.requires_grad]
                hypergrads = torch.autograd.grad(
                    outputs=inner_grad,
                    inputs=params,
                    grad_outputs=q,
                    retain_graph=False,  # Finally release the graph memory here
                )
                with torch.no_grad():
                    for p, hg in zip(params, hypergrads):
                        if p.grad is None:
                            p.grad = -hg.detach()
                        else:
                            p.grad -= hg.detach()

            elif mode == "JFB":
                L = x_stats["L"]
                grad = data_fidelity.grad(
                    x_recon, y, physics
                ) + lmbd * regularizer.grad(x_recon)
                x_recon = x_recon - jfb_step_size_factor / L * grad
                loss = loss_fn(x_recon)
                loss.backward()
            else:
                raise NameError("unknwon mode!")
            if wandb_run is not None:
                for k, v in wandb_min.grad_norms(regularizer).items():
                    grad_acc[k] = grad_acc.get(k, 0.0) + v
            optimizer.step()
            it += 1
            if val_every_iterations is not None and it % val_every_iterations == 0:
                t0 = time.time()
                validate_isolated(epoch, it)
                save_state()
                regularizer.train()
                last_val_it = it
                val_time_epoch += time.time() - t0
            if it == max_iterations:
                break
            if logger is not None and train_step % 10 == 0:
                logger.info(
                    f"Step {train_step}, Train PSNR {train_psnr_epoch/train_step}"
                )

        if max_iterations is None:
            scheduler.step()
        mean_train_loss = train_loss_epoch / train_step
        mean_train_psnr = train_psnr_epoch / train_step
        loss_train.append(mean_train_loss)
        psnr_train.append(mean_train_psnr)

        print_str = f"[Epoch {epoch+1}] Train Loss: {mean_train_loss:.2E}, PSNR: {mean_train_psnr:.2f}"
        if hasattr(regularizer, "alpha") and hasattr(regularizer, "scale"):
            print_str += f", alpha {regularizer.alpha.item():.4f}, scale {regularizer.scale.item():.4f}"
        s_it = (time.time() - epoch_t0 - val_time_epoch) / train_step
        cur_lr = optimizer.param_groups[0]["lr"]
        if max_iterations is not None:
            print_str += (
                f", it {it}, lr {cur_lr:.3E}, {s_it:.2f} s/it, "
                f"nmAPG steps {steps_sum / train_step:.0f}, maxiter hits {caps}"
            )
        print(print_str)
        if logger is not None:
            logger.info(print_str)
        wandb_min.log(
            wandb_run,
            {"train/loss": mean_train_loss, "train/psnr": mean_train_psnr, "lr": cur_lr, "train/s_per_it": s_it,
             "train/nmapg_steps": steps_sum / train_step, "train/maxiter_hits": caps,
             "wall_hours": (time.time() - t_start) / 3600,
             **{k: v / train_step for k, v in grad_acc.items()}, **(track() if wandb_run is not None else {})},
            it,
        )

        # ---- Validation ----
        if val_every_iterations is None and (epoch + 1) % validation_epochs == 0:
            validate(epoch, it)
        if evaluate_qsm is not None and (epoch + 1) % qsm_every_epochs == 0:
            report_qsm(epoch, it)

    if val_every_iterations is not None and last_val_it != it:
        validate_isolated(epochs - 1, it)

    # Load best regularizer
    regularizer.load_state_dict(best_regularizer_state)

    return regularizer, loss_train, loss_val, psnr_train, psnr_val
