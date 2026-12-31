"""Reconstruct CBSD68 with an RGB P-L2 checkpoint, or BSD68 with a grayscale baseline."""
import argparse
import math
from pathlib import Path

import torch
from tdv.datasets import get_dataset
from tdv.evaluate import evaluate
from tdv.model import TDV, k1_norm_for
from tdv.operators import get_operator
from tdv.parameter_learning_wrapper import ParameterLearningWrapper


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--evaluation_mode", choices=("IFT", "JFB", "Score"), default="IFT")
    noise = parser.add_mutually_exclusive_group()
    noise.add_argument("--peak", type=float, nargs="+")
    noise.add_argument("--sigma", type=float, help="Gaussian sigma (0-255)")
    parser.add_argument("--seed", type=int, default=1)
    for name in ("only_first", "save_results"):
        parser.add_argument("--" + name, nargs="?", const=True, default=False,
                            type=lambda s: s.lower() in ("true", "1", "yes"))
    args = parser.parse_args()
    if args.peak and not all(0 < p < math.inf for p in args.peak):
        parser.error("--peak requires finite positive values")
    if args.weights is None:
        if args.peak:
            parser.error("Supply an RGB P-L2 checkpoint with --weights")
        args.weights = (Path("weights/score_parameter_fitting_for_Denoising/TDV_fitted_parameters_with_IFT_for_Denoising.pt")
                        if args.evaluation_mode == "Score" else
                        Path(f"weights/bilevel_Denoising/TDV_bilevel_{args.evaluation_mode}_for_Denoising.pt"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    weights = torch.load(args.weights, map_location=device, weights_only=True)
    channels = weights["regularizer.K1.weight"].shape[1]
    if channels == 3 and args.sigma is None and args.peak is None:
        args.peak = [50.]
    reg = TDV(in_channels=channels, k1_norm=k1_norm_for(args.weights)).to(device)
    model = ParameterLearningWrapper(reg, device=device)
    model.load_state_dict(weights)
    dataset = get_dataset("CBSD68" if channels == 3 else "BSD68")
    physics, fidelity = get_operator("Denoising", device)
    if args.sigma is not None:
        physics.sigma = args.sigma / 255
    for peak in args.peak or [None]:
        torch.manual_seed(args.seed)
        label = f"peak{peak:g}" if peak else f"sigma{physics.sigma * 255:g}"
        print(label)
        folder = Path("resultados/denoising") / args.weights.stem / label
        if args.save_results:
            folder.mkdir(parents=True, exist_ok=True)
        evaluate(physics, fidelity, dataset, model, 1., 0.1, 1000, 1e-4, peak=peak, seed=args.seed,
                 only_first=args.only_first, device=device, save_path=folder if args.save_results else None)


if __name__ == "__main__":
    main()
