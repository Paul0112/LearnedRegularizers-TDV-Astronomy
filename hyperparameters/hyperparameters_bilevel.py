"""
In this file, we define the hyperparameters for the training_bilevel script.
The hyperparameters might depend on the regularizer and the task.
We state a short comment about the function of the hyperparameter after the definition.
"""

import argparse


def get_bilevel_hyperparameters(regularizer_name, problem):
    if not problem in ["Denoising", "Denoising3D"]:
        raise ValueError("Unknown Problem!")
    if not regularizer_name in ["TDV"]:
        raise ValueError("Unknown Regularizer!")
    args = argparse.Namespace()

    # hyperparmaters which are the same for all settings:
    args.score_sigma = 3e-2  # noise level for pretraining
    args.adabelief = True  # chooses optimizer
    args.jacobian_regularization = True  # whether to use Jacobian regularization

    if regularizer_name == "TDV":

        args.pretrain_weight_decay = 0  # weight decay in pretraining
        args.pretrain_alpha = True  # set to False to fix alpha during pretraining

        if problem in ["Denoising", "Denoising3D"]:
            args.pretrain_epochs = 7500  # number of epochs in pretraining
            args.jacobian_regularization_parameter = (
                1e-4  # Jacobian regularization parameter
            )
            args.fitting_lr = 0.005  # learning rate in the parameter fitting phase
            args.lr = 1e-4  # learning rate in the bilevel phase
            args.do_parameter_fitting = (
                True  # set to False to omit the parameter fitting phase
            )
            args.pretrain_scale = True  # set to False to fix scale during pretraining
            args.parameter_fitting_init = (
                1.0  # initialization of the regularization parameter
            )

    return args
