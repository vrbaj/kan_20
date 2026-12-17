"""
This script performs a grid search for a Multilayer Perceptron (MLP) model on the women and men datasets.
It is evaluated in the same way as the classical classifiers in ml_pipeline.py and KAN in kan_params_search.py
(the common parts are in src/cv_common.py): stratified 10-fold cross-validation (shuffle=True, random_state=42,
i.e. identical folds), MinMax scaling and KMeansSMOTE resampling fitted on the training folds only, full-batch
LBFGS (one iteration per epoch, strong Wolfe line search), and mean/std of the test fold metrics reported for
every evaluated hyperparameter combination (label smoothing, activation function, architecture, number of epochs).

The number of training epochs is treated as a hyperparameter in the same way as GridSearchCV treats any other
hyperparameter: one epoch count is selected for all 10 folds, it is never selected per fold.

Outputs in results_mlp/<sex>/:
  results_all_epochs.csv  mean/std of all metrics for every configuration AND every epoch (one row per epoch),
                          so that the configuration and the number of epochs can be selected by any rule later
  results.csv             one row per configuration at the epoch with the highest mean test UAR
                          (the same columns as results.csv produced by ml_pipeline.py)
  smoothing*/<activation>/<arch>/mlp_res_<fold>.pickle
                          raw per-fold, per-epoch results (confusion matrix counts, UAR, training loss)
"""
import os
from itertools import product
from pathlib import Path

import numpy as np
import torch
from torch import nn

from src import cv_common as cv
from src.cv_common import arch_to_str

cv.set_seed(cv.RANDOM_SEED)

# computational device: for these small networks and full-batch LBFGS the CPU is ~17x faster than the GPU
# (kernel launch and synchronization overhead), the configurations are evaluated in parallel processes instead
DEVICE = torch.device("cpu")
DTYPE = torch.float32
torch.set_default_dtype(DTYPE)
# number of parallel worker processes (each uses a single torch thread)
N_JOBS = max(1, (os.cpu_count() or 2) - 2)

# Increase when the model, the training or the stored results change in a way that keeps the directory names,
# so that the cached results are retrained.
# 2: training loss recorded after the LBFGS update
# 3: numerical failures detected and recorded (failed_epoch), objective validated, environment in the key
CACHE_VERSION = 3

# label smoothing values of the cross-entropy loss, same as in kan_params_search.py
EVALUATED_SMOOTHING = [0.0, 0.1, 0.2]

# Evaluated activation functions of the hidden layers (name -> module factory)
ACTIVATIONS = {
    "tanh": nn.Tanh,
    "relu": nn.ReLU,
    "gelu": nn.GELU,
    "swish": nn.SiLU,  # swish with beta = 1
    "sigmoid": nn.Sigmoid,
    "leakyrelu0.005": lambda: nn.LeakyReLU(negative_slope=0.005),
    "leakyrelu0.01": lambda: nn.LeakyReLU(negative_slope=0.01),
    "leakyrelu0.05": lambda: nn.LeakyReLU(negative_slope=0.05),
    "leakyrelu0.1": lambda: nn.LeakyReLU(negative_slope=0.1),
}
PARAM_COLUMNS = ["arch", "activation", "label_smoothing"]


# Define the MLP model
class MLP(nn.Module):
    """
    Multilayer Perceptron (MLP) neural network model.
    """
    def __init__(self, layer_sizes, activation="tanh"):
        """
        Initialize the MLP model.
        :param layer_sizes: (list of int) List containing the number of neurons in each layer.
        :param activation: (str) Name of the hidden layers activation function (key of ACTIVATIONS).
        """
        super().__init__()
        layers = []
        for i in range(len(layer_sizes) - 1):
            layers.append(nn.Linear(layer_sizes[i], layer_sizes[i + 1]))
            layers.append(ACTIVATIONS[activation]())
        layers.append(nn.Linear(layer_sizes[-1], 2))  # Two output neurons
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        """
        Forward pass through the MLP model.
        :param x: (torch.Tensor) The input tensor to the model.
        :returns: (torch.Tensor) The output tensor from the model.
        """
        return self.network(x)


def mlp_objective(label_smoothing):
    """
    Training objective of the MLP: cross-entropy without regularization.
    """
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    def objective(model, X, y):
        loss = criterion(model(X), y)
        return loss, loss
    return objective


def train_and_evaluate(model, fold, epochs, label_smoothing=0.0):
    """
    Train the MLP model (full batch LBFGS) and evaluate it on the test fold after every epoch.
    :returns: (dict) per-epoch confusion matrix counts, UAR and training loss
    """
    return cv.train_and_evaluate(model, fold, epochs, mlp_objective(label_smoothing))


def define_mlp_archs(input_size):
    """
    Define the evaluated MLP architectures for the given number of input features.
    :param input_size: (int) number of input features
    :returns: (list of list of int) evaluated layer sizes
    """
    steps = list(np.linspace(0, 2, 21))
    mlp_archs = []
    for first in steps:
        first_layer = input_size * 2 - int(first * input_size)
        if first_layer > 0:
            mlp_archs.append([input_size, first_layer])
        for second in steps:
            second_layer = input_size * 2 - int(second * input_size)
            if first_layer >= second_layer > 0:
                mlp_archs.append([input_size, first_layer, second_layer])
    return mlp_archs


def count_parameters(arch):
    """
    Number of trainable parameters (weights and biases) of the MLP with the given layer sizes and 2 outputs.
    """
    widths = list(arch) + [2]
    return sum(n_in * n_out + n_out for n_in, n_out in zip(widths[:-1], widths[1:]))


def load_or_train(result_file, fold, arch, smoothing, activation):
    """
    Load cached results of one fold if they are valid for the current data, fold and settings,
    otherwise train and store them (allows resuming).
    """
    key = cv.cache_key(fold, CACHE_VERSION, cv.environment(DEVICE), arch=[int(width) for width in arch],
                       activation=activation, label_smoothing=float(smoothing))

    def train():
        model = MLP(arch, activation).to(DEVICE)
        return train_and_evaluate(model, fold, cv.N_EPOCHS, label_smoothing=smoothing)
    return cv.load_or_train(result_file, key, train)


def evaluate_setting(results_path, folds, smoothing, activation, arch):
    """
    Evaluate one configuration on all CV folds (runs in a worker process).
    :returns: (pd.DataFrame) per-epoch summary of the configuration
    """
    torch.set_num_threads(1)
    result_dir = results_path.joinpath(f"smoothing{smoothing}", activation, arch_to_str(arch))
    fold_results = [load_or_train(result_dir.joinpath(f"mlp_res_{idx + 1}.pickle"),
                                  fold, arch, smoothing, activation)
                    for idx, fold in enumerate(folds)]
    return cv.summarize_epochs(fold_results, {
        "arch": arch_to_str(arch),
        "n_hidden_layers": len(arch) - 1,
        "n_params": count_parameters(arch),
        "activation": activation,
        "label_smoothing": smoothing,
    })


def main(sex: str = "women"):
    """
    MLP grid search with stratified 10-fold CV for the given sex.
    :param sex: "women" or "men"
    """
    X, y = cv.load_dataset(sex)
    folds = cv.prepare_folds(X, y, dtype=DTYPE, device=DEVICE)
    settings = [{"smoothing": smoothing, "activation": activation, "arch": arch}
                for smoothing, activation, arch in product(EVALUATED_SMOOTHING, ACTIVATIONS,
                                                           define_mlp_archs(X.shape[1]))]
    cv.run_grid(Path(".", "results_mlp", sex), folds, settings, evaluate_setting, PARAM_COLUMNS,
                n_jobs=N_JOBS, desc=f"mlp {sex}")


if __name__ == "__main__":
    for current_sex in ["women", "men"]:
        print(f"Computing mlp for {current_sex}")
        main(current_sex)
