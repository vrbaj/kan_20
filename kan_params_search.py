"""
KAN hyperparameter and architecture search.

KAN is evaluated in exactly the same way as the MLP in mlp_pipeline.py and comparably with the classical
classifiers in ml_pipeline.py (the common parts are in src/cv_common.py): stratified 10-fold cross-validation
(shuffle=True, random_state=42, i.e. identical folds), MinMax scaling and KMeansSMOTE resampling fitted on the
training folds only (identical resampled data), full-batch LBFGS with one iteration per epoch and strong Wolfe
line search, the same number of epochs, and mean/std of the test fold metrics reported for every evaluated
configuration (spline grid, spline order k, regularization metric and entropy regularization or no
regularization, label smoothing, architecture, number of epochs).

The training objective is the same as in PyKAN's KAN.fit(): cross-entropy (with label smoothing)
+ LAMB * KAN regularization (reg_metric, lamb_l1=1, lamb_entropy), without grid updates. Unregularized KANs
(reg_metric "none") are trained with the cross-entropy only (KAN.fit() with lamb=0); the entropy weight does not
apply to them, so they are evaluated once per configuration (lamb_entropy empty/None). KAN.fit() itself is
not used, because it does not allow setting the LBFGS iterations per step (its LBFGS uses max_iter=20, i.e. one
"step" was 20 iterations).

The number of training epochs is treated as a hyperparameter in the same way as GridSearchCV treats any other
hyperparameter: one epoch count is selected for all 10 folds, it is never selected per fold.

Outputs in results_kan/<sex>/:
  results_all_epochs.csv  mean/std of all metrics for every configuration AND every epoch (one row per epoch)
  results.csv             one row per configuration at the epoch with the highest mean test UAR
                          (the same columns as results.csv produced by ml_pipeline.py)
  g<grid>_k<k>_entropy<e>_smoothing<s>_reg<metric>/<arch>/kan_res_<fold>.pickle
                          raw per-fold, per-epoch results (confusion matrix counts, UAR, training loss,
                          training objective including the regularization)
"""
import contextlib
import os
import shutil
import subprocess
import tempfile
import warnings
from itertools import product
from pathlib import Path

import numpy as np
import torch
from joblib.externals.loky import get_reusable_executor
from torch import nn
from kan import KAN

from src import cv_common as cv
from src.cv_common import arch_to_str

cv.set_seed(cv.RANDOM_SEED)
# deterministic cuBLAS when running on the GPU (must be set before the first cuBLAS call)
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

# float64 is the chosen precision (as in the original script). In float32 the same configuration gave different
# results on CPU with 1 thread, CPU with 8 threads and GPU (2 configurations tested, 100 epochs). In float64 these
# tests gave identical results, and a CPU/GPU comparison of one configuration and fold over 100 epochs gave
# identical test confusion counts (training loss difference < 2e-6). This is not a general guarantee of
# bit-identical results across devices or library versions, therefore the device and the torch/PyKAN versions
# are part of the cache key.
DTYPE = torch.float64
torch.set_default_dtype(DTYPE)
# computational device and number of parallel worker processes (each uses a single torch thread).
# Without CUDA MPS (Multi-Process Service) the processes sharing the GPU are time-sliced, the small KAN kernels
# of different processes never run concurrently and the throughput saturates at ~4 processes. With MPS they run
# concurrently. Measured throughput (100-epoch trainings per hour, random sample of the grid incl. unregularized
# KANs, RTX 3090 Ti, Ryzen 9 5900X 12 cores / 24 threads):
#   GPU without MPS: 1 process 1131, 2: 1237, 4: 1319, 8: 1342, 16: 1339 (GPU "utilization" ~98% from 4 on)
#   GPU with MPS:    1 process 1132, 4: 3251, 8: 4247, 16: 4866, 20: 5006, 24: 5338, 32: 5916
#                    (32 processes: peak GPU memory 20.2 of 24.5 GB, therefore 24 are used)
#   CPU:             4 processes 430, 12: 330, 22: 193 (memory bandwidth bound)
# Results with and without MPS were bit-identical (3 configurations, 100 epochs).
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# start a private MPS daemon for the run (see cuda_mps()); set to False to run without MPS
USE_MPS = True
N_JOBS_MPS = 24
N_JOBS = 4  # without MPS (or on the CPU)

# Increase when the model, the training or the stored results change in a way that keeps the directory names,
# so that the cached results are retrained.
# 2: numerical failures detected and recorded (failed_epoch), objective validated, environment in the key
CACHE_VERSION = 2

# overall regularization strength and l1 penalty strength (PyKAN KAN.fit() lamb and its default lamb_l1)
LAMB = 0.001
LAMB_L1 = 1.0
EVALUATED_KS = [3, 4, 5]
EVALUATED_GRIDS = [5, 6, 7, 8]
EVALUATED_ENTROPY = [0.01, 0.1, 1.0]
# label smoothing values of the cross-entropy loss, same as in mlp_pipeline.py
EVALUATED_SMOOTHING = [0.0, 0.1, 0.2]
# 'edge_forward_sum' (evaluated by the original script) is replaced by unregularized KANs: during training the
# symbolic branch is disabled, so its statistic equals edge_forward_spline_n, but PyKAN 0.2.8 stores it detached
# (acts_scale = (output_range / input_range).detach()). It therefore adds a regularization value with zero
# gradient (inconsistent objective/gradient for the line search); a differentiable version would be identical
# to 'edge_forward_spline_n'.
NO_REGULARIZATION = "none"
REGULARIZATION_PART = [NO_REGULARIZATION,
                       'edge_forward_spline_n',
                       'edge_forward_spline_u']
PARAM_COLUMNS = ["arch", "grid", "k", "lamb_entropy", "label_smoothing", "reg_metric"]


def regularization_settings():
    """
    Evaluated (reg_metric, lamb_entropy) pairs: every regularization metric with every entropy weight, and the
    unregularized KAN once (the entropy weight does not apply to it).
    """
    return [(reg_metric, None) if reg_metric == NO_REGULARIZATION else (reg_metric, entropy)
            for reg_metric in REGULARIZATION_PART
            for entropy in ([None] if reg_metric == NO_REGULARIZATION else EVALUATED_ENTROPY)]


def regularization_strength(reg_metric):
    """
    Overall regularization strength (PyKAN lamb): 0 for the unregularized KAN, LAMB otherwise.
    """
    return 0.0 if reg_metric == NO_REGULARIZATION else LAMB


def define_kan_archs(input_size):
    """
    Define the evaluated KAN architectures (including the 2 output nodes) for the given number of features.
    :param input_size: (int) number of input features
    :returns: (list of list of int) evaluated layer widths
    """
    steps = list(np.linspace(0, 2, 11))
    kan_archs = []
    for first in steps:
        first_layer = input_size * 2 - int(first * input_size)
        if first_layer > 0:
            kan_archs.append([input_size, first_layer, 2])
            for second in steps:
                second_layer = input_size * 2 - int(second * input_size)
                if first_layer >= second_layer > 0:
                    kan_archs.append([input_size, first_layer, second_layer, 2])
    return kan_archs


def count_parameters(arch, grid, k):
    """
    Number of trained parameters of the KAN: for every edge grid + k spline coefficients, scale_base and
    scale_sp (the symbolic branch is disabled during training, its parameters are not counted).
    """
    n_edges = sum(n_in * n_out for n_in, n_out in zip(arch[:-1], arch[1:]))
    return n_edges * (grid + k + 2)


def kan_objective(reg_metric, lamb_entropy, label_smoothing):
    """
    Training objective of KAN, the same as in PyKAN KAN.fit():
    cross-entropy + LAMB * regularization (the regularization uses the activations of the last forward pass),
    or the cross-entropy only for reg_metric NO_REGULARIZATION (KAN.fit() with lamb=0).
    """
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    if reg_metric == NO_REGULARIZATION:
        def objective(model, X, y):
            loss = criterion(model(X), y)
            return loss, loss
        return objective

    def objective(model, X, y):
        loss = criterion(model(X), y)
        regularization = model.get_reg(reg_metric, LAMB_L1, lamb_entropy, 0.0, 0.0)
        return loss + LAMB * regularization, loss
    return objective


def train_kan(fold, arch, grid, k, lamb_entropy, label_smoothing, reg_metric):
    """
    Create and train a KAN on one fold, evaluate it on the test part after every epoch.
    :returns: (dict) per-epoch results of cv.train_and_evaluate
    """
    # KAN modifies the width list in place, a copy is passed
    model = KAN(width=list(arch), grid=grid, k=k, seed=cv.RANDOM_SEED, auto_save=False, save_act=True,
                device=DEVICE)
    # as in KAN.fit(): the symbolic branch is not used (no symbolic functions), it is skipped in forward;
    # with lamb=0 (unregularized) the activation statistics needed only for the regularization are not
    # computed either (save_act=False)
    model.disable_symbolic_in_fit(regularization_strength(reg_metric))
    return cv.train_and_evaluate(model, fold, cv.N_EPOCHS, kan_objective(reg_metric, lamb_entropy, label_smoothing))


# pylint: disable=too-many-arguments
def evaluate_setting(results_path, folds, reg_metric, lamb_entropy, label_smoothing, k, grid, arch):
    """
    Evaluate one configuration on all CV folds (runs in a worker process).
    :returns: (pd.DataFrame) per-epoch summary of the configuration
    """
    torch.set_num_threads(1)
    torch.set_default_dtype(DTYPE)
    # folds are prepared on the CPU (the cache fingerprint does not depend on the device) and moved here
    folds = [{name: tensor.to(DEVICE) for name, tensor in fold.items()} for fold in folds]
    params = {"arch": [int(width) for width in arch], "grid": int(grid), "k": int(k),
              "lamb_entropy": None if lamb_entropy is None else float(lamb_entropy),
              "label_smoothing": float(label_smoothing), "reg_metric": reg_metric}
    result_dir = results_path.joinpath(
        f"g{grid}_k{k}_entropy{lamb_entropy}_smoothing{label_smoothing}_reg{reg_metric}", arch_to_str(arch))
    env = cv.environment(DEVICE, packages=("torch", "pykan"))
    fold_results = []
    for idx, fold in enumerate(folds):
        key = cv.cache_key(fold, CACHE_VERSION, env, lamb=regularization_strength(reg_metric), lamb_l1=LAMB_L1,
                           **params)
        fold_results.append(cv.load_or_train(
            result_dir.joinpath(f"kan_res_{idx + 1}.pickle"), key,
            lambda fold=fold: train_kan(fold, arch, grid, k, lamb_entropy, label_smoothing, reg_metric)))
    return cv.summarize_epochs(fold_results, {
        "arch": arch_to_str(arch),
        "n_hidden_layers": len(arch) - 2,
        "n_params": count_parameters(arch, grid, k),
        "grid": grid,
        "k": k,
        "lamb_entropy": lamb_entropy,
        "label_smoothing": label_smoothing,
        "reg_metric": reg_metric,
    })


MPS_ENV = ("CUDA_MPS_PIPE_DIRECTORY", "CUDA_MPS_LOG_DIRECTORY")
MPS_PROBE_TIMEOUT = 30  # seconds
MPS_QUIT_TIMEOUT = 120  # seconds


def mps_daemon_responds(control, pipe_directory):
    """
    True if an MPS control daemon answers on the given pipe directory (bounded by MPS_PROBE_TIMEOUT).
    An environment variable only names a location; this checks that a daemon actually listens there.
    """
    if not Path(pipe_directory).is_dir():
        return False
    try:
        reply = subprocess.run([control], input="get_server_list\n", text=True, capture_output=True, check=False,
                               env={**os.environ, "CUDA_MPS_PIPE_DIRECTORY": str(pipe_directory)},
                               timeout=MPS_PROBE_TIMEOUT)
    except (subprocess.TimeoutExpired, OSError):
        return False
    return reply.returncode == 0


def stop_mps_daemon(control, mps_env):
    """
    Ask the private MPS control daemon to quit. Returns None on success, otherwise a description of the problem
    (an exception or a nonzero return code of the quit command).
    """
    try:
        reply = subprocess.run([control], input="quit\n", text=True, capture_output=True, check=False,
                               env={**os.environ, **mps_env}, timeout=MPS_QUIT_TIMEOUT)
    except (subprocess.TimeoutExpired, OSError) as exc:
        return f"MPS quit command failed: {exc!r}"
    if reply.returncode != 0:
        return f"MPS quit command returned {reply.returncode}: {(reply.stderr or reply.stdout).strip()}"
    return None


def restore_environment(saved):
    """
    Restore environment variables saved as {name: value or None (unset)}.
    """
    for name, value in saved.items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value


@contextlib.contextmanager
def cuda_mps():
    """
    Run the enclosed code with CUDA MPS, so that the kernels of the parallel worker processes run concurrently
    on the GPU. Yields True only if a responding MPS control daemon was verified:

    - externally managed MPS (CUDA_MPS_PIPE_DIRECTORY already set): used only if its daemon responds, it is never
      stopped; if it does not respond, a warning is issued and False is yielded (environment left unchanged),
    - otherwise a private MPS control daemon is started (pipe and log directories in a new temporary directory,
      other CUDA programs are not affected), verified, and shut down at the end.

    On exit the worker processes (MPS clients) are stopped, then the daemon, and the caller's MPS environment
    variables are restored in any case. An exception of the enclosed code stays the raised exception (cleanup
    problems are then only warned about); after a successful body a cleanup problem raises RuntimeError. If the
    daemon could not be stopped, its pipe and log directories are kept and their location is reported.
    If the script is killed (SIGKILL) the daemon stays running; stop it with
    CUDA_MPS_PIPE_DIRECTORY=<tmp>/kan_mps_*/pipe nvidia-cuda-mps-control <<< quit
    :returns: (bool) True if MPS is active and verified
    """
    if DEVICE.type != "cuda" or not USE_MPS:
        yield False
        return
    control = shutil.which("nvidia-cuda-mps-control")
    if "CUDA_MPS_PIPE_DIRECTORY" in os.environ:
        pipe_directory = os.environ["CUDA_MPS_PIPE_DIRECTORY"]
        if control is not None and mps_daemon_responds(control, pipe_directory):
            yield True
        else:
            warnings.warn(f"CUDA_MPS_PIPE_DIRECTORY={pipe_directory} is set, but no MPS control daemon responds "
                          f"there; running without the MPS worker policy")
            yield False
        return
    if control is None:
        warnings.warn("nvidia-cuda-mps-control not found, running without CUDA MPS")
        yield False
        return

    mps_dir = Path(tempfile.mkdtemp(prefix="kan_mps_"))
    mps_env = {"CUDA_MPS_PIPE_DIRECTORY": str(mps_dir / "pipe"), "CUDA_MPS_LOG_DIRECTORY": str(mps_dir / "log")}
    for directory in mps_env.values():
        Path(directory).mkdir()
    try:
        started = subprocess.run([control, "-d"], env={**os.environ, **mps_env}, check=False,
                                 timeout=MPS_PROBE_TIMEOUT).returncode == 0
    except (subprocess.TimeoutExpired, OSError):
        started = False
    if not (started and mps_daemon_responds(control, mps_env["CUDA_MPS_PIPE_DIRECTORY"])):
        problem = stop_mps_daemon(control, mps_env) if started else None
        if problem is None:
            shutil.rmtree(mps_dir, ignore_errors=True)
            warnings.warn("CUDA MPS daemon could not be started, running without CUDA MPS")
        else:
            warnings.warn(f"CUDA MPS daemon did not respond and could not be stopped ({problem}); its directories "
                          f"were kept in {mps_dir}; running without CUDA MPS")
        yield False
        return

    saved_env = {name: os.environ.get(name) for name in MPS_ENV}
    body_failed = False
    try:
        # worker processes are started later and inherit the environment, i.e. they connect to the daemon
        os.environ.update(mps_env)
        yield True
    except BaseException:
        body_failed = True
        raise
    finally:
        problems = []
        try:
            # the joblib worker processes are MPS clients, they are stopped before the daemon
            get_reusable_executor().shutdown(wait=True)
        except Exception as exc:  # pylint: disable=broad-exception-caught
            problems.append(f"worker shutdown failed: {exc!r}")
        quit_problem = stop_mps_daemon(control, mps_env)
        restore_environment(saved_env)
        if quit_problem is None:
            shutil.rmtree(mps_dir, ignore_errors=True)
        else:
            problems.append(f"{quit_problem}; the MPS daemon may still be running, its pipe and log directories "
                            f"were kept in {mps_dir}, stop it with CUDA_MPS_PIPE_DIRECTORY={mps_env[MPS_ENV[0]]} "
                            f"nvidia-cuda-mps-control <<< quit")
        if problems:
            message = "CUDA MPS cleanup: " + "; ".join(problems)
            if body_failed:
                warnings.warn(message)  # the exception of the enclosed code stays the raised one
            else:
                raise RuntimeError(message)


def main(sex: str = "women", n_jobs: int = N_JOBS):
    """
    KAN grid search with stratified 10-fold CV for the given sex.
    :param sex: "women" or "men"
    :param n_jobs: number of parallel worker processes
    """
    X, y = cv.load_dataset(sex)
    folds = cv.prepare_folds(X, y, dtype=DTYPE, device="cpu")
    settings = [{"reg_metric": reg_metric, "lamb_entropy": entropy, "label_smoothing": smoothing,
                 "k": k, "grid": grid, "arch": arch}
                for (reg_metric, entropy), smoothing, k, grid, arch in product(
                    regularization_settings(), EVALUATED_SMOOTHING, EVALUATED_KS, EVALUATED_GRIDS,
                    define_kan_archs(X.shape[1]))]
    cv.run_grid(Path(".", "results_kan", sex), folds, settings, evaluate_setting, PARAM_COLUMNS,
                n_jobs=n_jobs, desc=f"kan {sex}")


if __name__ == "__main__":
    with cuda_mps() as mps_active:
        jobs = N_JOBS_MPS if mps_active else N_JOBS
        print(f"The {DEVICE} will be used for the computation, CUDA MPS: {mps_active}, {jobs} worker processes")
        for current_sex in ["women", "men"]:
            print(f"Computing kan for {current_sex}")
            main(current_sex, jobs)
