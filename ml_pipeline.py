"""
Script that performs grid search for SVM across various datasets.
Datasets are balanced via KMeansSMOTE and SMV is 10 fold cross-validated.

Outputs in results/<sex>/<classifier>/ (rewritten as one generation by every run, see src/cv_common.py,
read them with cv_common.read_reports(path, files=("results.csv",))):
  results.csv            one row per hyperparameter combination: params, mean/std of the test metrics,
                         n_failed_folds (fits or scorings that failed, their scores are NaN) and
                         n_nonconverged_folds (SVC stopped by max_iter, fit_status_ != 0)
  fit_failures.txt       sklearn's fit/scoring failure warnings (with tracebacks), "none" if there were none
  reports_manifest.json  checksums of both files and the provenance of the run (dataset, CV, grid, estimator
                         settings, package versions); a run whose provenance and files are unchanged is skipped
"""
import datetime
import importlib.metadata
import json
import platform
from pathlib import Path
import tempfile
import uuid
import warnings
import os

import numpy as np
import pandas as pd
import sklearn
from joblib import Memory
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.metrics import accuracy_score, recall_score, matthews_corrcoef, balanced_accuracy_score
from sklearn.metrics import make_scorer
from imblearn.metrics import geometric_mean_score
from ml_classifier_configs import get_classifier
from src import cv_common as cv

# setup random seed to make code reproducible
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

# parallel GridSearchCV fits (all CPU threads); the results are identical to n_jobs=1
# (checked on 288 svm_poly combinations x 10 folds: 286 s with n_jobs=1, 23 s with n_jobs=-1 on 24 threads)
N_JOBS = -1

# speedup
sklearn.set_config(
    assume_finite=False,
    skip_parameter_validation=True,
)

# specification of evaluated metrics
scoring_dict = {"mcc": make_scorer(matthews_corrcoef),
                "accuracy": make_scorer(accuracy_score),
                "recall": make_scorer(recall_score),
                "specificity": make_scorer(recall_score, pos_label=0),
                "gm": make_scorer(geometric_mean_score),
                "uar": make_scorer(balanced_accuracy_score, adjusted=False),
                "bm": make_scorer(balanced_accuracy_score, adjusted=True)}
METRICS = list(scoring_dict)


def converged(estimator, X, y):  # pylint: disable=unused-argument
    """
    Pseudo-scorer: 1.0 if the classifier of the fitted pipeline converged, 0.0 if its solver was stopped by the
    iteration limit (SVC fit_status_ != 0; reaching max_iter raises only a ConvergenceWarning, which is not
    visible from the worker processes). Classifiers without an iteration limit count as converged.
    """
    return float(getattr(estimator[-1], "fit_status_", 0) == 0)


# reported via the scoring mechanism of GridSearchCV, so it is recorded for every fold of every combination
search_scoring = {**scoring_dict, "converged": converged}
# a failing fit or scoring sets the scores of that fold to NaN (sklearn default), the failure is counted in
# n_failed_folds and its traceback saved in fit_failures.txt; if every fit fails, GridSearchCV raises
ERROR_SCORE = np.nan
PACKAGES = ("numpy", "scipy", "scikit-learn", "imbalanced-learn", "joblib", "pandas")
REPORT_FILES = ("results.csv", "fit_failures.txt")

# ignore future warnings
warnings.simplefilter(action='ignore', category=FutureWarning, )
warnings.simplefilter(action="once", category=sklearn.exceptions.ConvergenceWarning)
os.environ["PYTHONWARNINGS"] = "ignore"



def provenance(dataset_file, pipeline, param_grid, cross_validation):
    """
    Everything that defines the results of one search (JSON-serializable): a rerun with the same provenance
    gives the same results.
    """
    estimator_params = {name: repr(value) for name, value in sorted(pipeline.get_params(deep=True).items())
                        if name != "memory"}
    return json.loads(json.dumps({
        "report_version": 1,
        "dataset_sha256": cv.file_sha256(dataset_file),
        "cross_validation": repr(cross_validation),
        "scoring": {name: repr(scorer) for name, scorer in search_scoring.items()},
        "error_score": repr(ERROR_SCORE),
        "param_grid": repr(param_grid),
        "estimator": estimator_params,
        "python": platform.python_version(),
        "packages": {name: importlib.metadata.version(name) for name in PACKAGES},
    }))


def up_to_date(results_data, run_provenance):
    """
    True if results_data holds a complete, consistent report with the same provenance.
    """
    try:
        *_, manifest = cv.read_reports(results_data, files=("results.csv",))
    except (RuntimeError, OSError, ValueError, KeyError):
        return False
    return set(manifest["files"]) == set(REPORT_FILES) and manifest.get("provenance") == run_provenance


# pylint: disable=too-many-locals
def main(sex: str = "women",
         classifier="svm_poly",
         cache_dir=None,
         skip_up_to_date=True):
    """
    Main function for the classifier pipeline.

    :param sex: The sex for which the classifier is trained. Default is "women".
    :param classifier: The type of classifier to use. Default is "svm_poly".
    :param cache_dir: Directory for caching the fitted preprocessing steps (MinMaxScaler, CustomSMOTE) of the
        pipeline. They are identical for all hyperparameter combinations (and all classifiers) of a CV fold, so
        with a cache they are computed once per fold instead of once per fit (the results are identical).
        None: no caching.
    :param skip_up_to_date: Do not rerun the search if results/<sex>/<classifier> already holds a complete
        report with the same provenance (dataset, CV, grid, estimator settings, package versions).
    """
    dataset_file = Path(".").joinpath("training_data", sex, "datasets.npz")
    results_data = Path(".").joinpath("results", sex, classifier)
    results_data.mkdir(exist_ok=True, parents=True)

    pipeline, param_grid = get_classifier(classifier, random_seed=RANDOM_SEED)
    cross_validation = StratifiedKFold(n_splits=10, shuffle=True, random_state=RANDOM_SEED)
    run_provenance = provenance(dataset_file, pipeline, param_grid, cross_validation)
    if skip_up_to_date and up_to_date(results_data, run_provenance):
        print(f"{results_data} is up to date, skipped")
        return
    if cache_dir is not None:
        pipeline.set_params(memory=Memory(cache_dir, verbose=0))

    data = np.load(dataset_file)
    X=data['X']
    y=data['y']

    # sklearn gridsearch with cross validation
    grid_search = GridSearchCV(pipeline, param_grid, cv=cross_validation, scoring=search_scoring,
                                n_jobs=N_JOBS, refit=False, verbose=1, error_score=ERROR_SCORE)
    # fit/scoring failures are reported by sklearn as warnings in this (parent) process
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", sklearn.exceptions.FitFailedWarning)
        warnings.simplefilter("always", UserWarning)
        grid_search.fit(X, y)
    failures = [f"{type(w.message).__name__}: {w.message}" for w in caught
                if isinstance(w.message, (sklearn.exceptions.FitFailedWarning, UserWarning))]
    for w in caught:  # show the other warnings as usual
        if not isinstance(w.message, (sklearn.exceptions.FitFailedWarning, UserWarning)):
            warnings.showwarning(w.message, w.category, w.filename, w.lineno)

    cv_results = pd.DataFrame(grid_search.cv_results_)
    n_splits = cross_validation.get_n_splits()
    split_scores = {name: cv_results[[f"split{i}_test_{name}" for i in range(n_splits)]].to_numpy()
                    for name in [*METRICS, "converged"]}
    failed = np.logical_or.reduce([np.isnan(scores) for scores in split_scores.values()])
    cv_results["n_failed_folds"] = failed.sum(axis=1)
    cv_results["n_nonconverged_folds"] = np.where(failed, 0, 1 - split_scores["converged"]).sum(axis=1).astype(int)
    columns = ["params"] + [f"{stat}_test_{name}" for name in METRICS for stat in ("mean", "std")] + \
        ["n_failed_folds", "n_nonconverged_folds"]
    report = cv_results[columns].round(6)
    n_failed = int((report.n_failed_folds > 0).sum())
    n_nonconverged = int((report.n_nonconverged_folds > 0).sum())
    if n_failed or n_nonconverged:
        print(f"{classifier} {sex}: {n_failed} of {len(report)} combinations with failed folds (see "
              f"fit_failures.txt), {n_nonconverged} with non-converged folds (see n_nonconverged_folds)")

    # the whole report is rewritten by every run and published atomically together with its manifest
    for name in REPORT_FILES + (cv.REPORT_MANIFEST,):
        for stale in results_data.glob(f".{name}.*.tmp"):  # temporary files left by a killed run
            stale.unlink(missing_ok=True)
    staged = {}
    try:
        staged["results.csv"] = cv.stage_file(
            results_data.joinpath("results.csv"),
            lambda file: report.to_csv(file, index=False, lineterminator="\n"),
            mode="w", encoding="utf8", newline="")
        staged["fit_failures.txt"] = cv.stage_file(
            results_data.joinpath("fit_failures.txt"),
            lambda file: file.write("\n\n".join(failures) + "\n" if failures else "none\n"),
            mode="w", encoding="utf8")
    except BaseException:
        for tmp_path in staged.values():
            tmp_path.unlink(missing_ok=True)
        raise
    cv.publish_reports(results_data, staged, {
        "generation": uuid.uuid4().hex,
        "created": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "n_combinations": len(report),
        "n_combinations_with_failed_folds": n_failed,
        "n_combinations_with_nonconverged_folds": n_nonconverged,
        "provenance": run_provenance,
    })


if __name__ == "__main__":
    # one preprocessing cache for the whole run (the preprocessing of a fold is shared by all classifiers),
    # removed at the end
    with tempfile.TemporaryDirectory(prefix="ml_pipeline_cache_") as preprocessing_cache:
        for current_classifier in ["knn", "svm_poly", "svm_rbf", "gauss_nb", "random_forest", "adaboost"]:
            for current_sex in ["women", "men"]:
                print(f"Computing {current_classifier} for {current_sex}")
                main(current_sex, current_classifier, cache_dir=preprocessing_cache)
