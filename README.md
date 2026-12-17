# Study on Effectiveness of Kolmogorov-Arnold Networks: Voice Pathology Detection



[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.14967743.svg)](https://doi.org/10.5281/zenodo.14967743)



This repository contains the code for the paper "Study on Effectiveness of Kolmogorov-Arnold Networks: Voice Pathology Detection"
by Tomáš Jirsa, Jakub Steinbach, Jakub Seiner, Yuwen Zeng, Kei Ichiji, Noriyasu Homma, and Jan Vrba.


## Requirements
For running experiments
- prepared dataset (see below)

Used libraries and software
- Python 3.12
- see requirements.txt for all dependencies


## Dataset preparation
The dataset is not included in this repository due to the license reason, but it can be downloaded from publicly available website. Firstly download the Saarbruecken Voice Database (SVD) [available here](https://stimmdb.coli.uni-saarland.de/help_en.php4). You need to download all recordings of /a/ vowel produced at normal pitch that are encoded as wav files. Then create the `svd_db` folder in the root of this project and put all recordings there.

At this step we assume following folder structure:
```
kan_voice_pathology_detection
└───article_standalone_scripts
└───misc
└───src
└───svd_db
    │   1-a_n.wav
    │   2-a_n.wav
    │   ...
    │   2610-a_n.wav
```

We provide the `svd_information.csv` file that contains the information about the SVD database (age, sex, pathologies, etc.). The file is stored in the `misc` folder and contains data scraped from the SVD website.

## Bootstrap confidence intervals

After running `kan_adam_training.py`, `mlp_adam_training.py`, and `ml_pipeline.py`, evaluate
the selected models with:

```bash
python bootstrap_ci.py
```

The default evaluates women, using 10,000 bootstrap replicates, 95% percentile intervals,
and seed 42. It reads all five `outer_<fold>/best.pickle` files from
`results_kan_adam_nested/women` and `results_mlp_adam_nested/women`, plus all classical
classifiers' `outer_<fold>.pickle` files under `results_nested/women`. Configurations and
training lengths are those already selected by inner CV; outer-test scores are never
used to select a configuration or epoch. No models are retrained. Every requested model
must have all outer folds completed.

Results are saved as `results_bootstrap/bootstrap_ci.csv`, with estimates and CI limits
for accuracy, recall (label 1), specificity (label 0), MCC, geometric mean, UAR, and
Bookmaker Informedness (BM). `bootstrap_ci_metadata.json` records the settings, source
files, and per-fold confusion counts. For example:

```bash
# Both sexes, classical models only (neural results for men may be unfinished).
python bootstrap_ci.py --sexes women men --models ml

# Only the Adam models, with more replicates and a different confidence level.
python bootstrap_ci.py --models kan_adam mlp_adam --n-bootstrap 50000 --confidence 0.99

# A selected classical classifier, evaluating pooled out-of-fold predictions.
python bootstrap_ci.py --models ml --classifiers svm_rbf --aggregation pooled
```

By default, the statistic is the unweighted mean of the outer-fold metrics, matching the
training scripts. Each bootstrap replicate resamples observations within each true-class
stratum of each outer fold. For these binary metrics, sampling correct and incorrect
counts is mathematically equivalent to resampling the individual label/prediction pairs.
`--aggregation pooled` instead sums the fold confusion matrices before computing metrics.

The neural results provide confusion counts at the final selected step/epoch. Existing
classical results store six-decimal metrics; counts are recovered from recall, specificity,
and the original fold class sizes, then checked against every saved metric. Recovery must
be unique and consistent, otherwise evaluation fails. Keep the original
`training_data/<sex>/datasets.npz`, row order, outer split count, and split seed unchanged.
Use `--root`, `--split-seed`, `--n-folds`, and `--output-dir` to specify other locations or
the original split settings. The training scripts currently use five folds and split seed 42.

These are conditional test-sample intervals with fixed fitted models, splits, and class
proportions. They assume independent dataset rows and do not account for training or
selection variability, dependence from overlapping CV training sets, or repeated recordings
of one subject. They are not intervals for the uncertainty of the entire nested-CV training
procedure. Saved counts cannot support AUC intervals, subject-cluster resampling, or paired
significance tests between models. Only load trusted result pickle files.

Run the bootstrap checks with `python -m unittest discover -s tests -v`.

