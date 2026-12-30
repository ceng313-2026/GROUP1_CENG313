# Jane Street Real-Time Market Data Forecasting

CENG313 · Group 1

[Assignment 1 · EDA and baselines](assignment1_eda_baseline.ipynb) · [Assignment 2 · Model comparison](assignment2_solution.ipynb)

In Assignment 1, we tested whether a linear model could predict the market response on later dates more accurately than guessing zero. In Assignment 2, we ask whether small decision trees can improve on that linear model.

## Team

| GitHub | Name | Student ID |
|---|---|---|
| karasungur | Mustafa Karasungur | 21118080038 |
| Ram00s | Ahmet Ali Çallar | 21118080033 |
| mertyuced11 | Mert Yüce Daşbacak | 22118080040 |

## Assignment 2 model comparison

**Ridge had the lowest error on the test dates.** We selected Count/100 on validation. This model uses 100 boosted trees and adds the number of missing predictors in each row. On the 5,022,952 test rows, its weighted zero-mean R² was **0.009430**. Ridge scored **0.010431** on the same rows. The selected model's weighted squared error was 0.1011% higher.

We used all 14,880,856 rows across partitions 1–4 of the competition training set. We left partition 0 out because we had already studied it in Assignment 1.

| Purpose | Partition | Dates | Rows |
|---|---|---|---:|
| Fit both model families | 1 + 2 | 170–509 | 5,841,120 |
| Select inputs and tree count | 3 | 510–679 | 4,016,784 |
| Evaluate the fixed models | 4 | 680–849 | 5,022,952 |

### Did the selected model beat Ridge?

Higher scores mean lower error. Raw uses the original 79 inputs. Count adds `missing_count`, Magnitude adds `abs_feature_06` and Both adds the pair. The number after the slash is the tree count.

| Model | Train · 1 + 2 | Validation · 3 | Test · 4 |
|---|---:|---:|---:|
| Zero | 0.000000 | 0.000000 | 0.000000 |
| Ridge | 0.009297 | 0.003576 | **0.010431** |
| Raw/60 | 0.009859 | 0.004945 | 0.007594 |
| Raw/100 | 0.012592 | 0.005789 | 0.009486 |
| Count/100 | 0.012623 | **0.005803** | 0.009430 |
| Magnitude/100 | 0.012605 | 0.005610 | 0.009225 |
| Both/100 | 0.012592 | 0.005582 | 0.009276 |

![Weighted zero-mean R² for seven forecasts. Count/100 led on validation and Ridge led on test.](results/validation_test.png)

We trained four histogram gradient boosting models and checked each one after 20, 40, 60, 80 and 100 trees. We compared these 20 forecasts with zero and weighted Ridge on partition 3. We chose the highest validation score before evaluating partition 4 and kept the fits from partitions 1 and 2. We used a learning rate of 0.05, at most seven leaves, at least 100 rows per leaf, L2 of 1 and seed 42. Automatic early stopping was off.

### Which change helped on later dates?

We first changed the tree count with the original 79 inputs, then added the missing count at 100 trees. Positive differences favor the first model. Each win counts one test block, regardless of its size.

| Comparison | Validation R² change | Test R² change | Test blocks won |
|---|---:|---:|---:|
| Raw/100 − Raw/60 | +0.00084428 | **+0.00189167** | **4 of 4** |
| Count/100 − Raw/100 | +0.00001340 | −0.00005559 | 1 of 4 |
| Count/100 − Ridge | +0.00222617 | −0.00100083 | 3 of 4 |

![Raw validation R² rose with tree count. The gap between training and validation grew from 60 to 100 trees.](results/tree_diagnostics.png)

**The 40 extra trees helped in every test block.** The training score rose more than the validation score, widening the gap from 0.004914 to 0.006802. Adding the missing count helped only in the final test block. Together the two changes improved test R² by 0.00183608 over the original 60 trees.

### Why did Ridge win overall?

Count/100 beat Ridge on **96 of 170 test dates** and in **three of four blocks**. Dates 766–807 accounted for 24.82% of the rows and 42.70% of the metric denominator. That block alone cost Count/100 **0.0013934** points. The other three added just **0.0003926**. The notebook checks that weighting each block by its share of the sum of weighted squared targets recovers the pooled score for every model.

![Contributions to the test score difference. The loss on dates 766–807 outweighs the three gains.](results/test_periods.png)

As a sensitivity check we recalculated the gap four times, omitting a different block each time and rescaling the remaining weights. Only omitting dates 766–807 would put Count/100 ahead of Ridge, by 0.00068506. We kept all four blocks in the reported scores.

### How stable were the scores?

| Model | Lowest block R² | Highest block R² | Range | Weakest dates |
|---|---:|---:|---:|---|
| Ridge | 0.008587 | 0.012433 | 0.003846 | 808–849 |
| Raw/60 | 0.007007 | 0.008460 | 0.001454 | 766–807 |
| Raw/100 | 0.009260 | 0.010087 | 0.000827 | 766–807 |
| Count/100 | 0.009169 | 0.010001 | 0.000832 | 766–807 |

![All three additions lowered test R² relative to Raw/100. The two 100-tree models shown had narrower ranges than Ridge.](results/feature_stability.png)

Count/100 had a narrower range and a higher minimum than Ridge. Ridge still had the lowest pooled error. Four consecutive periods give limited evidence about future stability. We would test any new settings on fresh dates and keep the current validation choice fixed.

[Notebook, Sections 4–6](assignment2_solution.ipynb) · [Aggregate scores](results/assignment2_scores.json) · [Full experiment](src/run_experiment.py) · [Selection and stability](src/partition_study.py)

### Comparison with earlier evaluations

In [Assignment 1](assignment1_eda_baseline.ipynb), Ridge scored 0.015760 on 48,979 sampled rows from dates 136–169. [GROUP02](https://github.com/ceng313-2026/GROUP02_CENG313/blob/e0285a96d29b83f9128912a72f3a1d1af1918289/assignment2_solution.ipynb) used partitions 6–9 and reported 0.00231 for CatBoost on 5,609,560 rows from dates 1548–1698. Their ensemble scored 0.00458 on the rows used to choose its weights. Neither period overlaps our Assignment 2 test dates. Only forecasts evaluated on the same rows support a direct comparison.

These are local evaluations. We have no Kaggle score or rank for Assignment 2. The competition ended on [14 July 2025](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/overview/timeline). [Rule B.7](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/rules) restricts data use and requires deletion after the competition. We could not verify separate educational permission. This repository contains aggregate results and figures. The training files, individual predictions and fitted models remain outside Git.

### Separate check with expanding windows

The optional notebook appendix uses a sample to study five changes to the reference settings. Sections 4–6 use the four whole partitions described above.

1. Reserve the latest 20% of dates. In the earlier 80%, `src.models.tune_boosting` fits six candidates on three expanding training windows. Each validation window spans about 15% of the earlier dates.
2. Vary one parameter at a time. The alternatives use a learning rate of 0.025, 100 iterations, 15 leaves, 50 observations per leaf or an L2 penalty of 10. Rank the candidates by pooled weighted zero-mean R² across the validation windows. The reference wins exact ties.
3. Refit the selected configuration and Ridge on all earlier dates using the same 79 predictors. Evaluate both against zero on the same later rows. Inspect the training gap, weakest period, best-to-worst spread and number of blocks won.

The setup cell prints the package versions. Section 3 reports candidate scores and the training gap for a reproducible **synthetic check**. The artificial target has a V-shaped relationship with one predictor. The appendix selects settings independently when supplied with an authorized file.

### Feature engineering

In [Assignment 2, Section 5](assignment2_solution.ipynb), we keep all 79 predictors and build two more from the current row. On the Assignment 1 training dates, 35 columns had gaps in some rows and nine were always empty. We use `missing_count` to see whether the number of gaps matters. We also try `abs_feature_06` because `feature_06` had the strongest individual correlation in absolute terms. Keeping the signed value lets a tree use both direction and magnitude.

| Boosting run | Extra columns | Inputs |
|---|---|---:|
| Original | None | 79 |
| Missing count | `missing_count` | 80 |
| Magnitude | `abs_feature_06` | 80 |
| Both | `missing_count` and `abs_feature_06` | 81 |

We compared the four input sets at 100 trees, the best checkpoint for the original inputs on validation. All four runs used the same rows and weights. The notebook checks the new values and row alignment, including the change in row C when one missing value becomes −3.5.

**Change vs original** measures the difference in weighted zero-mean R² from the 79-input model. Count improved validation R² by **0.00001340** in the pooled comparison and won two of four validation blocks. Its test R² fell **0.00005559** below Raw/100. Adding magnitude to Count lowered R² by **0.00022065** on validation and **0.00015367** on test. The pair failed to improve on the better single feature.

### Contributions

| Member | Work in the repository |
|---|---|
| `Ram00s` | Weighted boosting, four-partition experiment, memory-efficient training and scoring, feature comparisons, block sensitivity analysis, figures and automated tests. |
| `mertyuced11` | Expanding-window selection, parameter search and temporal stability analysis. |
| `karasungur` | Daily coverage and date-block analysis for Assignment 1. Input checks, the row C example and the comparison of paired versus single features for Assignment 2. |

We used AI assistance to draft and test the Assignment 2 code and prepare the notebook and documentation.

## Assignment 1 data and approach

We used the 79 anonymous features to predict `responder_6` for each symbol at each time step. We took a reproducible 10% sample of the 1,944,210 rows in the first partition for our plots and time-based test. We ended up with 193,931 rows across 170 dates and 20 symbols. [Competition data](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/data)

We checked the feature names against `features.csv` and counted the tags from `tag_0` to `tag_16`. We found 17 features with one tag, 24 with two, 30 with three and eight with four. On our sampled training dates, nine features were empty in every row. We kept those columns constant and used training medians to fill partial gaps.

We fitted Ridge on dates 0 to 135 using the observation weights. We tested it on dates 136 to 169 and compared its predictions with guessing zero on the same rows. We used Kaggle's weighted zero-mean R², which gives the zero forecast a score of 0. [Evaluation metric](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/overview/evaluation)

## Assignment 1 results and submission history

Competition closed — evaluated on a held-out split.

| Evaluation | Rows scored | Zero forecast | Weighted Ridge |
|---|---:|---:|---:|
| Last 34 dates of the sample | 48,979 | 0.000000 | 0.015760 |
| Random 20% of the entire first partition | 388,842 | 0.000000 | 0.013943 |

On the later dates, we reduced weighted squared error by 1.58% with Ridge compared with guessing zero. For this closed competition, we also evaluated our models on a random holdout. We set aside 20% of the partition with `random_state=42`, fitted a fresh model on 155,061 sampled rows from the remainder and scored every held-out row.

We scored 0.013943 on the random holdout, which was 0.000053 above the first-place team's published score of 0.013890. Our test shared dates with the training sample, while Kaggle used a separate period. In Section 6, we compared our result with the top three scores and the eighth-place team's public notebook. We have no official submission score or leaderboard rank. [Our held-out test screenshot](submissions/assignment1-heldout-score.jpg). [Final leaderboard](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/leaderboard?tab=public) · [Public notebook](https://www.kaggle.com/code/eivolkova/public-6th-place)

## Run the notebooks

From the repository root, install the packages with `python -m pip install -r requirements.txt notebook`. Choose **Restart Kernel and Run All Cells** in the notebook you open. Keep data files outside Git.

### Assignment 2

**Reproduce the report offline.** With both `CENG313_A2_TRAIN_PATH` and `CENG313_A2_REPORT` unset, run `python -m notebook assignment2_solution.ipynb` and execute all cells. The notebook checks the code on artificial rows and uses [saved measurements](results/assignment2_scores.json) for the market analysis. It repeats validation selection, checks the seven pooled test scores and redraws the figures. It needs no Kaggle account. One local check took about 8 seconds with a peak kernel working set of about 231 MiB. These figures cover the offline run only.

**Run the automated tests.** From the repository root, with the packages in `requirements-experiment.txt` installed, run the following command. No notebook server, downloaded data or credentials are needed.

```bash
python -m unittest discover -s tests -v
```

- [Pipeline tests](tests/test_pipeline.py) check row cleaning, feature isolation, weight handling, chronological splits, prediction alignment and checkpoint scores against separate fits. Changing only the test targets must leave selection and validation results unchanged.
- [Result tests](tests/test_results.py) check the date and row totals, validation winner, score reconstruction from both RMSE and block weights, and the effects of changing tree count, features and test periods. We use aggregate scores for these checks. The daily win count comes from the original run.
- [End-to-end tests](tests/test_experiment.py) build four small Parquet partitions in a temporary directory, run the training command and compare scores with separate in-memory fits. The fit comparison requires scikit-learn 1.10.0. The tests also check file selection, duplicate keys across batches, dates, median imputation, daily errors and output protection.

#### Retrain from local Parquet files

Use only inputs authorized for this purpose. The [competition Data tab](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/data) lists a `train.parquet` directory. The runner works with local files and needs no Kaggle credentials. The default input layout is shown below.

| Path relative to `data/train.parquet/` | Role | Dates | Rows |
|---|---|---|---:|
| `partition_id=1/part-0.parquet` | Train | 170–339 | 2,804,247 |
| `partition_id=2/part-0.parquet` | Train | 340–509 | 3,036,873 |
| `partition_id=3/part-0.parquet` | Select model | 510–679 | 4,016,784 |
| `partition_id=4/part-0.parquet` | Test | 680–849 | 5,022,952 |

**Setup.** Use a fresh Python 3.12 environment. The [experiment dependencies](requirements-experiment.txt) match our Python 3.12.3 run. Scikit-learn 1.10.0 is required because the compact estimator uses its internal binning interface. Run from the repository root.

```bash
python -m pip install -r requirements-experiment.txt
python -m src.run_experiment --input data/train.parquet --verify
```

For individual downloads in one folder, replace `data/train.parquet` with the quoted path to that folder. [The reader](src/experiment_data.py) identifies each file by the dates stored inside it. Browser suffixes can differ from partition numbers. Leave one file per required partition in a flat folder, or use the directory layout above. Partition 0 is ignored. Each partition must cover its 170 dates with unique rows ordered by date, time and symbol. The run stops on missing dates, invalid targets, nonpositive or nonfinite weights, and conflicting keys.

**What the command does**

1. [Training](src/experiment_fit.py) computes exact medians on partitions 1 and 2 in groups of eight columns. It accumulates the Ridge equations in batches. The tree fits use 200,000 weighted draws to determine bin boundaries and all 5,841,120 rows for fitting. One byte per binned input limits memory use.
2. [Selection](src/partition_study.py) compares 20 boosting checkpoints and two baselines on partition 3. The runner writes `selection.json` before reading partition 4 outcomes. It keeps the original fits.
3. [Scoring](src/experiment_scores.py) accumulates weighted squared errors by date. It writes `assignment2_scores.json` with training, validation and test scores, block results, test denominator shares, daily wins and weighted RMSE. [Plotting](src/utils.py) generates the four Assignment 2 figures.
4. `--verify` checks the complete generated report against [the recorded measurements](results/assignment2_scores.json). It checks names, counts and dates exactly and allows absolute differences up to `1e-10` for floating-point values. A mismatch exits with a nonzero status and keeps the generated output for inspection. The saved scores are read only after the new scores have been calculated.

Each run writes two JSON files and four PNGs to a fresh folder under `runs/`. Use `--output "path/to/new-folder"` to specify a new or empty directory. Inputs, individual predictions and trained models stay out of the report. Git ignores `data/`, `runs/` and Parquet files. Keep other local output directories outside the repository.

**View a verified run in Jupyter.** Set `CENG313_A2_REPORT` to the generated `assignment2_scores.json` before launching the notebook. The notebook verifies that its interpretation still applies. Leave this variable unset to use the published aggregates. The separate [in-memory reference](src/partition_study.py) is intended for small comparisons.

#### Optional sampled experiment

`CENG313_A2_TRAIN_PATH` activates only the appendix. Set it before starting Jupyter for a separate experiment on an authorized Parquet file, CSV, partition directory or `train.parquet` directory. The notebook samples 10% with seed 42, lowering that probability for large Parquet inputs to target about 200,000 rows. It reserves the latest 20% of sampled dates, then tunes on three earlier windows. The sample needs at least five dates and positive weighted target energy in the pooled tuning windows and final validation period. The appendix leaves the four-partition results unchanged.

### Assignment 1

1. We used `train.parquet/partition_id=0/part-0.parquet` from the competition's Data tab. Only with permission for the intended use, place the file at `data/train.parquet/partition_id=0/part-0.parquet`, or set `CENG313_TRAIN_PATH` to its full path.
2. Start Jupyter with `python -m notebook assignment1_eda_baseline.ipynb`. To run it in Colab, mount Drive and change to the repository folder containing the code and data.
3. We saved our time-based model as `group1_ridge.npz`. Our entry script in `src/kaggle_entry.py` reads those parameters when using the competition's inference gateway.

## Progress log

| Date | Work |
|---|---|
| 2026-11-12 | We set up the group repository, recorded our team details and checked all 79 predictors against the feature dictionary. |
| 2026-11-12 | We analyzed the first partition, saved four EDA plots and compared zero and Ridge on later dates and on a random holdout. |
| 2026-11-13 | We compared daily row and symbol counts. We found a median of 1,063 rows per training day and 1,456 per validation day. |
| 2026-12-27 | We added weighted boosting and checked the chronological comparison on artificial rows. |
| 2026-12-27 | We reviewed the four saved Ridge scores, compared each model's weakest period with its overall score in the test pipeline and checked sampling across multiple Parquet files. |
| 2026-12-27 | Added training-only expanding-window tuning, candidate scores, block ranges and synthetic checks. |
| 2026-12-30 | We added two row-level features, held the selected tree settings fixed across four input sets, checked the saved outputs and compared the two groups’ evaluation periods. |
| 2026-12-30 | We checked the two 80-column inputs separately and added a comparison of both features against the better single addition. |
| 2026-12-30 | We reported the full comparison on partitions 1–4, checked the selection against saved validation scores and explained the test result by date block. |
| 2026-12-30 | We separated the effect of tree count from the effect of missing values, compared test ranges, checked the influence of each block and added offline tests. |
| 2026-12-30 | We added a single command to train from local partitions, reproduce all aggregate scores and figures, and check them against the original run. |
