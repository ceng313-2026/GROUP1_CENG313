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

**Our measured result.** Ridge reduced weighted squared error by 1.58% against the zero forecast on the 48,979 later rows in [Assignment 1](assignment1_eda_baseline.ipynb). Its weighted zero-mean R² was 0.015760 overall. Across the four date ranges it varied from 0.013201 on dates 154–161 to 0.021938 on dates 162–169.

**What we could test.** Our [solution notebook](assignment2_solution.ipynb) checks a nonlinear model, its parameter selection and two additional features on artificial inputs. We have no new Jane Street score for boosting. The competition ended on [14 July 2025](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/overview/timeline). [Rule B.7](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/rules) limits data use and requires deletion after the competition. We could not verify a separate educational license.

### A second evaluation on the same competition

[GROUP02's reported results](https://github.com/ceng313-2026/GROUP02_CENG313/blob/e0285a96d29b83f9128912a72f3a1d1af1918289/assignment2_solution.ipynb) cover 5,609,560 rows on dates 1548–1698 in a study using partitions 6–9. CatBoost scored 0.00231. Their ensemble scored 0.00458 on the same rows they used to choose its weights. Our holdout used dates 136–169 in partition 0. Section 1 explains why the different dates and samples prevent a direct model ranking.

### Hyperparameter selection and temporal stability

1. Reserve the latest 20% of dates. In the earlier 80%, `src.models.tune_boosting` fits six candidates on three expanding training windows. Each validation window spans about 15% of the earlier dates.
2. Vary one parameter at a time. The alternatives use a learning rate of 0.025, 100 iterations, 15 leaves, 50 observations per leaf or an L2 penalty of 10. Rank the candidates by pooled weighted zero-mean R² across the validation windows. The reference wins exact ties.
3. Refit the selected configuration and Ridge on all earlier dates using the same 79 predictors. Evaluate both against zero on the same later rows. Inspect the training gap, weakest period, best-to-worst spread and number of blocks won.

Section 3 prints the package versions, candidate scores and training gap for a reproducible **synthetic check**. The artificial target has a V-shaped relationship with one predictor. Section 4 selects settings independently whenever an authorized file is supplied.

### Feature engineering

In [Assignment 2, Section 5](assignment2_solution.ipynb), we keep all 79 predictors and build two more from the current row. On the Assignment 1 training dates, 35 columns had gaps in some rows and nine were always empty. We use `missing_count` to see whether the number of gaps matters. We also try `abs_feature_06` because `feature_06` had the strongest individual correlation in absolute terms. Keeping the signed value lets a tree use both direction and magnitude.

| Boosting run | Extra columns | Inputs |
|---|---|---:|
| Original | None | 79 |
| Missing count | `missing_count` | 80 |
| Magnitude | `abs_feature_06` | 80 |
| Both | `missing_count` and `abs_feature_06` | 81 |

All four runs share the same dates, rows, weights and the setting selected on the original 79 inputs. The notebook checks feature values and row alignment, then reports overall and period-by-period changes when an authorized file is supplied.

**Change vs original** measures the difference in weighted zero-mean R² from the 79-input boosting run. We look first at the change across all validation rows, then at consistency across date blocks and the gap between training and validation. We keep the original predictors if none of the additions improves the overall score. Otherwise, we prefer a single addition if the second one brings no further gain.

### Contributions

| Member | Work in the repository |
|---|---|
| `Ram00s` | Weighted boosting, chronological comparison, feature experiments, integration and reproducibility checks. |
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

Run `python -m notebook assignment2_solution.ipynb` with `CENG313_A2_TRAIN_PATH` unset to reproduce the saved run. It reads no market data. The setup cell records the tested Python and package versions. Exact synthetic scores can vary across library versions.

In Section 5, filling one gap in row C with −3.5 reduces the missing count from 2 to 1 and gives a magnitude of 3.5. The last cell leaves the market comparison pending.

If you have permission to use the data for this purpose, set `CENG313_A2_TRAIN_PATH` before starting Jupyter. It accepts a training Parquet file, a CSV file, a `partition_id=...` directory or a `train.parquet` directory. With the original first partition in the same row order, seed 42 and a 10% sampling probability reproduce the Assignment 1 split. For large Parquet inputs the notebook lowers the probability to target about 200,000 sampled rows. CSV input keeps the 10% rate. Use at least five distinct dates after sampling. Both the pooled inner windows and the final validation period need a positive weighted sum of squared targets. Compare the models refitted together on the selected rows.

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
| 2026-12-27 | We added weighted boosting and checked the chronological comparison on artificial rows. Market evaluation is pending. |
| 2026-12-27 | We reviewed the four saved Ridge scores, compared each model's weakest period with its overall score in the test pipeline and checked sampling across multiple Parquet files. |
| 2026-12-27 | Added training-only expanding-window tuning, candidate scores, block ranges and synthetic checks. Market results remain pending. |
| 2026-12-30 | We added two row-level features, held the selected tree settings fixed across four input sets, checked the saved outputs and compared the two groups’ evaluation periods. |
| 2026-12-30 | We checked the two 80-column inputs separately and added a comparison of both features against the better single addition. |
