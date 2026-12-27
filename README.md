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

We compare a zero forecast, weighted Ridge and weighted histogram gradient boosting on identical rows. Both fitted models use the same 79 predictors. We report training and validation scores separately to check for overfitting. We also score the same predictions in four consecutive blocks of validation dates to see where each model struggles.

The saved run examines our [Assignment 1 results](assignment1_eda_baseline.ipynb) and tests the comparison code on artificial inputs. Ridge scored 0.013201 on dates 154–161 and 0.021938 on dates 162–169. Its score over all 48,979 validation rows was 0.015760. We calculate this score across rows because each block contributes a different share of the weighted sum of squared targets.

**We have no Assignment 2 market score yet.** The [competition rules, section B.7](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/rules) restrict data use after the competition. We could not verify a separate license for course use.

### Assignment 2 · Hyperparameter selection and temporal stability (Mert)

Run the notebook from top to bottom. Section 3 checks the implementation on artificial data. Section 4 repeats selection independently when an authorized input is supplied. Use at least five distinct dates after sampling, with nonzero weighted target energy in the pooled validation windows and outer validation set.

1. Reserve the latest 20% of dates. Within the earlier dates, `src.models.tune_boosting` fits six candidates across three expanding training windows. Each validation window spans approximately 15% of the earlier dates.
2. Starting from the reference, change one parameter at a time. The alternatives are learning rate 0.025, 100 iterations, 15 leaves, 50 observations per leaf or L2 penalty 10. Rank all six by pooled weighted zero-mean R² on out-of-fold predictions. The reference wins exact ties for first place.
3. Refit the selected configuration on all earlier dates. Compare it with Ridge and zero on identical later rows. Report the training gap, weakest period, best-to-worst spread and number of blocks won. An overall gain concentrated in one block warrants caution.

In the saved synthetic check, reducing the minimum leaf size from 100 to 50 raised the pooled inner score from 0.729659 to 0.886585. The selected model scored 0.946958 on training rows and 0.970462 on later artificial rows. The negative gap gives no indication of a training advantage in this example. The artificial V-shaped signal favors trees. These results say nothing about market performance, and the notebook discards the synthetic selection before the market comparison.

### Proposed division of work

| Member | Assignment 2 task |
|---|---|
| `Ram00s` | Implement weighted boosting and compare it with the Assignment 1 baselines on identical rows. |
| `karasungur` | Develop features available at prediction time and measure their effect with the model settings held fixed. |
| `mertyuced11` | Select settings on earlier training dates and assess how performance varies over time. |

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

Run `python -m notebook assignment2_solution.ipynb`. With no data file, the notebook shows our recorded Assignment 1 results and runs the software checks. It skips the market evaluation.

If you have permission to use the data for this purpose, set `CENG313_A2_TRAIN_PATH` before starting Jupyter. It accepts a training Parquet file, a CSV file, a `partition_id=...` directory or a `train.parquet` directory. With the original first partition in the same row order, seed 42 and a 10% sampling probability reproduce the Assignment 1 split. For large Parquet inputs the notebook lowers the probability to target about 200,000 sampled rows. CSV input keeps the 10% rate. Always compare the models refitted together on the selected data.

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
