# Jane Street Real-Time Market Data Forecasting

CENG313 · Group 1 · Assignment 1

[Open the Assignment 1 notebook](assignment1_eda_baseline.ipynb)

We asked whether we could predict the market response on later dates more accurately than by guessing zero. We tested a linear model on the first training partition, set aside the last 34 dates, and recorded our four plots and both model scores in the notebook.

## Team

| GitHub | Name | Student ID |
|---|---|---|
| karasungur | Mustafa Karasungur | 21118080038 |
| Ram00s | Ahmet Ali Çallar | 21118080033 |
| mertyuced11 | Mert Yüce Daşbacak | 22118080040 |

## Data and approach

We used the 79 anonymous features to predict `responder_6` for each symbol at each time step. We took a reproducible 10% sample of the 1,944,210 rows in the first partition for our plots and time-based test. We ended up with 193,931 rows across 170 dates and 20 symbols. [Competition data](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/data)

We checked the feature names against `features.csv` and counted the tags from `tag_0` to `tag_16`. We found 17 features with one tag, 24 with two, 30 with three and eight with four. On our sampled training dates, nine features were empty in every row. We kept those columns constant and used training medians to fill partial gaps.

We fitted Ridge on dates 0 to 135 using the observation weights. We tested it on dates 136 to 169 and compared its predictions with guessing zero on the same rows. We used Kaggle's weighted zero-mean R², which gives the zero forecast a score of 0. [Evaluation metric](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/overview/evaluation)

## Results and submission history

| Evaluation | Rows scored | Zero forecast | Weighted Ridge |
|---|---:|---:|---:|
| Last 34 dates of the sample | 48,979 | 0.000000 | 0.015760 |
| Random 20% of the entire first partition | 388,842 | 0.000000 | 0.013943 |

On the later dates, we reduced weighted squared error by 1.58% with Ridge compared with guessing zero. For this closed competition, we also evaluated our models on a random holdout. We set aside 20% of the partition with `random_state=42`, fitted a fresh model on 155,061 sampled rows from the remainder and scored every held-out row.

We scored 0.013943 on the random holdout, which was 0.000053 above the first-place team's published score of 0.013890. Our test shared dates with the training sample, while Kaggle used a separate period. In Section 6, we compared our result with the top three scores and the eighth-place team's public notebook. We have no official submission score or leaderboard rank. [Our held-out test screenshot](submissions/assignment1-heldout-score.jpg). [Final leaderboard](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/leaderboard?tab=public) · [Public notebook](https://www.kaggle.com/code/eivolkova/public-6th-place)

## Run the notebook

1. To run our notebook locally, clone this repository, open a terminal in its root folder and install the packages with `python -m pip install -r requirements.txt notebook` in a Python 3 environment.
2. We used `train.parquet/partition_id=0/part-0.parquet` from the competition's Data tab. Download that file and place it at `data/train.parquet/partition_id=0/part-0.parquet`, or set `CENG313_TRAIN_PATH` to its full path.
3. Start Jupyter with `python -m notebook assignment1_eda_baseline.ipynb` and choose **Restart Kernel and Run All Cells**. To run it in Colab, mount Drive and change to the repository folder containing the code and data.
4. We saved our time-based model as `group1_ridge.npz`. Our entry script in `src/kaggle_entry.py` reads those parameters when using the competition's inference gateway.

## Progress log

| Date | Work |
|---|---|
| 2026-11-12 | We set up the group repository, recorded our team details and checked all 79 predictors against the feature dictionary. |
| 2026-11-12 | We analyzed the first partition, saved four EDA plots and compared zero and Ridge on later dates and on a random holdout. |
| 2026-11-13 | We compared daily row and symbol counts. We found a median of 1,063 rows per training day and 1,456 per validation day. |
