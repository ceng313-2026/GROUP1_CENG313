# Jane Street Real-Time Market Data Forecasting

CENG313 · Group 1 · Assignment 1

[Open the Assignment 1 notebook](assignment1_eda_baseline.ipynb)

Can we predict the next market response better than simply guessing zero? We tried a linear model on the first training partition and checked how it did on the last 34 dates. The notebook includes the four plots, our observations and the scores from that run.

## Team

| GitHub | Name | Student ID |
|---|---|---|
| karasungur | Mustafa Karasungur | 21118080038 |
| Ram00s | Ahmet Ali Çallar | 21118080033 |
| mertyuced11 | Mert Yüce Daşbacak | 22118080040 |

## Data and approach

Each row describes one symbol at one time step. We used the 79 anonymous features to predict `responder_6`. The first partition contains 1,944,210 rows. We took a reproducible 10% sample for the plots and the time-based test. It gave us 193,931 rows across 170 dates and 20 symbols. [Competition data](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/data)

We checked the feature names against `features.csv`. Its 17 tags run from `tag_0` to `tag_16`. Seventeen features have one tag, 24 have two, 30 have three and eight have four. Nine features were empty on every sampled training row. We filled partial gaps using training medians and kept fully missing columns constant.

We fitted Ridge on dates 0 to 135 and tested it on dates 136 to 169. The model used the observation weights during fitting. We compared its predictions with a constant zero on the same rows. Kaggle's weighted zero-mean R² gives the zero forecast a score of 0. [Evaluation metric](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/overview/evaluation)

## Results and submission history

| Evaluation | Rows scored | Zero forecast | Weighted Ridge |
|---|---:|---:|---:|
| Last 34 dates of the sample | 48,979 | 0.000000 | 0.015760 |
| Random 20% of the entire first partition | 388,842 | 0.000000 | 0.013943 |

On the later dates, Ridge cut weighted squared error by 1.58% compared with zero. The competition is closed, so we evaluated on a held-out split. For the random test we reserved 20% of the partition with `random_state=42`, trained a fresh model on 155,061 sampled rows from the remainder and scored every held-out row.

The first-place team scored 0.013890. Our random holdout was 0.000053 higher, but it shares dates with training and covers a different period from the Kaggle test. We can't infer a leaderboard rank from it. Section 6 of the notebook compares all three leading scores and the eighth-place team's published notebook. We have no official submission score. [Our held-out test screenshot](submissions/assignment1-heldout-score.jpg). [Final leaderboard](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/leaderboard?tab=public) · [Public notebook](https://www.kaggle.com/code/eivolkova/public-6th-place)

## Run the notebook

1. Clone the repository and open a terminal in its root folder. Run `python -m pip install -r requirements.txt notebook` in a Python 3 environment.
2. From the competition's Data tab, download `train.parquet/partition_id=0/part-0.parquet`. Put it at `data/train.parquet/partition_id=0/part-0.parquet` inside the repository. You can also set `CENG313_TRAIN_PATH` to the full path of that file. The raw data stays on your computer.
3. Run `python -m notebook assignment1_eda_baseline.ipynb`, then choose **Restart Kernel and Run All Cells**. In Colab, put the cloned repository and the partition in Drive, mount Drive and change to the repository folder before running the cells.
4. The notebook also saves the time-based model as `group1_ridge.npz`. Our entry script in `src/kaggle_entry.py` reads those parameters if the competition's inference gateway is used.

## Progress log

| Date | Work |
|---|---|
| 2026-11-13 | Set up the group repository, recorded the team details and checked all 79 predictors against the feature dictionary. |
| 2026-11-13 | Ran the first partition, saved four EDA plots and compared zero and Ridge on later dates and on a random holdout. |
| 2026-11-13 | Compared daily row and symbol coverage. The median day in the sample had 1,063 rows before the split and 1,456 after it. |
