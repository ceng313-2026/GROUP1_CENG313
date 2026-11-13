# Jane Street Real-Time Market Data Forecasting

CENG313 · Group 1 · Assignment 1: exploratory data analysis and baselines.

## Team

| GitHub | Name | Student ID |
|---|---|---|
| karasungur | Mustafa Karasungur | 21118080038 |
| Ram00s | Ahmet Ali Çallar | 21118080033 |
| MertY0 | Mert Yüce Daşbacak | 22118080040 |

## Competition and data

Predict `responder_6` from anonymized market observations indexed by trading date, time step and symbol. Each observation has 79 anonymized predictors and an evaluation weight. The notebook reads official training files in batches and samples rows using a fixed seed. It reports the files and rows scanned to distinguish the supplied data from the resulting sample. If only one partition is supplied, conclusions apply to that partition.

The competition feature dictionary (`features.csv`) lists `feature_00` through `feature_78` exactly once. Its 17 Boolean columns (`tag_0` through `tag_16`) describe the predictors. Of the 79 predictors, 17 have one tag, 24 have two, 30 have three and 8 have four. The dictionary contains no dated observations, weights or target values. Those come from the training partitions.

[Competition, data and download](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/data) · [Evaluation](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/overview/evaluation)

## How to run

1. Each member signs in to Kaggle and accepts the competition rules. Download the training data from the Data tab and extract it under `data/train.parquet/`, preserving the partition folders. Alternatively set `CENG313_TRAIN_PATH` to a single official training Parquet file. Dataset files stay outside Git.
2. Clone this repository with your own authorized GitHub account. From the repository root run `python -m pip install -r requirements.txt`. Open `assignment1_eda_baseline.ipynb` with a Python 3 kernel. In Colab, put the repository folder and its data in Drive, mount Drive, and set the working directory to the repository root before running the analysis. A private repository requires authenticated access.
3. Restart the kernel and run all cells. The default sample fraction is 0.005 for the full data. For a small partition or an official CSV extract, set `CENG313_SAMPLE_FRACTION=1` if it fits in memory. The notebook prints the active scope. Save the executed notebook with its outputs.
4. To make a late submission, run the notebook to export `group1_ridge.npz`. Attach that file as a private input to a Kaggle code submission for the competition, along with the official competition input. Use the repository-authored `src/kaggle_entry.py` as its entry script, run the local gateway, save the successful version, and submit it. The server reads the fitted parameters and returns one prediction per incoming row. After Kaggle finishes, record the returned public/private scores here and add the actual result screenshot under `submissions/`.

## Method

The notebook explores the training period before inspecting validation scores. The later 20% of distinct dates form a chronological validation block. Exact duplicates and invalid keys, targets or weights are checked first. Median imputation and standardization are fitted on training dates. Only the 79 contemporaneous feature columns enter weighted Ridge regression. A constant zero forecast provides a reference under the competition's sample-weighted, zero-mean R². The local validation score and the Kaggle scores are separate measurements.

## Results and submission history

| Measurement | Status |
|---|---|
| Chronological validation, zero forecast and weighted Ridge | Awaiting a run on the official training data |
| Kaggle late submission, public and private scores | Pending submission and score evidence |

## Progress log

| Date | Work |
|---|---|
| 2026-11-13 | Created the organization repository and defined the Assignment 1 data, validation and submission workflow. |
| 2026-11-13 | Verified predictor coverage and tag counts against the official feature dictionary. |
