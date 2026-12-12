# kaggledays-paris
Winning Solution to the Kaggle Days Paris offline competition

The competition can be seen here: https://www.kaggle.com/c/kaggledays-paris

## Solution

There are two notebooks, `nb1.ipynb` (raddar) and `nb2.ipynb` (anokas) - the first notebook generates a submission file as well as a dataframe of features. These features are then loaded into the second notebook, and they are used in addition to it's own feature engineering

The final solution is an ensemble of the submissions:

`submission = (nb1 * 0.25 + nb2 * 0.5 + nb2_without_nb1_features * 0.25) * 0.93`

The 0.93 constant is applied to the submission before uploading - this improves performance significantly as the test set tends to have fewer sales than the training set. This is an example of LB probing.

The code is somewhat messy due to the fast pace of the competition, which didn't allow time for any sort of code management or cleaning. I wouldn't hold my breath for the solution to be completely reproducible!

## Reproducing the blend

Use Python with NumPy, pandas, scikit-learn and XGBoost 2.1 or later.
Put the competition CSV files in `../input` relative to the notebook
directory. Start both notebooks from the directory containing `folds.py`
and `ensemble.py`. Keep the original IDs, including leading zeroes, in all
CSV files.

1. Run `nb1.ipynb` to create the first submission and the two feature tables.
2. Run `nb2.ipynb` with `USE_NB1 = True`, then with it set to `False`.
   Restart the kernel between runs. The two results have distinct filenames.
3. Run the command below to combine the three CSV files by ID. The script
   rejects missing or duplicate IDs and preserves the first file's order.

```sh
python ensemble.py silly-raddar-sub4.csv submission_xgb6_bag30.csv submission_standalone.csv
python -m unittest -v
```

The CLI publishes a new `ensemble.csv` after writing the complete blend. It
requires hard-link support in the output directory and refuses to replace
an existing file. Pass `-o another.csv` to choose another destination.

Both notebooks compute mean sales for similar products separately inside
each fold. Training rows exclude their own sale. Validation and test rows
use only that fold's training sales, with missing values for unseen products.
The feature exports omit `mean_target`. The second notebook also discards it
from older files before the shared transformations. Recreate both exports after changing
the competition inputs. Each product and month should have a single row.

The second notebook averages test forecasts as each fold finishes, releasing
models that are no longer needed. Its transformations still use shared
train/test descriptors, and validation folds guide early stopping. Treat
scores as exploratory. Reproducing the exact historical leaderboard score
depends on the original data and library versions.
