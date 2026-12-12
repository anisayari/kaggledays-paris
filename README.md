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

Use Python 3.10 or later with NumPy, pandas, scikit-learn and XGBoost 2.1 or later.
Put the competition CSV files in `../input` relative to the notebook
directory. Start both notebooks from the directory containing `folds.py`,
`features.py`, `stacking.py` and `ensemble.py`. Keep the original IDs, including leading zeroes, in all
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

### How the evaluation works

Use one row per product and month. The first notebook assigns products to
five groups and requires all five groups in each training month. To predict
group A in month 2, the training examples from group B need month 1 estimates
that were trained without A or B. The same rule applies recursively in month 3.
Caching the predictions by month and excluded groups limits this to 45
distinct fits before accounting for early stopping.

The second notebook learns its vocabulary, topics, image projections,
numeric imputation and category codes anew within each training partition.
It averages forecasts as each fold finishes and releases the models.
Each month uses three folds and ten repeats. For a quick check, pass
`repeats=1` to `train_kfold` and reduce `nrounds` in both notebooks.

The first notebook and the second notebook's combined model count products
and compute sales means using each training partition alone. A training
row excludes its own sale from the mean. Unknown groups have zero products
and a missing mean. Exports omit these split-dependent columns. The second
notebook ignores precomputed means and counts in older exports. Recreate
both exports after changing the competition inputs.

Both notebooks reserve 20% of each training partition for early stopping,
then refit on the full partition for the selected number of rounds. Reported
validation scores use the outer rows only. These extra fits cost more than
the original approach. They evaluate generalization to held-out products
within a month. They do not measure prediction for an unseen future month.
The historical leaderboard score and the 0.93 scaling factor have not been
revalidated on the original data.
