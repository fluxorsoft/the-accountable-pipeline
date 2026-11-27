"""Chapter 1: the lapse model the way most models start, as a notebook on a laptop.

    python labs/ch01/notebook.py --project pw-test

It reads the frozen training rows, trains XGBoost, and prints a good score. Then read what it did NOT do: the list at
the end is what the rest of the book adds.
"""
import argparse
import time

import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score

ap = argparse.ArgumentParser()
ap.add_argument("--project", required=True)
a = ap.parse_args()

t0 = time.time()
df = pd.read_parquet(f"gs://{a.project}-gift-vertex/snapshots/lapse_until_2026-08-10.parquet")
x = pd.get_dummies(df.drop(columns=["customer_id", "snapshot_date", "lapsed"]), columns=["country", "loyalty_tier"],
                   dtype=float).astype(float)
tr = df["snapshot_date"] < "2026-04-06"
ev = (df["snapshot_date"] >= "2026-04-06") & (df["snapshot_date"] < "2026-06-01")
te = df["snapshot_date"] >= "2026-06-01"
clf = xgb.XGBClassifier(n_estimators=500, max_depth=6, learning_rate=0.1, subsample=0.8, early_stopping_rounds=20,
                        eval_metric="auc", n_jobs=4, random_state=7)
clf.fit(x[tr], df.loc[tr, "lapsed"], eval_set=[(x[ev], df.loc[ev, "lapsed"])], verbose=False)
auc = roc_auc_score(df.loc[te, "lapsed"], clf.predict_proba(x[te])[:, 1])
print(f"{len(df)} rows, {x.shape[1]} inputs; trained {clf.best_iteration + 1} trees on this laptop")
print(f"test AUC {auc:.3f} in {time.time() - t0:.0f} seconds")
print("""
What this did not do:
  - check the data before training (a broken feed would train a broken model)
  - record which data, code, packages and settings made this score
  - compare with the model already in use, or stop a worse one
  - keep the model anywhere but this laptop, with a version and an owner
  - get a person's approval before it reaches customers
  - score customers every week without someone pressing run
  - notice when this week's customers stop looking like the training weeks
""")
