"""Chapter 12: one tuning trial. Vertex AI runs this many times, each with different settings, and keeps the best.

The settings arrive as command-line flags (--max_depth 4 --learning_rate 0.05 ...), chosen by the tuning service.
The score goes back to it through the hypertune library, under the name the tuning job asked for.
It trains on the training weeks and scores on the evaluation weeks only: the test weeks stay untouched for the gate.
"""
import argparse

import hypertune
import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True, help="the training snapshot, a parquet file (gs:// paths work)")
ap.add_argument("--train_until", default="2026-04-06")
ap.add_argument("--evaluate_until", default="2026-06-01")
ap.add_argument("--max_depth", type=int, default=6)
ap.add_argument("--learning_rate", type=float, default=0.1)
ap.add_argument("--min_child_weight", type=float, default=1.0)
ap.add_argument("--subsample", type=float, default=0.8)
a = ap.parse_args()

df = pd.read_parquet(a.data)
df["snapshot_date"] = pd.to_datetime(df["snapshot_date"])
x = pd.get_dummies(df.drop(columns=["customer_id", "snapshot_date", "lapsed"]), columns=["country", "loyalty_tier"],
                   dtype=float).astype(float)
tr = df["snapshot_date"] < a.train_until
ev = (df["snapshot_date"] >= a.train_until) & (df["snapshot_date"] < a.evaluate_until)
clf = xgb.XGBClassifier(n_estimators=500, max_depth=a.max_depth, learning_rate=a.learning_rate,
                        min_child_weight=a.min_child_weight, subsample=a.subsample, early_stopping_rounds=20,
                        eval_metric="auc", n_jobs=4, random_state=7)
clf.fit(x[tr], df.loc[tr, "lapsed"], eval_set=[(x[ev], df.loc[ev, "lapsed"])], verbose=False)
auc = roc_auc_score(df.loc[ev, "lapsed"], clf.predict_proba(x[ev])[:, 1])
print(f"max_depth {a.max_depth}, learning_rate {a.learning_rate}, min_child_weight {a.min_child_weight}, "
      f"subsample {a.subsample}: evaluation AUC {auc:.4f} with {clf.best_iteration + 1} trees")
hypertune.HyperTune().report_hyperparameter_tuning_metric(hyperparameter_metric_tag="evaluation_roc_auc",
                                                          metric_value=float(auc), global_step=1)
