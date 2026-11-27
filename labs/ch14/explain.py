"""Chapter 14: explaining the champion: what drives it overall, why one customer got their score, and who it serves
less well.

    python labs/ch14/explain.py --project pw-test

Loads the champion from the Agent Platform Model Registry (its model.bst and columns.json from the bucket) and the
frozen training rows (Chapter 11's snapshot), and scores the test weeks. Explanations are SHAP values, computed
exactly for trees by XGBoost itself (pred_contribs=True): for each customer, how much each input pushed the risk up
or down from the average, in log-odds. Nothing is sent anywhere; it runs on your machine.
"""
import argparse
import io
import json

import numpy as np
import pandas as pd
import xgboost as xgb
from google.cloud import aiplatform, storage
from sklearn.metrics import roc_auc_score

ap = argparse.ArgumentParser()
ap.add_argument("--project", required=True)
ap.add_argument("--location", default="europe-west2")
ap.add_argument("--until", default="2026-08-10")
a = ap.parse_args()

aiplatform.init(project=a.project, location=a.location)
parent = aiplatform.Model.list(filter='display_name="gift-lapse-risk"')[0]
champ = aiplatform.Model(f"{parent.resource_name}@champion")
gcs = storage.Client(project=a.project)
bucket, prefix = champ.uri.removeprefix("gs://").split("/", 1)
cols = json.loads(gcs.bucket(bucket).blob(prefix.rstrip("/") + "/columns.json").download_as_text())
booster = xgb.Booster()
booster.load_model(bytearray(gcs.bucket(bucket).blob(prefix.rstrip("/") + "/model.bst").download_as_bytes()))

snap = gcs.bucket(f"{a.project}-gift-vertex").blob(f"snapshots/lapse_until_{a.until}.parquet").download_as_bytes()
df = pd.read_parquet(io.BytesIO(snap))
test = df[df["snapshot_date"] >= "2026-06-01"].reset_index(drop=True)
x = pd.get_dummies(test.drop(columns=["customer_id", "snapshot_date", "lapsed"]), columns=["country", "loyalty_tier"],
                   dtype=float).reindex(columns=cols, fill_value=0.0).astype(float)
dm = xgb.DMatrix(x.values)
risk = booster.predict(dm)
shap = booster.predict(dm, pred_contribs=True)  # one column per input, plus the bias (the average) last
print(f"champion version {champ.version_id}: {len(test)} test rows, test AUC {roc_auc_score(test['lapsed'], risk):.4f}")

# 1. Global: which inputs matter most, on average, and in which direction
imp = pd.DataFrame({"input": cols, "mean_abs_shap": np.abs(shap[:, :-1]).mean(axis=0),
                    "corr_with_value": [np.corrcoef(x[c], shap[:, i])[0, 1] if x[c].std() > 0 else 0.0
                                        for i, c in enumerate(cols)]})
imp = imp.sort_values("mean_abs_shap", ascending=False).head(8)
print("\nwhat drives the model (average size of each input's push, test weeks):")
for r in imp.itertuples():
    way = "higher value, higher risk" if r.corr_with_value > 0.2 else (
        "higher value, lower risk" if r.corr_with_value < -0.2 else "mixed")
    print(f"  {r.input:<26} {r.mean_abs_shap:.3f}   {way}")

# 2. Local: one customer, the highest risk in the last test week
last = test["snapshot_date"].max()
i = int(np.argmax(np.where(test["snapshot_date"] == last, risk, -1)))
contrib = pd.Series(shap[i, :-1], index=cols).sort_values(key=np.abs, ascending=False).head(5)
print(f"\nwhy one customer scored {risk[i]:.2f} on {pd.Timestamp(last).date()} (average starting point "
      f"{1 / (1 + np.exp(-shap[i, -1])):.2f}):")
for name, v in contrib.items():
    print(f"  {name:<26} {'+' if v > 0 else '-'}{abs(v):.2f}   (value {x.loc[i, name]:g})")
print(f"  actually lapsed: {'yes' if test.loc[i, 'lapsed'] else 'no'}")

# 3. Fairness across slices: is anyone served badly?
print("\ntest AUC by country (slices with at least 500 rows):")
for country, part in test.groupby("country"):
    if len(part) >= 500 and part["lapsed"].nunique() == 2:
        print(f"  {country:<16} {roc_auc_score(part['lapsed'], risk[part.index]):.4f}   ({len(part)} rows, "
              f"lapse rate {part['lapsed'].mean():.1%})")
