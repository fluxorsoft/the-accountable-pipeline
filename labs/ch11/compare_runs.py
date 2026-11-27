"""Chapter 11: every training run of the experiment gift-lapse-risk, side by side.

    python labs/ch11/compare_runs.py --project pw-test

Each pipeline run submitted with experiment="gift-lapse-risk" is recorded with its parameters and metrics, so the
question "what made these two runs differ?" has an answer you can read, instead of one you have to remember.
"""
import argparse

import pandas as pd
from google.cloud import aiplatform

ap = argparse.ArgumentParser()
ap.add_argument("--project", required=True)
ap.add_argument("--location", default="europe-west2")
a = ap.parse_args()

aiplatform.init(project=a.project, location=a.location)
df = aiplatform.get_experiment_df("gift-lapse-risk")
keep = {"run_name": "run", "state": "state", "param.until": "until", "param.max_depth": "depth",
        "param.learning_rate": "rate", "param.margin": "margin", "metric.evaluation_roc_auc": "eval AUC",
        "metric.trees": "trees", "metric.test_roc_auc": "test AUC"}
cols = [c for c in keep if c in df.columns]
out = df[cols].rename(columns=keep)
out["run"] = out["run"].str.replace("gift-lapse-risk-full-", "", regex=False)
pd.set_option("display.width", 160)
print(out.sort_values("run").to_string(index=False))
