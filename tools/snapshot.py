"""Chapter 11: freezes the training rows as known up to a date, so a run can be repeated on exactly the same data.

    python tools/snapshot.py --project pw-test [--until 2026-08-10]

Writes gs://<project>-gift-vertex/snapshots/lapse_until_<date>.parquet and prints its row count and a fingerprint
(SHA-256 of the file). Two runs on the same snapshot read the same bytes; the fingerprint proves it.
"""
import argparse
import hashlib
import io
import sys
from pathlib import Path

import pandas as pd
from google.cloud import bigquery, storage

sys.path.insert(0, str(Path(__file__).parents[1] / "pipelines"))
from lapse_pipeline import TRAINING_SQL  # noqa: E402


def main(a) -> int:
    bq = bigquery.Client(project=a.project, location=a.location)
    df = bq.query(TRAINING_SQL.replace("{project}", a.project), job_config=bigquery.QueryJobConfig(
        query_parameters=[bigquery.ScalarQueryParameter("until", "DATE", a.until)])).to_dataframe()
    df["snapshot_date"] = pd.to_datetime(df["snapshot_date"])
    df = df.sort_values(["snapshot_date", "customer_id"]).reset_index(drop=True)  # a fixed order: same bytes each time
    buf = io.BytesIO()
    df.to_parquet(buf, index=False)
    data = buf.getvalue()
    path = f"snapshots/lapse_until_{a.until}.parquet"
    storage.Client(project=a.project).bucket(f"{a.project}-gift-vertex").blob(path).upload_from_string(data)
    print(f"{len(df)} rows up to {a.until} -> gs://{a.project}-gift-vertex/{path}")
    print(f"fingerprint sha256 {hashlib.sha256(data).hexdigest()[:16]}, {len(data) / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True)
    ap.add_argument("--until", default="2026-08-10")
    ap.add_argument("--location", default="europe-west2")
    sys.exit(main(ap.parse_args()))
