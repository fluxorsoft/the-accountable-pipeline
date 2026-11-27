"""Chapter 9: the lapse-risk training pipeline, in three steps: extract, train, evaluate.

    python pipelines/lapse_pipeline.py --project <project> [--run]

Compiles the pipeline to lapse_pipeline.json; with --run, submits it to Vertex AI Pipelines as gift-pipelines.
Each step is a small Python function that runs in its own container. The data, the split and the model are the same
as in Book 1 (Chapters 11 and 12), so the two books' results can be compared.
"""

import argparse
import sys
from pathlib import Path

from kfp import compiler, dsl
from kfp.dsl import Dataset, Input, Metrics, Model, Output

PACKAGES = ["pandas==2.2.3", "pyarrow==18.1.0", "xgboost==3.2.0", "scikit-learn==1.6.1",
            "google-cloud-bigquery==3.31.0", "db-dtypes==1.4.2"]
BASE = "python:3.11-slim"

TRAINING_SQL = """
SELECT e.customer_id, e.snapshot_date, e.lapsed,
  p.country, p.loyalty_tier, p.email_opt_in, p.tenure_days,
  o.orders_30d, o.orders_90d, o.orders_lifetime, o.spend_90d_gbp, o.avg_order_value_90d_gbp,
  o.days_since_last_order, o.return_rate_180d, o.distinct_categories_90d,
  g.sessions_7d, g.sessions_30d, g.active_days_30d, g.product_views_30d, g.add_to_cart_30d, g.searches_30d,
  g.days_since_last_visit,
  s.tickets_90d, s.complaints_90d, s.open_tickets, s.avg_resolution_hours_90d, s.days_since_last_ticket
FROM `{project}.gift_gold.lapse_entities` e
JOIN `{project}.gift_gold.customer_profile_features` p ON p.customer_id = e.customer_id AND p.feature_timestamp = TIMESTAMP(e.snapshot_date)
JOIN `{project}.gift_gold.order_features` o ON o.customer_id = e.customer_id AND o.feature_timestamp = TIMESTAMP(e.snapshot_date)
JOIN `{project}.gift_gold.engagement_features` g ON g.customer_id = e.customer_id AND g.feature_timestamp = TIMESTAMP(e.snapshot_date)
JOIN `{project}.gift_gold.support_features` s ON s.customer_id = e.customer_id AND s.feature_timestamp = TIMESTAMP(e.snapshot_date)
WHERE e.snapshot_date <= @until
"""


@dsl.component(base_image=BASE, packages_to_install=PACKAGES)
def extract(project: str, location: str, sql: str, until: str, data: Output[Dataset]) -> int:
    """Reads the training rows from BigQuery, as known on each snapshot date, up to `until`."""
    import pandas as pd
    from google.cloud import bigquery
    client = bigquery.Client(project=project, location=location)
    job = client.query(sql.replace("{project}", project), job_config=bigquery.QueryJobConfig(
        query_parameters=[bigquery.ScalarQueryParameter("until", "DATE", until)]))
    df = job.to_dataframe()
    df["snapshot_date"] = pd.to_datetime(df["snapshot_date"])  # a plain date, readable without BigQuery libraries
    df.to_parquet(data.path)
    data.metadata.update({"rows": len(df), "until": until, "bigquery_job": job.job_id})
    return len(df)


@dsl.component(base_image=BASE, packages_to_install=PACKAGES)
def train(data: Input[Dataset], train_until: str, evaluate_until: str, model: Output[Model], metrics: Output[Metrics]):
    """XGBoost on the training weeks, stopping early on the evaluation weeks (the split of Book 1, Chapter 12)."""
    import json

    import pandas as pd
    import xgboost as xgb
    from sklearn.metrics import roc_auc_score
    df = pd.read_parquet(data.path)
    df["snapshot_date"] = pd.to_datetime(df["snapshot_date"])
    x = pd.get_dummies(df.drop(columns=["customer_id", "snapshot_date", "lapsed"]), columns=["country", "loyalty_tier"],
                       dtype=float).astype(float)
    tr = df["snapshot_date"] < train_until
    ev = (df["snapshot_date"] >= train_until) & (df["snapshot_date"] < evaluate_until)
    clf = xgb.XGBClassifier(n_estimators=500, max_depth=6, learning_rate=0.1, subsample=0.8,
                            early_stopping_rounds=20, eval_metric="auc", n_jobs=4)
    clf.fit(x[tr], df.loc[tr, "lapsed"], eval_set=[(x[ev], df.loc[ev, "lapsed"])], verbose=False)
    auc = roc_auc_score(df.loc[ev, "lapsed"], clf.predict_proba(x[ev])[:, 1])
    metrics.log_metric("evaluation_roc_auc", round(float(auc), 4))
    metrics.log_metric("trees", int(clf.best_iteration) + 1)
    import os
    os.makedirs(model.path, exist_ok=True)
    clf.save_model(os.path.join(model.path, "model.bst"))
    with open(os.path.join(model.path, "columns.json"), "w") as f:
        json.dump(list(x.columns), f)
    model.metadata.update({"framework": "xgboost", "train_until": train_until, "evaluate_until": evaluate_until})


@dsl.component(base_image=BASE, packages_to_install=PACKAGES)
def evaluate(data: Input[Dataset], model: Input[Model], evaluate_until: str, metrics: Output[Metrics]) -> float:
    """The final exam: the test weeks, never seen in training."""
    import json
    import os

    import pandas as pd
    import xgboost as xgb
    from sklearn.metrics import confusion_matrix, precision_score, recall_score, roc_auc_score
    df = pd.read_parquet(data.path)
    df["snapshot_date"] = pd.to_datetime(df["snapshot_date"])
    test = df[df["snapshot_date"] >= evaluate_until]
    cols = json.load(open(os.path.join(model.path, "columns.json")))
    x = pd.get_dummies(test.drop(columns=["customer_id", "snapshot_date", "lapsed"]), columns=["country", "loyalty_tier"],
                       dtype=float).reindex(columns=cols, fill_value=0.0).astype(float)
    clf = xgb.XGBClassifier()
    clf.load_model(os.path.join(model.path, "model.bst"))
    p = clf.predict_proba(x)[:, 1]
    y = test["lapsed"]
    auc = float(roc_auc_score(y, p))
    tn, fp, fn, tp = confusion_matrix(y, p >= 0.5).ravel()
    for k, v in (("test_roc_auc", round(auc, 4)), ("precision", round(float(precision_score(y, p >= 0.5)), 4)),
                 ("recall", round(float(recall_score(y, p >= 0.5)), 4)), ("test_rows", len(test)),
                 ("true_positives", int(tp)), ("false_positives", int(fp)), ("false_negatives", int(fn)), ("true_negatives", int(tn))):
        metrics.log_metric(k, v)
    return auc


@dsl.pipeline(name="gift-lapse-risk-training", description="Extract, train and evaluate the lapse-risk model")
def lapse_pipeline(project: str, location: str = "europe-west2", until: str = "2026-08-10",
                   train_until: str = "2026-04-06", evaluate_until: str = "2026-06-01"):
    rows = extract(project=project, location=location, sql=TRAINING_SQL, until=until)
    rows.set_display_name("extract from BigQuery")
    t = train(data=rows.outputs["data"], train_until=train_until, evaluate_until=evaluate_until)
    t.set_display_name("train XGBoost").set_cpu_limit("4").set_memory_limit("16G")
    e = evaluate(data=rows.outputs["data"], model=t.outputs["model"], evaluate_until=evaluate_until)
    e.set_display_name("evaluate on the test weeks")


def main(a) -> int:
    out = Path(__file__).with_suffix(".json")
    compiler.Compiler().compile(lapse_pipeline, str(out))
    print("compiled", out.name)
    if not a.run:
        return 0
    from google.cloud import aiplatform
    aiplatform.init(project=a.project, location=a.location)
    job = aiplatform.PipelineJob(
        display_name="gift-lapse-risk-training", template_path=str(out),
        pipeline_root=f"gs://{a.project}-gift-vertex/pipelines",
        parameter_values={"project": a.project, "location": a.location}, enable_caching=a.cache)
    job.submit(service_account=f"gift-pipelines@{a.project}.iam.gserviceaccount.com")
    print("submitted:", job.resource_name)
    if a.wait:
        job.wait()
        print("state:", job.state.name)
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True)
    ap.add_argument("--location", default="europe-west2")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--wait", action="store_true")
    ap.add_argument("--cache", action="store_true", help="reuse unchanged steps from earlier runs")
    sys.exit(main(ap.parse_args()))
