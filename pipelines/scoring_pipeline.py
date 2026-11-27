"""Chapter 17: the weekly at-risk list, scored by Vertex AI batch prediction. Runs in the PROD project.

    python pipelines/scoring_pipeline.py --project pw-prod --features-project pw-test [--run] [--wait]
    python pipelines/scoring_pipeline.py --project pw-prod --features-project pw-test --schedule "0 6 * * 1"

Three steps:
  1. prepare: this week's customers (the newest feature snapshot, ordered in the last year), turned into exactly the
     columns the champion was trained on (its columns.json), written to gift_ml.vertex_scoring_input;
  2. batch predict: the champion (the alias in prod's Model Registry) scores the table on a small machine that exists
     only for the job, and writes the answers to a new table in gift_ml;
  3. the list: two bands, a call (risk 0.7 and over) and an email (0.4 to 0.7), added to gift_ml.weekly_at_risk_vertex.
--schedule adds a Vertex AI schedule (cron, UTC) that runs it every week instead of once.
"""

import argparse
import sys
from pathlib import Path

from kfp import compiler, dsl

PACKAGES = ["pandas==2.2.3", "pyarrow==18.1.0", "google-cloud-bigquery==3.31.0", "db-dtypes==1.4.2",
            "google-cloud-aiplatform==1.165.1", "google-cloud-storage==2.19.0"]
BASE = "python:3.11-slim"
MODEL = "gift-lapse-risk"

THIS_WEEK_SQL = """
SELECT o.customer_id, DATE(o.feature_timestamp) AS snapshot_date,
  p.country, p.loyalty_tier, p.email_opt_in, p.tenure_days,
  o.orders_30d, o.orders_90d, o.orders_lifetime, o.spend_90d_gbp, o.avg_order_value_90d_gbp,
  o.days_since_last_order, o.return_rate_180d, o.distinct_categories_90d,
  g.sessions_7d, g.sessions_30d, g.active_days_30d, g.product_views_30d, g.add_to_cart_30d, g.searches_30d,
  g.days_since_last_visit,
  s.tickets_90d, s.complaints_90d, s.open_tickets, s.avg_resolution_hours_90d, s.days_since_last_ticket
FROM `{fp}.gift_gold.order_features` o
JOIN `{fp}.gift_gold.customer_profile_features` p USING (customer_id, feature_timestamp)
JOIN `{fp}.gift_gold.engagement_features` g USING (customer_id, feature_timestamp)
JOIN `{fp}.gift_gold.support_features` s USING (customer_id, feature_timestamp)
WHERE o.feature_timestamp = (SELECT MAX(feature_timestamp) FROM `{fp}.gift_gold.order_features`)
  AND o.days_since_last_order <= 365
"""


@dsl.component(base_image=BASE, packages_to_install=PACKAGES)
def prepare(project: str, features_project: str, location: str, sql: str, model_name: str) -> str:
    """Builds the scoring table in the champion's own column order. Returns the champion's version number."""
    import json

    import pandas as pd
    from google.cloud import aiplatform, bigquery, storage
    aiplatform.init(project=project, location=location)
    parent = aiplatform.Model.list(filter=f'display_name="{model_name}"')[0]
    champion = aiplatform.Model(f"{parent.resource_name}@champion")
    bucket, prefix = champion.uri.removeprefix("gs://").split("/", 1)
    cols = json.loads(storage.Client(project=project).bucket(bucket).blob(prefix.rstrip("/") + "/columns.json")
                      .download_as_text())
    bq = bigquery.Client(project=project, location=location)
    df = bq.query(sql.replace("{fp}", features_project)).to_dataframe()
    x = pd.get_dummies(df.drop(columns=["customer_id", "snapshot_date"]), columns=["country", "loyalty_tier"],
                       dtype=float).reindex(columns=cols, fill_value=0.0).astype(float)
    # BigQuery column names cannot hold spaces ("country_United Kingdom"), so the inputs are f_000, f_001, ... in the
    # model's order; the batch job sends them as one list per customer, in that order.
    x.columns = [f"f_{i:03d}" for i in range(len(cols))]
    x.insert(0, "customer_id", df["customer_id"].values)
    x.insert(1, "snapshot_date", pd.to_datetime(df["snapshot_date"]).dt.date.values)
    table = f"{project}.gift_ml.vertex_scoring_input"
    bq.load_table_from_dataframe(x, table, job_config=bigquery.LoadJobConfig(write_disposition="WRITE_TRUNCATE")).result()
    print(f"{len(x)} customers for {df['snapshot_date'].max()} written to {table}, {len(cols)} inputs each")
    return champion.version_id


@dsl.component(base_image=BASE, packages_to_install=PACKAGES)
def batch_predict(project: str, location: str, model_name: str, version: str, inputs: int) -> str:
    """Runs a Vertex AI batch prediction job with the champion. Returns the table that holds the answers.

    The job is created with the lower-level JobServiceClient, because the inputs need an instance config (send the
    f_ columns as one list per customer) that Model.batch_predict() does not offer.
    """
    import time

    from google.cloud import aiplatform
    from google.cloud.aiplatform_v1 import JobServiceClient
    from google.cloud.aiplatform_v1.types import JobState
    aiplatform.init(project=project, location=location)
    parent = aiplatform.Model.list(filter=f'display_name="{model_name}"')[0]
    client = JobServiceClient(client_options={"api_endpoint": f"{location}-aiplatform.googleapis.com"})
    job = client.create_batch_prediction_job(parent=f"projects/{project}/locations/{location}", batch_prediction_job={
        "display_name": "gift-weekly-at-risk",
        "model": f"{parent.resource_name}@{version}",
        "input_config": {"instances_format": "bigquery",
                         "bigquery_source": {"input_uri": f"bq://{project}.gift_ml.vertex_scoring_input"}},
        # send the f_ columns, in this order, as one list per customer (the model knows nothing about names)
        "instance_config": {"instance_type": "array", "included_fields": [f"f_{i:03d}" for i in range(inputs)]},
        "output_config": {"predictions_format": "bigquery",
                          "bigquery_destination": {"output_uri": f"bq://{project}.gift_ml"}},
        "dedicated_resources": {"machine_spec": {"machine_type": "n1-standard-2"},
                                "starting_replica_count": 1, "max_replica_count": 1},
        "service_account": f"gift-pipelines@{project}.iam.gserviceaccount.com",
    })
    print("batch job", job.name)
    done = {JobState.JOB_STATE_SUCCEEDED, JobState.JOB_STATE_FAILED, JobState.JOB_STATE_CANCELLED}
    while job.state not in done:
        time.sleep(30)
        job = client.get_batch_prediction_job(name=job.name)
    if job.state != JobState.JOB_STATE_SUCCEEDED:
        raise RuntimeError(f"batch prediction {job.state.name}: {job.error.message}")
    out = job.output_info.bigquery_output_dataset.removeprefix("bq://") + "." + job.output_info.bigquery_output_table
    took = (job.end_time - job.start_time).total_seconds() / 60 if job.start_time else 0
    # A batch job can "succeed" while every row failed: failed rows go to an errors_ table beside the predictions.
    # So count both, and stop the pipeline if more than a handful failed.
    from google.cloud import bigquery
    from google.api_core.exceptions import NotFound
    bq = bigquery.Client(project=project, location=location)
    errors_table = out.replace(".predictions_", ".errors_")
    try:
        failed = bq.get_table(errors_table).num_rows
    except NotFound:
        failed = 0
    try:
        scored = bq.get_table(out).num_rows
    except NotFound:
        scored = 0
    print(f"{scored} customers scored, {failed} failed, in {took:.1f} minutes; predictions in {out}")
    if failed > max(10, scored // 100):
        first = list(bq.query(f"SELECT TO_JSON_STRING(prediction_error) AS e FROM `{errors_table}` LIMIT 1").result())
        raise RuntimeError(f"{failed} rows failed to score (limit 1%). First error: {first[0].e[:500] if first else '?'}")
    return out


@dsl.component(base_image=BASE, packages_to_install=PACKAGES)
def write_list(project: str, location: str, predictions: str, version: str) -> str:
    """Adds this week's call and email list to gift_ml.weekly_at_risk_vertex (one partition per week)."""
    from google.cloud import bigquery
    bq = bigquery.Client(project=project, location=location)
    script = f"""
    CREATE TABLE IF NOT EXISTS `{project}.gift_ml.weekly_at_risk_vertex` (
      snapshot_date DATE, customer_id STRING, risk FLOAT64, action STRING, model_version STRING, scored_at TIMESTAMP)
    PARTITION BY snapshot_date;
    DELETE FROM `{project}.gift_ml.weekly_at_risk_vertex`
    WHERE snapshot_date = (SELECT MAX(snapshot_date) FROM `{project}.gift_ml.vertex_scoring_input`);
    INSERT `{project}.gift_ml.weekly_at_risk_vertex`
    SELECT i.snapshot_date, customer_id, CAST(p.prediction AS FLOAT64) AS risk,
           IF(CAST(p.prediction AS FLOAT64) >= 0.7, 'call', 'email') AS action, '{version}', CURRENT_TIMESTAMP()
    FROM `{predictions}` p JOIN `{project}.gift_ml.vertex_scoring_input` i USING (customer_id)
    WHERE CAST(p.prediction AS FLOAT64) >= 0.4;  -- the prebuilt container returns the risk as text
    SELECT action, COUNT(*) AS customers, ROUND(AVG(risk), 3) AS average_risk
    FROM `{project}.gift_ml.weekly_at_risk_vertex`
    WHERE snapshot_date = (SELECT MAX(snapshot_date) FROM `{project}.gift_ml.vertex_scoring_input`)
    GROUP BY action ORDER BY action;"""
    rows = list(bq.query(script).result())
    summary = ", ".join(f"{r.action} {r.customers} (average risk {r.average_risk})" for r in rows)
    print("this week:", summary)
    return summary


@dsl.pipeline(name="gift-weekly-at-risk", description="Score this week's customers with prod's champion")
def scoring_pipeline(project: str, features_project: str, location: str = "europe-west2", inputs: int = 32):
    p = prepare(project=project, features_project=features_project, location=location, sql=THIS_WEEK_SQL,
                model_name=MODEL).set_display_name("prepare this week's customers")
    b = batch_predict(project=project, location=location, model_name=MODEL, version=p.output,
                      inputs=inputs).set_display_name("batch prediction with the champion")
    write_list(project=project, location=location, predictions=b.output,
               version=p.output).set_display_name("write the call and email list")


def main(a) -> int:
    out = Path(__file__).with_suffix(".json")
    compiler.Compiler().compile(scoring_pipeline, str(out))
    print("compiled", out.name)
    if not (a.run or a.schedule):
        return 0
    from google.cloud import aiplatform, storage
    aiplatform.init(project=a.project, location=a.location)
    # the number of inputs comes from the champion's columns.json, so the pipeline never guesses it
    import json
    parent = aiplatform.Model.list(filter='display_name="gift-lapse-risk"')[0]
    champion = aiplatform.Model(f"{parent.resource_name}@champion")
    b, pre = champion.uri.removeprefix("gs://").split("/", 1)
    inputs = len(json.loads(storage.Client(project=a.project).bucket(b).blob(pre.rstrip("/") + "/columns.json")
                            .download_as_text()))
    job = aiplatform.PipelineJob(
        display_name="gift-weekly-at-risk", template_path=str(out),
        pipeline_root=f"gs://{a.project}-gift-vertex/pipelines", enable_caching=False,
        parameter_values={"project": a.project, "features_project": a.features_project, "location": a.location,
                          "inputs": inputs})
    sa = f"gift-pipelines@{a.project}.iam.gserviceaccount.com"
    if a.schedule:
        s = job.create_schedule(display_name="gift-weekly-at-risk", cron=a.schedule, service_account=sa)
        print("schedule", s.resource_name, "cron", a.schedule, "(UTC)")
        return 0
    job.submit(service_account=sa)
    print("submitted:", job.resource_name)
    if a.wait:
        job.wait()
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True, help="the prod project")
    ap.add_argument("--features-project", required=True, help="the project that holds gift_gold")
    ap.add_argument("--location", default="europe-west2")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--wait", action="store_true")
    ap.add_argument("--schedule", help='a cron in UTC, for example "0 6 * * 1" (Mondays 06:00)')
    sys.exit(main(ap.parse_args()))
