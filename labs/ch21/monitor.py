"""Chapter 21: Vertex AI Model Monitoring compares this week's customers with the training weeks, feature by feature.

    python labs/ch21/monitor.py --project pw-test              # this week, as it really is
    python labs/ch21/monitor.py --project pw-test --broken     # this week, with the web tracking broken

The first run creates a model monitor for the champion (a description of what the model learned from, and how much
change is alarming); each run then starts a monitoring job on a week of data and prints the features that drifted.
Nothing is copied: the training weeks, this week and the broken week are all SQL queries over gift_gold.
"""
import argparse
import sys
import time

from google.cloud import aiplatform
from vertexai.resources.preview import ml_monitoring as mm

WEB = ["sessions_7d", "sessions_30d", "active_days_30d", "product_views_30d", "add_to_cart_30d", "searches_30d"]
CATEGORICAL = {"country", "loyalty_tier", "email_opt_in"}
NUMERIC = ["tenure_days", "orders_30d", "orders_90d", "orders_lifetime", "spend_90d_gbp", "avg_order_value_90d_gbp",
           "days_since_last_order", "return_rate_180d", "distinct_categories_90d", *WEB,
           "tickets_90d", "complaints_90d", "open_tickets", "avg_resolution_hours_90d"]


def select(fp: str, where: str, broken: bool) -> str:
    web = ", ".join(f"0 AS {w}" if broken else f"g.{w}" for w in WEB)
    return f"""
SELECT CAST(p.country AS STRING) AS country, p.loyalty_tier, CAST(p.email_opt_in AS STRING) AS email_opt_in,
  p.tenure_days, o.orders_30d, o.orders_90d, o.orders_lifetime, o.spend_90d_gbp, o.avg_order_value_90d_gbp,
  o.days_since_last_order, o.return_rate_180d, o.distinct_categories_90d, {web},
  s.tickets_90d, s.complaints_90d, s.open_tickets, s.avg_resolution_hours_90d
FROM `{fp}.gift_gold.order_features` o
JOIN `{fp}.gift_gold.customer_profile_features` p USING (customer_id, feature_timestamp)
JOIN `{fp}.gift_gold.engagement_features` g USING (customer_id, feature_timestamp)
JOIN `{fp}.gift_gold.support_features` s USING (customer_id, feature_timestamp)
WHERE {where}"""


def main(a) -> int:
    aiplatform.init(project=a.project, location=a.location)
    fp = a.features_project or a.project
    parent = aiplatform.Model.list(filter='display_name="gift-lapse-risk"')[0]
    champion = aiplatform.Model(f"{parent.resource_name}@champion")
    found = [m for m in mm.ModelMonitor.list() if m.display_name == "gift-lapse-risk-monitor"] if hasattr(
        mm.ModelMonitor, "list") else []
    if found:
        monitor = found[0]
        print("using monitor", monitor.resource_name)
    else:
        schema = mm.spec.ModelMonitoringSchema(
            feature_fields=[mm.spec.FieldSchema(name=c, data_type="categorical") for c in sorted(CATEGORICAL)]
            + [mm.spec.FieldSchema(name=c, data_type="float") for c in NUMERIC])
        training = select(fp, "o.feature_timestamp < TIMESTAMP('2026-04-06') AND o.days_since_last_order <= 365", False)
        monitor = mm.ModelMonitor.create(
            display_name="gift-lapse-risk-monitor", model_name=parent.resource_name,
            model_version_id=champion.version_id, model_monitoring_schema=schema,
            training_dataset=mm.spec.MonitoringInput(query=training),
            tabular_objective_spec=mm.spec.TabularObjective(feature_drift_spec=mm.spec.DataDriftSpec(
                default_categorical_alert_threshold=0.1, default_numeric_alert_threshold=0.1)),
            output_spec=mm.spec.OutputSpec(gcs_base_dir=f"gs://{a.project}-gift-vertex/monitoring"))
        print("created monitor", monitor.resource_name, "for champion version", champion.version_id)

    if a.job:
        job_name = f"{monitor.resource_name}/modelMonitoringJobs/{a.job}"
    else:
        week = ("o.feature_timestamp = (SELECT MAX(feature_timestamp) FROM `" + fp + ".gift_gold.order_features`)"
                " AND o.days_since_last_order <= 365")
        t0 = time.time()
        job = monitor.run(display_name="gift-weekly-drift" + ("-broken" if a.broken else ""),
                          target_dataset=mm.spec.MonitoringInput(query=select(fp, week, a.broken)), sync=True)
        job_name = job.resource_name
        print(f"monitoring job {job_name.rsplit('/', 1)[-1]} finished in {(time.time() - t0) / 60:.1f} minutes")
    found = []
    for al in monitor.search_alerts(model_monitoring_job_name=job_name).get("model_monitoring_alerts", []):
        found.append((float(al.anomaly.tabular_anomaly.anomaly), al.stats_name, al.objective_type,
                      al.anomaly.tabular_anomaly.condition.threshold))
    if not found:
        print("no feature drifted past its threshold")
    for value, feature, kind, threshold in sorted(found, reverse=True):
        print(f"  DRIFT {feature:<26} {value:.3f} (threshold {threshold}, {kind})")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True)
    ap.add_argument("--features-project")
    ap.add_argument("--location", default="europe-west2")
    ap.add_argument("--job", help="print the alerts of an earlier monitoring job instead of running a new one")
    ap.add_argument("--broken", action="store_true", help="zero the six web features, as if tracking had broken")
    sys.exit(main(ap.parse_args()))
