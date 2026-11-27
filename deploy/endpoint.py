"""Chapters 19 and 20: an online endpoint for the lapse model, an A/B split, and tearing it all down.

    python deploy/endpoint.py --project pw-test deploy --version champion        # one model, all the traffic
    python deploy/endpoint.py --project pw-test call --customers 200              # score live customers, time it
    python deploy/endpoint.py --project pw-test split --version 2 --percent 10    # add a challenger at 10%
    python deploy/endpoint.py --project pw-test report                            # who answered, from the log
    python deploy/endpoint.py --project pw-test teardown                          # undeploy and delete: stops the bill

An endpoint costs money for every hour a model is deployed on it, used or not (one n1-standard-2 replica is about
GBP 0.09 an hour at list price in London). The teardown step is part of the lab, not an option.
Each call is written to gift_ml.online_predictions: which model version answered, the risk, and how long it took, so
the A/B test can be decided later from data, not from memory.
"""
import argparse
import datetime as dt
import json
import sys
import time

from google.cloud import aiplatform, bigquery, storage

MODEL, ENDPOINT = "gift-lapse-risk", "gift-lapse-online"
SQL = """
SELECT o.customer_id, p.country, p.loyalty_tier, p.email_opt_in, p.tenure_days,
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
ORDER BY FARM_FINGERPRINT(o.customer_id) LIMIT {n}
"""


def model_version(version: str):
    parent = aiplatform.Model.list(filter=f'display_name="{MODEL}"')[0]
    return aiplatform.Model(f"{parent.resource_name}@{version}")


def endpoint():
    found = aiplatform.Endpoint.list(filter=f'display_name="{ENDPOINT}"')
    return found[0] if found else None


def deploy(a):
    ep = endpoint() or aiplatform.Endpoint.create(display_name=ENDPOINT)
    m = model_version(a.version)
    t0 = time.time()
    m.deploy(endpoint=ep, deployed_model_display_name=f"v{m.version_id}", machine_type="n1-standard-2",
             min_replica_count=1, max_replica_count=2, traffic_percentage=100,
             service_account=f"gift-pipelines@{a.project}.iam.gserviceaccount.com")
    print(f"version {m.version_id} deployed to {ENDPOINT} in {(time.time() - t0) / 60:.1f} minutes, 100% of traffic")


def split(a):
    ep = endpoint()
    m = model_version(a.version)
    t0 = time.time()
    m.deploy(endpoint=ep, deployed_model_display_name=f"v{m.version_id}", machine_type="n1-standard-2",
             min_replica_count=1, max_replica_count=1, traffic_percentage=a.percent,
             service_account=f"gift-pipelines@{a.project}.iam.gserviceaccount.com")
    ep = endpoint()
    names = {d.id: d.display_name for d in ep.list_models()}
    print(f"challenger version {m.version_id} deployed in {(time.time() - t0) / 60:.1f} minutes")
    print("traffic:", ", ".join(f"{names[k]} {v}%" for k, v in ep.traffic_split.items()))


def call(a):
    ep = endpoint()
    names = {d.id: d.display_name for d in ep.list_models()}
    m = model_version("champion")
    b, pre = m.uri.removeprefix("gs://").split("/", 1)
    cols = json.loads(storage.Client(project=a.project).bucket(b).blob(pre.rstrip("/") + "/columns.json").download_as_text())
    bq = bigquery.Client(project=a.project, location=a.location)
    import pandas as pd
    df = bq.query(SQL.format(fp=a.features_project or a.project, n=a.customers)).to_dataframe()
    x = pd.get_dummies(df.drop(columns=["customer_id"]), columns=["country", "loyalty_tier"], dtype=float) \
        .reindex(columns=cols, fill_value=0.0).astype(float)
    rows, times = [], []
    for cid, inst in zip(df["customer_id"], x.to_numpy().tolist(), strict=False):
        inst = [None if v != v else v for v in inst]  # NaN (a missing value) is sent as null
        t0 = time.perf_counter()
        r = ep.predict(instances=[inst])
        ms = (time.perf_counter() - t0) * 1000
        times.append(ms)
        rows.append({"called_at": dt.datetime.now(dt.UTC).isoformat(), "customer_id": cid,
                     "model": names.get(r.deployed_model_id, r.deployed_model_id), "risk": float(r.predictions[0]),
                     "latency_ms": round(ms, 1)})
    table = f"{a.project}.gift_ml.online_predictions"
    bq.query(f"CREATE TABLE IF NOT EXISTS `{table}` (called_at TIMESTAMP, customer_id STRING, model STRING, "
             "risk FLOAT64, latency_ms FLOAT64)").result()
    errors = bq.insert_rows_json(table, rows)
    times.sort()
    print(f"{len(rows)} calls; latency median {times[len(times) // 2]:.0f} ms, 95th percentile "
          f"{times[int(len(times) * 0.95)]:.0f} ms (from this laptop, including the network)")
    by = {}
    for r in rows:
        by[r["model"]] = by.get(r["model"], 0) + 1
    print("answered by:", ", ".join(f"{k} {v}" for k, v in sorted(by.items())))
    if errors:
        print("WARNING: some rows were not logged:", errors[:2])


def report(a):
    bq = bigquery.Client(project=a.project, location=a.location)
    for r in bq.query(f"""SELECT model, COUNT(*) AS calls, ROUND(AVG(risk), 3) AS average_risk,
          ROUND(APPROX_QUANTILES(latency_ms, 100)[OFFSET(50)]) AS median_ms
        FROM `{a.project}.gift_ml.online_predictions` GROUP BY model ORDER BY model""").result():
        print(f"{r.model}: {r.calls} calls, average risk {r.average_risk}, median {r.median_ms:.0f} ms")


def teardown(a):
    ep = endpoint()
    if ep is None:
        print("no endpoint: nothing is running")
        return
    ep.undeploy_all()
    ep.delete()
    print(f"{ENDPOINT}: every model undeployed and the endpoint deleted; nothing is billed now")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True)
    ap.add_argument("--features-project", help="the project that holds gift_gold, if not --project")
    ap.add_argument("--location", default="europe-west2")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("deploy")
    d.add_argument("--version", default="champion")
    s = sub.add_parser("split")
    s.add_argument("--version", required=True)
    s.add_argument("--percent", type=int, default=10)
    c = sub.add_parser("call")
    c.add_argument("--customers", type=int, default=200)
    sub.add_parser("report")
    sub.add_parser("teardown")
    a = ap.parse_args()
    aiplatform.init(project=a.project, location=a.location)
    {"deploy": deploy, "split": split, "call": call, "report": report, "teardown": teardown}[a.cmd](a)
    sys.exit(0)
