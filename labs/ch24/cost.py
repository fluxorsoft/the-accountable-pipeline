"""Chapter 24: what did it cost? Reads the Cloud Billing export in BigQuery, by project, service and line item.

    python labs/ch24/cost.py --billing-table <project.dataset.gcp_billing_export_v1_XXXXXX> \
        --projects pw-test pw-prod --since 2026-11-27

Turn the export on once (Billing, Billing export, BigQuery export, standard usage cost); after that every charge
lands in that table within a few hours. Credits (free tier, trials) are listed separately, so you can see both what
the work cost at list price and what you actually paid.
"""
import argparse

from google.cloud import bigquery

ap = argparse.ArgumentParser()
ap.add_argument("--billing-table", required=True)
ap.add_argument("--projects", nargs="+", required=True)
ap.add_argument("--since", required=True, help="first day, YYYY-MM-DD")
ap.add_argument("--until", help="last day, inclusive (default: today)")
ap.add_argument("--location", default="EU", help="the billing export dataset's location")
ap.add_argument("--top", type=int, default=12)
a = ap.parse_args()

bq = bigquery.Client(project=a.billing_table.split(".")[0], location=a.location)
params = [bigquery.ArrayQueryParameter("projects", "STRING", a.projects),
          bigquery.ScalarQueryParameter("since", "DATE", a.since),
          bigquery.ScalarQueryParameter("until", "DATE", a.until or "2999-12-31")]
cfg = bigquery.QueryJobConfig(query_parameters=params)
where = "project.id IN UNNEST(@projects) AND DATE(usage_start_time) BETWEEN @since AND @until"

tot = list(bq.query(f"""SELECT ANY_VALUE(currency) AS cur, ROUND(SUM(cost), 2) AS cost,
    ROUND(SUM((SELECT IFNULL(SUM(c.amount), 0) FROM UNNEST(credits) c)), 2) AS credits,
    MAX(export_time) AS newest FROM `{a.billing_table}` WHERE {where}""", job_config=cfg).result())[0]
print(f"{', '.join(a.projects)} from {a.since}: {tot.cur} {tot.cost:.2f} at list price, credits {tot.credits:.2f}, "
      f"paid {tot.cost + tot.credits:.2f} (export complete to {tot.newest:%Y-%m-%d %H:%M} UTC)")

print("\nby project and service:")
for r in bq.query(f"""SELECT project.id AS p, service.description AS s, ROUND(SUM(cost), 2) AS cost
    FROM `{a.billing_table}` WHERE {where} GROUP BY 1, 2 HAVING cost >= 0.01 ORDER BY cost DESC""",
                  job_config=cfg).result():
    print(f"  {r.p:<16} {r.s:<28} {r.cost:7.2f}")

print(f"\nthe {a.top} biggest line items:")
for r in bq.query(f"""SELECT service.description AS s, sku.description AS k, ROUND(SUM(cost), 2) AS cost,
    ROUND(SUM(usage.amount_in_pricing_units), 2) AS used, ANY_VALUE(usage.pricing_unit) AS unit
    FROM `{a.billing_table}` WHERE {where} GROUP BY 1, 2 HAVING cost >= 0.01 ORDER BY cost DESC LIMIT {a.top}""",
                  job_config=cfg).result():
    print(f"  {r.cost:6.2f}  {r.s}: {r.k} ({r.used:g} {r.unit})")
