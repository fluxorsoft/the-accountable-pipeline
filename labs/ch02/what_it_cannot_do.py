"""Chapter 2: check what the pipelines' service account can and cannot do, without ever acting as it.

    python labs/ch02/what_it_cannot_do.py --project pw-test

Asks Google's Policy Troubleshooter one question per line: "does gift-pipelines have this permission on this thing?"
It only reads policies; it changes nothing and never borrows the account's identity. (It turns on the Policy
Troubleshooter API in the project the first time, which is free.)
"""
import argparse

import google.auth
from google.auth.transport.requests import AuthorizedSession

ap = argparse.ArgumentParser()
ap.add_argument("--project", required=True)
a = ap.parse_args()
p = a.project

creds, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
http = AuthorizedSession(creds.with_quota_project(p))  # bill the check to this project
http.post(f"https://serviceusage.googleapis.com/v1/projects/{p}/services/policytroubleshooter.googleapis.com:enable")
sa = f"gift-pipelines@{p}.iam.gserviceaccount.com"

BQ = f"//bigquery.googleapis.com/projects/{p}/datasets"
CHECKS = [  # (what, resource, permission, what we expect)
    ("read the feature tables (gift_gold)", f"{BQ}/gift_gold/tables/lapse_entities", "bigquery.tables.getData", True),
    ("change the feature tables (gift_gold)", f"{BQ}/gift_gold/tables/lapse_entities", "bigquery.tables.updateData", False),
    ("read raw customer changes (gift_bronze)", f"{BQ}/gift_bronze/tables/cdc_customers", "bigquery.tables.getData", False),
    ("read clean history (gift_silver)", f"{BQ}/gift_silver/tables/orders", "bigquery.tables.getData", False),
    ("write predictions (gift_ml)", f"{BQ}/gift_ml", "bigquery.tables.create", True),
    ("run queries in the project", f"//cloudresourcemanager.googleapis.com/projects/{p}", "bigquery.jobs.create", True),
    ("write files in its own bucket", f"//storage.googleapis.com/projects/_/buckets/{p}-gift-vertex",
     "storage.objects.create", True),
    ("list every bucket in the project", f"//cloudresourcemanager.googleapis.com/projects/{p}", "storage.buckets.list",
     False),
    ("run pipelines and training jobs", f"//cloudresourcemanager.googleapis.com/projects/{p}",
     "aiplatform.pipelineJobs.create", True),
    ("give itself more roles", f"//cloudresourcemanager.googleapis.com/projects/{p}",
     "resourcemanager.projects.setIamPolicy", False),
    ("create other service accounts", f"//cloudresourcemanager.googleapis.com/projects/{p}",
     "iam.serviceAccounts.create", False),
]

print(f"what {sa} may do:")
surprises = 0
for what, resource, permission, expected in CHECKS:
    r = http.post("https://policytroubleshooter.googleapis.com/v1/iam:troubleshoot", json={"accessTuple": {
        "principal": sa, "fullResourceName": resource, "permission": permission}})
    access = r.json().get("access", r.text[:80]) if r.ok else f"error {r.status_code}"
    granted = access == "GRANTED"
    ok = granted == expected and access in ("GRANTED", "NOT_GRANTED")
    surprises += not ok
    print(f"  {what:<42} {'allowed' if granted else 'refused':<8} {'' if ok else '<- UNEXPECTED: ' + access}")
print("no surprises" if not surprises else f"{surprises} surprise(s): read the lines marked UNEXPECTED")
