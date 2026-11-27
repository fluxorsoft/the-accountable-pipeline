"""Prints the error lines of a failed pipeline step or job, newest first, so you do not have to open the console.

    python tools/job_logs.py <job id from the error message> --project <project> [--all]

The job id is the number after job_id in the link that tools/watch_pipeline.py prints for a failed step.
"""
import argparse

import google.auth
from google.auth.transport.requests import AuthorizedSession

ap = argparse.ArgumentParser()
ap.add_argument("job_id")
ap.add_argument("--project", required=True)
ap.add_argument("--all", action="store_true", help="every line, not only errors")
ap.add_argument("--lines", type=int, default=30)
a = ap.parse_args()

creds, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
http = AuthorizedSession(creds.with_quota_project(a.project))
flt = f'resource.labels.job_id="{a.job_id}"' + ("" if a.all else " AND severity>=ERROR")
r = http.post("https://logging.googleapis.com/v2/entries:list", json={
    "resourceNames": [f"projects/{a.project}"], "filter": flt, "orderBy": "timestamp desc", "pageSize": a.lines})
r.raise_for_status()
for e in r.json().get("entries", []):
    text = e.get("textPayload") or e.get("jsonPayload", {}).get("message", "")
    print(text.rstrip()[:500])
