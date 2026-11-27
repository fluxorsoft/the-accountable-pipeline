"""Sets up a project for the book's pipelines (Chapter 2). Safe to repeat.

    python deploy/setup_vertex.py --project <project> [--features-project <project>] [--location europe-west2]

--features-project is the project that holds gift_gold, if not this one (prod reads the shared features in test,
as in Book 1).

Creates:
  - the bucket gs://<project>-gift-vertex: pipeline files, model files, batch inputs and outputs;
  - the service account gift-pipelines, that every pipeline runs as, with only:
      Vertex AI User and BigQuery Job User on the project (run pipelines, training and batch jobs; run queries),
      Logs Writer (its steps can write logs),
      read on the dataset gift_gold, write on gift_ml,
      Storage Object Admin on its own bucket (nothing else in Cloud Storage),
      permission to act as itself (a pipeline starts its steps as the same account);
  - the APIs the book uses: Vertex AI, BigQuery, Cloud Storage, Artifact Registry.
Uses your application-default credentials; you need to be able to create service accounts and grant roles.
"""
from __future__ import annotations

import argparse
import sys
import time

import google.auth
from google.auth.transport.requests import AuthorizedSession
from google.cloud import bigquery

SA_ID = "gift-pipelines"
APIS = ["aiplatform.googleapis.com", "bigquery.googleapis.com", "storage.googleapis.com", "artifactregistry.googleapis.com"]
PROJECT_ROLES = ["roles/aiplatform.user", "roles/bigquery.jobUser", "roles/logging.logWriter"]


def add_binding(s, get_url, set_url, role, member, method_get="POST"):
    pol = (s.post(get_url, json={}) if method_get == "POST" else s.get(get_url)).json()
    b = next((x for x in pol.setdefault("bindings", []) if x["role"] == role), None)
    if b is None:
        pol["bindings"].append({"role": role, "members": [member]})
    elif member in b["members"]:
        return
    else:
        b["members"].append(member)
    r = s.post(set_url, json={"policy": pol}) if method_get == "POST" else s.put(set_url, json=pol)
    r.raise_for_status()


def main(a) -> int:
    creds, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
    s = AuthorizedSession(creds)
    p, loc = a.project, a.location
    for api in APIS:
        s.post(f"https://serviceusage.googleapis.com/v1/projects/{p}/services/{api}:enable").raise_for_status()
    print("APIs on:", ", ".join(x.split(".")[0] for x in APIS))

    sa = f"{SA_ID}@{p}.iam.gserviceaccount.com"
    member = f"serviceAccount:{sa}"
    if s.get(f"https://iam.googleapis.com/v1/projects/{p}/serviceAccounts/{sa}").status_code == 404:
        s.post(f"https://iam.googleapis.com/v1/projects/{p}/serviceAccounts",
               json={"accountId": SA_ID, "serviceAccount": {"displayName": "The book's pipelines"}}).raise_for_status()
        time.sleep(10)
    print("service account", sa)
    crm = f"https://cloudresourcemanager.googleapis.com/v1/projects/{p}"
    for role in PROJECT_ROLES:
        add_binding(s, f"{crm}:getIamPolicy", f"{crm}:setIamPolicy", role, member)
        print(f"project: {role}")
    sa_url = f"https://iam.googleapis.com/v1/projects/{p}/serviceAccounts/{sa}"
    add_binding(s, f"{sa_url}:getIamPolicy", f"{sa_url}:setIamPolicy", "roles/iam.serviceAccountUser", member)
    print("it may act as itself (pipelines start their steps as the same account)")

    bucket = f"{p}-gift-vertex"
    r = s.get(f"https://storage.googleapis.com/storage/v1/b/{bucket}")
    if r.status_code == 404:
        s.post("https://storage.googleapis.com/storage/v1/b", params={"project": p},
               json={"name": bucket, "location": loc, "iamConfiguration": {"uniformBucketLevelAccess": {"enabled": True}}}
               ).raise_for_status()
    b_url = f"https://storage.googleapis.com/storage/v1/b/{bucket}/iam"
    add_binding(s, b_url, b_url, "roles/storage.objectAdmin", member, method_get="GET")
    print(f"bucket gs://{bucket}: object admin for the account")

    bq = bigquery.Client(project=p, location=loc)
    ml = bigquery.Dataset(f"{p}.gift_ml")
    ml.location = loc
    bq.create_dataset(ml, exists_ok=True)
    fp = a.features_project or p
    for ds_id, role in ((f"{fp}.gift_gold", "READER"), (f"{p}.gift_ml", "WRITER")):
        d = bq.get_dataset(ds_id)
        ds = ds_id if fp != p else ds_id.split(".", 1)[1]
        entries = list(d.access_entries)
        if not any(e.entity_id == sa and e.role == role for e in entries):
            entries.append(bigquery.AccessEntry(role, "userByEmail", sa))
            d.access_entries = entries
            bq.update_dataset(d, ["access_entries"])
        print(f"dataset {ds}: {role.lower()} for the account")
    print("note: new grants can take a few minutes to apply everywhere")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True)
    ap.add_argument("--features-project", help="the project that holds gift_gold, if not --project")
    ap.add_argument("--location", default="europe-west2")
    sys.exit(main(ap.parse_args()))
