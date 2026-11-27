"""Chapter 23: one-time setup so the GitHub workflows can reach Google Cloud with no key stored anywhere.

    python deploy/setup_github_ci.py --test-project pw-test --prod-project pw-prod --repo owner/vertex-mlops

Creates, in the test project:
  - a Workload Identity pool `github-vertex-mlops` with a GitHub provider that accepts tokens from this repository only;
  - gift-ci: may start pipelines (Vertex AI User), as gift-pipelines only, and write pipeline files in the test bucket.
    Usable only by jobs in the repository's `test` environment.
  - gift-promote: may read the test registry and test bucket, and in prod: register models (Vertex AI User), write the
    prod bucket and the approvals table. Usable only by jobs in the `production` environment.
Then sets the GitHub environments `test` and `production` and their variables (gh must be signed in, repo admin).
Safe to run again. New grants can take a few minutes to apply.
"""
import argparse
import subprocess
import sys
import time

import google.auth
from google.auth.transport.requests import AuthorizedSession
from google.cloud import bigquery

POOL, PROVIDER = "github-vertex-mlops", "github"


def add_binding(s, get_url, set_url, role, member, rest_get=False):
    pol = s.get(get_url).json() if rest_get else s.post(get_url, json={}).json()
    b = next((x for x in pol.setdefault("bindings", []) if x["role"] == role), None)
    if b and member in b["members"]:
        return
    if b:
        b["members"].append(member)
    else:
        pol["bindings"].append({"role": role, "members": [member]})
    r = s.put(set_url, json=pol) if rest_get else s.post(set_url, json={"policy": pol})
    r.raise_for_status()


def ensure_sa(s, project, sa_id, title):
    email = f"{sa_id}@{project}.iam.gserviceaccount.com"
    if s.get(f"https://iam.googleapis.com/v1/projects/{project}/serviceAccounts/{email}").status_code == 404:
        s.post(f"https://iam.googleapis.com/v1/projects/{project}/serviceAccounts",
               json={"accountId": sa_id, "serviceAccount": {"displayName": title}}).raise_for_status()
        time.sleep(10)
    return email


def project_role(s, project, role, member):
    crm = f"https://cloudresourcemanager.googleapis.com/v1/projects/{project}"
    add_binding(s, f"{crm}:getIamPolicy", f"{crm}:setIamPolicy", role, member)


def bucket_role(s, bucket, role, member):
    url = f"https://storage.googleapis.com/storage/v1/b/{bucket}/iam"
    add_binding(s, url, url, role, member, rest_get=True)


def sa_role(s, project, sa_email, role, member):
    url = f"https://iam.googleapis.com/v1/projects/{project}/serviceAccounts/{sa_email}"
    add_binding(s, f"{url}:getIamPolicy", f"{url}:setIamPolicy", role, member)


def main(a) -> int:
    creds, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
    s = AuthorizedSession(creds)
    t, p = a.test_project, a.prod_project
    number = s.get(f"https://cloudresourcemanager.googleapis.com/v1/projects/{t}").json()["projectNumber"]
    for api in ("iam.googleapis.com", "iamcredentials.googleapis.com", "sts.googleapis.com"):
        s.post(f"https://serviceusage.googleapis.com/v1/projects/{t}/services/{api}:enable").raise_for_status()

    # 1. the pool and the provider: only tokens from this repository are accepted
    base = f"https://iam.googleapis.com/v1/projects/{t}/locations/global/workloadIdentityPools"
    if s.get(f"{base}/{POOL}").status_code == 404:
        s.post(base, params={"workloadIdentityPoolId": POOL},
               json={"displayName": "GitHub: vertex-mlops"}).raise_for_status()
        time.sleep(15)
    if s.get(f"{base}/{POOL}/providers/{PROVIDER}").status_code == 404:
        s.post(f"{base}/{POOL}/providers", params={"workloadIdentityPoolProviderId": PROVIDER}, json={
            "displayName": "GitHub Actions",
            "attributeMapping": {"google.subject": "assertion.sub", "attribute.repository": "assertion.repository",
                                 "attribute.environment": "assertion.environment"},
            "attributeCondition": f"assertion.repository == '{a.repo}'",
            "oidc": {"issuerUri": "https://token.actions.githubusercontent.com"}}).raise_for_status()
        time.sleep(15)
    provider = f"projects/{number}/locations/global/workloadIdentityPools/{POOL}/providers/{PROVIDER}"
    principal = f"principalSet://iam.googleapis.com/projects/{number}/locations/global/workloadIdentityPools/{POOL}"
    print("pool and provider:", provider, "(tokens from", a.repo, "only)")

    # 2. gift-ci: start pipelines in test, as gift-pipelines
    ci = ensure_sa(s, t, "gift-ci", "GitHub Actions: submits training pipelines")
    project_role(s, t, "roles/aiplatform.user", f"serviceAccount:{ci}")
    sa_role(s, t, f"gift-pipelines@{t}.iam.gserviceaccount.com", "roles/iam.serviceAccountUser", f"serviceAccount:{ci}")
    bucket_role(s, f"{t}-gift-vertex", "roles/storage.objectAdmin", f"serviceAccount:{ci}")
    bucket_role(s, f"{t}-gift-vertex", "roles/storage.legacyBucketReader", f"serviceAccount:{ci}")  # the SDK checks it exists
    sa_role(s, t, ci, "roles/iam.workloadIdentityUser", f"{principal}/attribute.environment/test")
    print(f"{ci}: Vertex AI User in {t}, acts as gift-pipelines, writes the test bucket; environment 'test' only")

    # 3. gift-promote: read test, write prod
    pr = ensure_sa(s, t, "gift-promote", "GitHub Actions: promotes reviewed models to prod")
    bucket_role(s, f"{t}-gift-vertex", "roles/storage.objectViewer", f"serviceAccount:{pr}")
    project_role(s, t, "roles/aiplatform.user", f"serviceAccount:{pr}")  # moves the champion alias in test
    project_role(s, p, "roles/aiplatform.user", f"serviceAccount:{pr}")
    project_role(s, p, "roles/bigquery.jobUser", f"serviceAccount:{pr}")
    bucket_role(s, f"{p}-gift-vertex", "roles/storage.objectAdmin", f"serviceAccount:{pr}")
    bq = bigquery.Client(project=p, location=a.location)
    d = bq.get_dataset(f"{p}.gift_ml")
    if not any(e.entity_id == pr and e.role == "WRITER" for e in d.access_entries):
        d.access_entries = [*d.access_entries, bigquery.AccessEntry("WRITER", "userByEmail", pr)]
        bq.update_dataset(d, ["access_entries"])
    sa_role(s, t, pr, "roles/iam.workloadIdentityUser", f"{principal}/attribute.environment/production")
    print(f"{pr}: reads test, registers in {p}, writes the prod bucket and gift_ml; environment 'production' only")

    # 4. GitHub environments and variables (names and IDs, not secrets: nothing here grants access by itself)
    for env, values in (("test", {"GCP_WIF_PROVIDER": provider, "GCP_CI_SA": ci, "GCP_TEST_PROJECT": t}),
                        ("production", {"GCP_WIF_PROVIDER": provider, "GCP_PROMOTE_SA": pr, "GCP_TEST_PROJECT": t,
                                        "GCP_PROD_PROJECT": p})):
        subprocess.run(["gh", "api", "-X", "PUT", f"repos/{a.repo}/environments/{env}"], check=True,
                       capture_output=True)
        for k, v in values.items():
            subprocess.run(["gh", "variable", "set", k, "--env", env, "--body", v, "--repo", a.repo], check=True,
                           capture_output=True)
        print(f"GitHub environment '{env}': {', '.join(values)}")
    print("note: new grants can take a few minutes to apply; add required reviewers to 'production' in the repository "
          "settings (public repositories, or GitHub Team or Enterprise for private ones)")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-project", required=True)
    ap.add_argument("--prod-project", required=True)
    ap.add_argument("--repo", required=True, help="owner/name on GitHub")
    ap.add_argument("--location", default="europe-west2")
    sys.exit(main(ap.parse_args()))
