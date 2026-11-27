"""Chapter 16: promotes a model version from test to prod, the governed way.

    python deploy/promote_vertex.py --test-project pw-test --prod-project pw-prod --version candidate \
        --approved-by "Priya (retention lead)" --reason "beats the champion on the test weeks"

What it does, in order, stopping at the first failure:
  1. the gate: the version's test AUC (a label written by the pipeline) must reach the floor, and must not be worse
     than prod's champion by more than the tolerance;
  2. copies the model files from the test bucket to the prod bucket, so prod never depends on test;
  3. registers them in prod's Model Registry as a new version with the alias `champion`, with who, why and the scores
     in its labels and description;
  4. adds a row to <prod>.gift_ml.vertex_model_approvals, a table that is only ever added to;
  5. moves the alias `champion` in the test registry to the same version, so the training pipeline's gate
     (Chapter 13) always compares new models with what prod is using.
In CI (Chapter 23) this runs only after a person approves the GitHub deployment; --approved-by comes from that approval.
"""
import argparse
import datetime as dt
import re
import sys

from google.cloud import aiplatform, bigquery, storage
from google.cloud.aiplatform.models import ModelRegistry

MODEL = "gift-lapse-risk"
FLOOR, TOLERANCE = 0.85, 0.005
SERVING_IMAGE = "europe-docker.pkg.dev/vertex-ai/prediction/xgboost-cpu.2-1:latest"


def find(project, location):
    aiplatform.init(project=project, location=location)
    found = aiplatform.Model.list(filter=f'display_name="{MODEL}"')
    return found[0] if found else None


def label_auc(model) -> float:
    return int(model.labels.get("test_auc_x10000", "0")) / 10000


def main(a) -> int:
    test = find(a.test_project, a.location)
    if test is None:
        print(f"REFUSED: no model {MODEL} in {a.test_project}")
        return 1
    candidate = aiplatform.Model(f"{test.resource_name}@{a.version}")
    cand_auc = label_auc(candidate)
    print(f"candidate {MODEL} version {candidate.version_id} in {a.test_project}: test AUC {cand_auc:.4f}")

    prod = find(a.prod_project, a.location)
    champion = None
    if prod is not None:
        try:
            champion = aiplatform.Model(f"{prod.resource_name}@champion")
        except Exception:  # a model with no champion alias
            champion = None
    champ_auc = label_auc(champion) if champion else None
    print("prod champion: " + (f"version {champion.version_id}, test AUC {champ_auc:.4f}" if champion else "none yet"))
    if cand_auc < FLOOR:
        print(f"REFUSED: below the floor of {FLOOR}")
        return 1
    if champ_auc is not None and cand_auc + TOLERANCE < champ_auc:
        print(f"REFUSED: worse than prod's champion by more than {TOLERANCE}")
        return 1
    if champion is not None and champion.labels.get("source_version") == candidate.version_id:
        print("NOTHING TO DO: this version is already prod's champion")
        return 0

    # 2. copy the files: model.bst and columns.json
    src = candidate.uri.removeprefix("gs://").split("/", 1)
    dest_bucket = f"{a.prod_project}-gift-vertex"
    dest_prefix = f"models/{MODEL}/test-version-{candidate.version_id}"
    gcs = storage.Client(project=a.prod_project)
    sb, db = gcs.bucket(src[0]), gcs.bucket(dest_bucket)
    copied = 0
    for blob in gcs.list_blobs(src[0], prefix=src[1].rstrip("/") + "/"):
        sb.copy_blob(blob, db, dest_prefix + "/" + blob.name.rsplit("/", 1)[-1])
        copied += 1
    print(f"copied {copied} files to gs://{dest_bucket}/{dest_prefix}")

    # 3. register in prod, moving the champion alias
    aiplatform.init(project=a.prod_project, location=a.location)
    if champion is not None:
        ModelRegistry(prod.resource_name).remove_version_aliases(["champion"], champion.version_id)
    who = re.sub(r"[^a-z0-9_-]+", "-", a.approved_by.lower()).strip("-")[:63]
    now = dt.datetime.now(dt.UTC)
    new = aiplatform.Model.upload(
        display_name=MODEL, parent_model=prod.resource_name if prod else None, is_default_version=True,
        version_aliases=["champion"], artifact_uri=f"gs://{dest_bucket}/{dest_prefix}",
        serving_container_image_uri=SERVING_IMAGE,
        labels={"test_auc_x10000": candidate.labels.get("test_auc_x10000", "0"), "approved_by": who,
                "source_project": a.test_project, "source_version": candidate.version_id},
        version_description=f"Promoted {now:%Y-%m-%d %H:%M} UTC by {a.approved_by}: {a.reason}. "
                            f"Test AUC {cand_auc:.4f}" + (f", replacing {champ_auc:.4f}" if champ_auc else ""))
    print(f"prod registry: version {new.version_id} is now champion")

    # 4. the approval record
    bq = bigquery.Client(project=a.prod_project, location=a.location)
    table = f"{a.prod_project}.gift_ml.vertex_model_approvals"
    bq.query(f"""CREATE TABLE IF NOT EXISTS `{table}` (
        promoted_at TIMESTAMP, model STRING, test_project STRING, test_version STRING, prod_version STRING,
        approved_by STRING, reason STRING, candidate_auc FLOAT64, replaced_auc FLOAT64)""").result()
    errors = bq.insert_rows_json(table, [{
        "promoted_at": now.isoformat(), "model": MODEL, "test_project": a.test_project,
        "test_version": candidate.version_id, "prod_version": new.version_id, "approved_by": a.approved_by,
        "reason": a.reason, "candidate_auc": cand_auc, "replaced_auc": champ_auc}])
    if errors:
        print("WARNING: the approval row was not written:", errors)
        return 1
    print(f"approval recorded in {table}")

    # 5. test's champion mirrors prod's
    aiplatform.init(project=a.test_project, location=a.location)
    reg = ModelRegistry(test.resource_name)
    for v in reg.list_versions():
        if "champion" in v.version_aliases and v.version_id != candidate.version_id:
            reg.remove_version_aliases(["champion"], v.version_id)
    reg.add_version_aliases(["champion"], candidate.version_id)
    print(f"test registry: version {candidate.version_id} is champion too, so the gate compares with it")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-project", required=True)
    ap.add_argument("--prod-project", required=True)
    ap.add_argument("--version", default="candidate", help="a version number or an alias")
    ap.add_argument("--approved-by", required=True)
    ap.add_argument("--reason", required=True)
    ap.add_argument("--location", default="europe-west2")
    sys.exit(main(ap.parse_args()))
