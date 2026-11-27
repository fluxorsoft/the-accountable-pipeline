"""Chapter 24: follow prod's champion back to the data it learned from, one link at a time.

    python labs/ch24/lineage.py --test-project pw-test --prod-project pw-prod

The chain an auditor asks for: which model is in production, who approved it and why (the approvals table), which
test version it came from, which pipeline run trained it, which training data that run read (the extract step's
artifact), and the exact BigQuery job behind that data: the query, the tables it read and when it ran. Every link is
a record the platform kept on its own; nothing here depends on anyone's memory.
"""
import argparse
import re

from google.cloud import aiplatform, bigquery

ap = argparse.ArgumentParser()
ap.add_argument("--test-project", required=True)
ap.add_argument("--prod-project", required=True)
ap.add_argument("--location", default="europe-west2")
a = ap.parse_args()

# 1. what is in production
aiplatform.init(project=a.prod_project, location=a.location)
prod = aiplatform.Model.list(filter='display_name="gift-lapse-risk"')[0]
champ = aiplatform.Model(f"{prod.resource_name}@champion")
print(f"1. prod champion: gift-lapse-risk version {champ.version_id} in {a.prod_project}")
print(f"   files: {champ.uri}")

# 2. who approved it, when and why
bq = bigquery.Client(project=a.prod_project, location=a.location)
row = list(bq.query(f"""SELECT promoted_at, test_version, approved_by, reason, candidate_auc, replaced_auc
  FROM `{a.prod_project}.gift_ml.vertex_model_approvals` WHERE prod_version = @v
  ORDER BY promoted_at DESC LIMIT 1""", job_config=bigquery.QueryJobConfig(query_parameters=[
    bigquery.ScalarQueryParameter("v", "STRING", champ.version_id)])).result())[0]
print(f"2. approved {row.promoted_at:%Y-%m-%d %H:%M} UTC by {row.approved_by}")
print(f"   reason: {row.reason}")
print(f"   test AUC {row.candidate_auc:.4f}" + (f", replacing {row.replaced_auc:.4f}" if row.replaced_auc else ""))

# 3. the test version it came from, and the pipeline run that trained it
aiplatform.init(project=a.test_project, location=a.location)
test = aiplatform.Model.list(filter='display_name="gift-lapse-risk"')[0]
src = aiplatform.Model(f"{test.resource_name}@{row.test_version}")
run_id = re.search(r"pipeline run (\S+)", src.version_description or "").group(1)
print(f"3. from test version {src.version_id}, trained by pipeline run {run_id}")
job = aiplatform.PipelineJob.get(f"projects/{a.test_project}/locations/{a.location}/pipelineJobs/{run_id}")
g = job.gca_resource
print(f"   run {g.state.name.replace('PIPELINE_STATE_', '').lower()}, {g.create_time:%Y-%m-%d %H:%M} UTC, "
      f"as {g.service_account}")
params = dict(g.runtime_config.parameter_values)
print("   settings: " + ", ".join(f"{k}={v:g}" if isinstance(v, float) else f"{k}={v}"
                                   for k, v in sorted(params.items()) if k not in ("project", "location")))

# 4. the training data that run read
bq_job_id = None
for t in g.job_detail.task_details:
    if t.task_name == "extract":
        for out in t.outputs.values():
            for art in out.artifacts:
                md = dict(art.metadata.items())
                bq_job_id = md.get("bigquery_job")
                print(f"4. training data: {int(md.get('rows', 0))} rows up to {md.get('until')}, file {art.uri}")
                if t.state.name == "SKIPPED":
                    print("   (this step was reused from an earlier run by caching; the artifact records the original job)")

# 5. the BigQuery job behind that data
if bq_job_id:
    bjob = bigquery.Client(project=a.test_project, location=a.location).get_job(bq_job_id)
    tables = sorted({f"{t.dataset_id}.{t.table_id}" for t in (bjob.referenced_tables or [])})
    if not tables:  # a cached result lists no tables, so read them from the query text itself
        tables = sorted(set(re.findall(r"`[\w-]+\.(\w+\.\w+)`", bjob.query or "")))
    print(f"5. BigQuery job {bq_job_id}: ran {bjob.created:%Y-%m-%d %H:%M} UTC as {bjob.user_email}, "
          f"read {bjob.total_bytes_processed / 1e6:.0f} MB" + (" (answered from BigQuery's result cache: the same "
                                                                "query had run before on unchanged tables)"
                                                                if bjob.cache_hit else ""))
    print(f"   from: {', '.join(tables)}")
    print("   (BigQuery keeps job history for 180 days: export it, as Chapter 24 explains, to keep it longer)")
