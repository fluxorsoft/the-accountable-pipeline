"""Waits for a Vertex AI pipeline run and prints each step: state, how long it took, and its metrics.

    python tools/watch_pipeline.py <pipeline job resource name, or its last part> --project <project>
"""
import argparse
import sys
import time

from google.cloud import aiplatform


def main(a) -> int:
    aiplatform.init(project=a.project, location=a.location)
    name = a.job if a.job.startswith("projects/") else f"projects/{a.project}/locations/{a.location}/pipelineJobs/{a.job}"
    job = aiplatform.PipelineJob.get(name)
    while job.state.name in ("PIPELINE_STATE_QUEUED", "PIPELINE_STATE_PENDING", "PIPELINE_STATE_RUNNING"):
        time.sleep(30)
        job = aiplatform.PipelineJob.get(name)
    g = job.gca_resource
    total = (g.end_time - g.create_time).total_seconds() / 60 if g.end_time else 0
    print(f"run {job.display_name}: {job.state.name.replace('PIPELINE_STATE_', '')} in {total:.1f} minutes")
    for t in sorted(g.job_detail.task_details, key=lambda t: t.create_time):
        if t.task_name.startswith("gift-") or t.task_name == job.display_name:
            continue
        mins = (t.end_time - t.start_time).total_seconds() / 60 if t.end_time and t.start_time else 0
        print(f"  {t.task_name:<28} {t.state.name:<10} {mins:5.1f} min")
        for out in t.outputs.values():
            for art in out.artifacts:
                md = dict(art.metadata.items()) if art.metadata else {}
                shown = {k: v for k, v in md.items() if k not in ("display_name",)}
                if shown and art.schema_title in ("system.Metrics", "system.Dataset"):
                    print("      " + ", ".join(f"{k} {v:g}" if isinstance(v, float) else f"{k} {v}" for k, v in sorted(shown.items())))
        if t.error and t.error.message:
            print("      error:", t.error.message[:300])
    return 0 if job.state.name == "PIPELINE_STATE_SUCCEEDED" else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("job")
    ap.add_argument("--project", required=True)
    ap.add_argument("--location", default="europe-west2")
    sys.exit(main(ap.parse_args()))
