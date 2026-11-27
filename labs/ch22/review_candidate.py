"""Chapter 22: what a person sees before deciding whether a retrained model replaces the champion.

    python labs/ch22/review_candidate.py --project pw-test

The weekly pipeline retrains, checks the contract, gates and registers a candidate on its own. It never promotes:
that is a person's decision. This report puts the newest candidate next to the champion, with the numbers that
decision needs (overall and per loyalty tier, from the experiment record), and ends with the command to run if the
answer is yes. If the answer is no, nothing needs doing: the champion stays.
"""
import argparse
import re

from google.cloud import aiplatform
from google.cloud.aiplatform.models import ModelRegistry

ap = argparse.ArgumentParser()
ap.add_argument("--project", required=True)
ap.add_argument("--prod-project", default="<prod-project>")
ap.add_argument("--location", default="europe-west2")
a = ap.parse_args()

aiplatform.init(project=a.project, location=a.location)
parent = aiplatform.Model.list(filter='display_name="gift-lapse-risk"')[0]
versions = ModelRegistry(parent.resource_name).list_versions()
champion = next(v for v in versions if "champion" in v.version_aliases)
candidates = [v for v in versions if "candidate" in v.version_aliases]
if not candidates or candidates[0].version_id == champion.version_id:
    print("no new candidate: the champion stays")
    raise SystemExit(0)
cand = candidates[0]

runs = aiplatform.get_experiment_df("gift-lapse-risk").set_index("run_name")


def facts(v):
    m = aiplatform.Model(f"{parent.resource_name}@{v.version_id}")
    run = re.search(r"pipeline run (\S+)", m.version_description or "")
    r = runs.loc[run.group(1)] if run and run.group(1) in runs.index else {}

    def get(k):
        return r.get(k) if hasattr(r, "get") else None
    return {"version": v.version_id, "registered": m.version_create_time.strftime("%d %b %H:%M"),
            "test AUC": get("metric.test_roc_auc"), "gold": get("metric.test_roc_auc_gold"),
            "silver": get("metric.test_roc_auc_silver"), "bronze": get("metric.test_roc_auc_bronze"),
            "depth": get("param.max_depth"), "trees": get("metric.trees")}


def fmt(v):
    if isinstance(v, float):
        return f"{v:.4f}" if v < 1 else f"{v:g}"
    return str(v)


c, n = facts(champion), facts(cand)
print(f"{'':<12}{'champion':>14}{'candidate':>14}{'change':>10}")
for k in ("version", "registered", "test AUC", "gold", "silver", "bronze", "depth", "trees"):
    cv, nv = c[k], n[k]
    diff = f"{nv - cv:+.4f}" if isinstance(cv, float) and isinstance(nv, float) and k not in ("depth", "trees") else ""
    print(f"{k:<12}{fmt(cv):>14}{fmt(nv):>14}{diff:>10}")
print(f"""
The gate already checked the floor and the margin. Your questions: is any tier worse in a way the business would mind?
Is the gain worth a change in production? If yes:
  python deploy/promote_vertex.py --test-project {a.project} --prod-project {a.prod_project} --version {cand.version_id} \\
      --approved-by "<your name and role>" --reason "<why>"
If no, do nothing: the champion stays, and this report is your record of looking.""")
