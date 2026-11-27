"""Chapters 10 to 15: the full lapse-risk training pipeline.

    python pipelines/training_pipeline.py --project <project> [--run] [--wait] [--min-auc 0.85] [--margin 0.005]

Six steps: check the data contract, extract, train, evaluate (overall and per loyalty tier), compare with the
registered champion (the gate), and register the new version, but only if the gate passed. Every run is recorded in
the Vertex AI experiment `gift-lapse-risk`, so runs can be compared side by side.

XGBoost is pinned to 2.1 so that the saved model loads in Vertex AI's prebuilt XGBoost 2.1 serving container
(Chapters 17 and 19) without a custom image.
"""

import argparse
import sys
from pathlib import Path

from kfp import compiler, dsl
from typing import NamedTuple

from kfp.dsl import Dataset, Input, Metrics, Model, Output

sys.path.insert(0, str(Path(__file__).parent))
from lapse_pipeline import TRAINING_SQL  # noqa: E402  the same SQL as Chapter 9

PACKAGES = ["pandas==2.2.3", "pyarrow==18.1.0", "xgboost==2.1.4", "scikit-learn==1.6.1",
            "google-cloud-bigquery==3.31.0", "db-dtypes==1.4.2", "google-cloud-aiplatform==1.165.1"]
BASE = "python:3.11-slim"
MODEL_NAME = "gift-lapse-risk"
SERVING_IMAGE = "europe-docker.pkg.dev/vertex-ai/prediction/xgboost-cpu.2-1:latest"


@dsl.component(base_image=BASE, packages_to_install=PACKAGES)
def resolve_dates(project: str, location: str, until: str, train_until: str, evaluate_until: str) -> NamedTuple(
        "Dates", [("until", str), ("train_until", str), ("evaluate_until", str)]):
    """Fixed dates pass straight through (the book's labs use them, so every run is comparable).

    With until="latest" (the weekly schedule, Chapter 22) the cut-off is the newest Monday whose 90-day label is
    complete, and the windows move with it: the last 10 weeks are the test weeks, the 8 before them evaluate, and
    everything earlier trains. A scheduled run therefore learns from newer weeks each time, instead of repeating
    the same ones.
    """
    import datetime as dt
    from collections import namedtuple

    from google.cloud import bigquery
    out = namedtuple("Dates", ["until", "train_until", "evaluate_until"])
    if until != "latest":
        return out(until, train_until, evaluate_until)
    newest = list(bigquery.Client(project=project, location=location).query(
        f"SELECT MAX(snapshot_date) AS d FROM `{project}.gift_gold.lapse_entities`").result())[0].d
    ev = newest - dt.timedelta(weeks=10)
    tr = ev - dt.timedelta(weeks=8)
    print(f"latest labelled week {newest}: train before {tr}, evaluate {tr} to {ev}, test from {ev}")
    return out(newest.isoformat(), tr.isoformat(), ev.isoformat())


@dsl.component(base_image=BASE, packages_to_install=PACKAGES)
def check_contract(project: str, location: str, until: str) -> str:
    """Stops the run if the gold tables break their contract: empty, stale, too many gaps, or an odd lapse rate."""
    from google.cloud import bigquery
    client = bigquery.Client(project=project, location=location)
    row = list(client.query(f"""
      SELECT COUNT(*) AS rows_, MAX(snapshot_date) AS newest, AVG(CAST(lapsed AS INT64)) AS lapse_rate,
        COUNTIF(customer_id IS NULL) AS missing_ids
      FROM `{project}.gift_gold.lapse_entities` WHERE snapshot_date <= @until""",
        job_config=bigquery.QueryJobConfig(query_parameters=[
            bigquery.ScalarQueryParameter("until", "DATE", until)])).result())[0]
    gaps = list(client.query(f"""
      SELECT COUNTIF(days_since_last_order IS NULL) / COUNT(*) AS gap
      FROM `{project}.gift_gold.order_features`""").result())[0].gap
    problems = []
    if row.rows_ < 100_000:
        problems.append(f"only {row.rows_} training rows (expected at least 100000)")
    if row.missing_ids:
        problems.append(f"{row.missing_ids} rows without a customer_id")
    if not 0.05 <= row.lapse_rate <= 0.60:
        problems.append(f"lapse rate {row.lapse_rate:.3f} is outside 0.05 to 0.60")
    if gaps > 0.30:
        problems.append(f"days_since_last_order is empty in {gaps:.0%} of rows (limit 30%)")
    if problems:
        raise RuntimeError("DATA CONTRACT BROKEN: " + "; ".join(problems))
    return f"{row.rows_} rows up to {row.newest}, lapse rate {row.lapse_rate:.3f}"


@dsl.component(base_image=BASE, packages_to_install=PACKAGES)
def extract(project: str, location: str, sql: str, until: str, data: Output[Dataset]) -> int:
    """Reads the training rows from BigQuery, as known on each snapshot date, up to `until`."""
    import pandas as pd
    from google.cloud import bigquery
    client = bigquery.Client(project=project, location=location)
    job = client.query(sql.replace("{project}", project), job_config=bigquery.QueryJobConfig(
        query_parameters=[bigquery.ScalarQueryParameter("until", "DATE", until)]))
    df = job.to_dataframe()
    df["snapshot_date"] = pd.to_datetime(df["snapshot_date"])  # a plain date, readable without BigQuery libraries
    df.to_parquet(data.path)
    data.metadata.update({"rows": len(df), "until": until, "bigquery_job": job.job_id})
    return len(df)


@dsl.component(base_image=BASE, packages_to_install=PACKAGES)
def train(data: Input[Dataset], train_until: str, evaluate_until: str, max_depth: int, learning_rate: float,
          model: Output[Model], metrics: Output[Metrics]):
    """XGBoost on the training weeks, stopping early on the evaluation weeks."""
    import json
    import os

    import pandas as pd
    import xgboost as xgb
    from sklearn.metrics import roc_auc_score
    df = pd.read_parquet(data.path)
    df["snapshot_date"] = pd.to_datetime(df["snapshot_date"])
    x = pd.get_dummies(df.drop(columns=["customer_id", "snapshot_date", "lapsed"]), columns=["country", "loyalty_tier"],
                       dtype=float).astype(float)
    tr = df["snapshot_date"] < train_until
    ev = (df["snapshot_date"] >= train_until) & (df["snapshot_date"] < evaluate_until)
    clf = xgb.XGBClassifier(n_estimators=500, max_depth=max_depth, learning_rate=learning_rate, subsample=0.8,
                            early_stopping_rounds=20, eval_metric="auc", n_jobs=4, random_state=7)
    clf.fit(x[tr], df.loc[tr, "lapsed"], eval_set=[(x[ev], df.loc[ev, "lapsed"])], verbose=False)
    auc = roc_auc_score(df.loc[ev, "lapsed"], clf.predict_proba(x[ev])[:, 1])
    metrics.log_metric("evaluation_roc_auc", round(float(auc), 4))
    metrics.log_metric("trees", int(clf.best_iteration) + 1)
    metrics.log_metric("max_depth", max_depth)
    metrics.log_metric("learning_rate", learning_rate)
    os.makedirs(model.path, exist_ok=True)
    # The serving container sends each customer as a plain list of numbers, without names, so the saved model must
    # not expect names: they are dropped here, and columns.json keeps the order instead.
    booster = clf.get_booster()
    booster.feature_names = None
    booster.feature_types = None
    booster.save_model(os.path.join(model.path, "model.bst"))
    with open(os.path.join(model.path, "columns.json"), "w") as f:
        json.dump(list(x.columns), f)
    model.metadata.update({"framework": "xgboost", "train_until": train_until, "evaluate_until": evaluate_until})


@dsl.component(base_image=BASE, packages_to_install=PACKAGES)
def evaluate(data: Input[Dataset], model: Input[Model], evaluate_until: str, metrics: Output[Metrics]) -> float:
    """The final exam: the test weeks, never seen in training, overall and for each loyalty tier."""
    import json
    import os

    import pandas as pd
    import xgboost as xgb
    from sklearn.metrics import confusion_matrix, precision_score, recall_score, roc_auc_score
    df = pd.read_parquet(data.path)
    df["snapshot_date"] = pd.to_datetime(df["snapshot_date"])
    test = df[df["snapshot_date"] >= evaluate_until]
    cols = json.load(open(os.path.join(model.path, "columns.json")))
    x = pd.get_dummies(test.drop(columns=["customer_id", "snapshot_date", "lapsed"]), columns=["country", "loyalty_tier"],
                       dtype=float).reindex(columns=cols, fill_value=0.0).astype(float)
    booster = xgb.Booster()
    booster.load_model(os.path.join(model.path, "model.bst"))
    p = booster.predict(xgb.DMatrix(x.values))  # plain lists, exactly as the serving container will send them
    y = test["lapsed"].astype(int)
    auc = float(roc_auc_score(y, p))
    tn, fp, fn, tp = confusion_matrix(y, p >= 0.5).ravel()
    for k, v in (("test_roc_auc", round(auc, 4)), ("precision", round(float(precision_score(y, p >= 0.5)), 4)),
                 ("recall", round(float(recall_score(y, p >= 0.5)), 4)), ("test_rows", len(test)),
                 ("true_positives", int(tp)), ("false_positives", int(fp)), ("false_negatives", int(fn)),
                 ("true_negatives", int(tn))):
        metrics.log_metric(k, v)
    for tier, part in test.groupby("loyalty_tier"):
        metrics.log_metric(f"test_roc_auc_{tier}", round(float(roc_auc_score(part["lapsed"].astype(int),
                                                                              p[part.index.map(test.index.get_loc)])), 4))
    return auc


@dsl.component(base_image=BASE, packages_to_install=PACKAGES)
def gate(project: str, location: str, model_name: str, candidate_auc: float, min_auc: float, margin: float) -> str:
    """Passes only if the candidate clears the floor and is not worse than the champion by more than `margin`."""
    from google.cloud import aiplatform
    aiplatform.init(project=project, location=location)
    if candidate_auc < min_auc:
        print(f"GATE FAILED: test AUC {candidate_auc:.4f} is below the floor {min_auc}")
        return "fail"
    found = aiplatform.Model.list(filter=f'display_name="{model_name}"')
    if not found:
        print(f"GATE PASSED: AUC {candidate_auc:.4f}, no champion yet")
        return "pass"
    champion = aiplatform.Model(f"{found[0].resource_name}@champion") if found else None
    labels = champion.labels if champion else {}
    champ_auc = int(labels.get("test_auc_x10000", "0")) / 10000
    if candidate_auc + margin < champ_auc:
        print(f"GATE FAILED: AUC {candidate_auc:.4f} is worse than the champion's {champ_auc:.4f}")
        return "fail"
    print(f"GATE PASSED: AUC {candidate_auc:.4f}, champion {champ_auc:.4f}")
    return "pass"


@dsl.component(base_image=BASE, packages_to_install=PACKAGES)
def register(project: str, location: str, model_name: str, serving_image: str, candidate_auc: float,
             model: Input[Model], pipeline_job: str) -> str:
    """Adds the model to the Vertex AI Model Registry as a new version with the alias `candidate`."""
    from google.cloud import aiplatform
    aiplatform.init(project=project, location=location)
    found = aiplatform.Model.list(filter=f'display_name="{model_name}"')
    uploaded = aiplatform.Model.upload(
        display_name=model_name, parent_model=found[0].resource_name if found else None,
        is_default_version=not found, version_aliases=["candidate"],
        artifact_uri=model.uri, serving_container_image_uri=serving_image,
        labels={"test_auc_x10000": str(round(candidate_auc * 10000)), "trained_by": "gift-pipelines"},
        version_description=f"test AUC {candidate_auc:.4f}; pipeline run {pipeline_job}")
    print("registered", uploaded.resource_name, "version", uploaded.version_id)
    return f"{uploaded.resource_name}@{uploaded.version_id}"


@dsl.pipeline(name="gift-lapse-risk-full", description="Contract, extract, train, evaluate, gate, register")
def training_pipeline(project: str, location: str = "europe-west2", until: str = "2026-08-10",
                      train_until: str = "2026-04-06", evaluate_until: str = "2026-06-01",
                      max_depth: int = 6, learning_rate: float = 0.1, min_auc: float = 0.85, margin: float = 0.005):
    d = resolve_dates(project=project, location=location, until=until, train_until=train_until,
                      evaluate_until=evaluate_until).set_display_name("fix the dates").set_caching_options(False)
    until, train_until, evaluate_until = (d.outputs["until"], d.outputs["train_until"], d.outputs["evaluate_until"])
    # The contract and the gate read live state (today's data, today's champion), so they always run, even with --cache:
    # a cached gate would reuse a decision made against an earlier champion.
    c = check_contract(project=project, location=location, until=until).set_display_name("check the data contract")
    c.set_caching_options(False)
    rows = extract(project=project, location=location, sql=TRAINING_SQL, until=until).after(c)
    rows.set_display_name("extract from BigQuery")
    t = train(data=rows.outputs["data"], train_until=train_until, evaluate_until=evaluate_until,
              max_depth=max_depth, learning_rate=learning_rate)
    t.set_display_name("train XGBoost").set_cpu_limit("4").set_memory_limit("16G")
    e = evaluate(data=rows.outputs["data"], model=t.outputs["model"], evaluate_until=evaluate_until)
    e.set_display_name("evaluate on the test weeks")
    g = gate(project=project, location=location, model_name=MODEL_NAME, candidate_auc=e.outputs["Output"],
             min_auc=min_auc, margin=margin).set_display_name("compare with the champion").set_caching_options(False)
    with dsl.If(g.output == "pass", name="only-if-the-gate-passed"):
        register(project=project, location=location, model_name=MODEL_NAME, serving_image=SERVING_IMAGE,
                 candidate_auc=e.outputs["Output"], model=t.outputs["model"],
                 pipeline_job=dsl.PIPELINE_JOB_NAME_PLACEHOLDER).set_display_name("register the new version")


def main(a) -> int:
    out = Path(__file__).with_suffix(".json")
    compiler.Compiler().compile(training_pipeline, str(out))
    print("compiled", out.name)
    if not (a.run or a.schedule):
        return 0
    from google.cloud import aiplatform
    aiplatform.init(project=a.project, location=a.location)
    params = {"project": a.project, "location": a.location, "min_auc": a.min_auc, "margin": a.margin,
              "max_depth": a.max_depth, "learning_rate": a.learning_rate}
    if a.until:
        params["until"] = a.until
    job = aiplatform.PipelineJob(
        display_name="gift-lapse-risk-full", template_path=str(out),
        pipeline_root=f"gs://{a.project}-gift-vertex/pipelines", parameter_values=params, enable_caching=a.cache)
    sa = f"gift-pipelines@{a.project}.iam.gserviceaccount.com"
    if a.schedule and not a.until:
        params["until"] = "latest"  # a schedule must move forward: train on the newest labelled weeks each time
    if a.schedule:  # Chapter 22: run every week; what it registers waits for a person (deploy/promote_vertex.py)
        sched = job.create_schedule(display_name="gift-lapse-risk-weekly", cron=a.schedule, service_account=sa)
        print("schedule", sched.resource_name, "cron", a.schedule, "(UTC)")
        if a.pause:
            sched.pause()
            print("schedule paused (resume it in the console, or with schedule.resume())")
        return 0
    job.submit(service_account=sa, experiment="gift-lapse-risk")
    print("submitted:", job.resource_name)
    if a.wait:
        job.wait()
        print("state:", job.state.name)
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True)
    ap.add_argument("--location", default="europe-west2")
    ap.add_argument("--until", help='the newest snapshot date to train on, or "latest" (the schedule uses it)')
    ap.add_argument("--max-depth", type=int, default=6)
    ap.add_argument("--learning-rate", type=float, default=0.1)
    ap.add_argument("--min-auc", type=float, default=0.85)
    ap.add_argument("--margin", type=float, default=0.005, help="how much worse than the champion is still allowed")
    ap.add_argument("--schedule", help='run on a cron in UTC instead of once, e.g. "0 5 * * 1" (Mondays 05:00)')
    ap.add_argument("--pause", action="store_true", help="create the schedule paused")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--wait", action="store_true")
    ap.add_argument("--cache", action="store_true", help="reuse unchanged steps from earlier runs")
    sys.exit(main(ap.parse_args()))
