"""Chapter 12: a Vertex AI hyperparameter tuning job for the lapse model.

    python deploy/tune.py --project pw-test --data gs://pw-test-gift-vertex/snapshots/lapse_until_2026-08-10.parquet \
        [--trials 8 --parallel 2]

Packages training/trial.py, runs it in Google's prebuilt XGBoost 2.1 training container (no image to build), and
lets the tuning service pick the settings for each trial. Each trial is one n1-standard-4 machine for a few minutes.
Prints every trial, best first.
"""
import argparse
import sys
from pathlib import Path

from google.cloud import aiplatform
from google.cloud.aiplatform import hyperparameter_tuning as hpt

CONTAINER = "europe-docker.pkg.dev/vertex-ai/training/xgboost-cpu.2-1:latest"


def main(a) -> int:
    aiplatform.init(project=a.project, location=a.location, staging_bucket=f"gs://{a.project}-gift-vertex/staging")
    job = aiplatform.CustomJob.from_local_script(
        display_name="gift-lapse-trial", script_path=str(Path(__file__).parents[1] / "training" / "trial.py"),
        container_uri=CONTAINER, requirements=["cloudml-hypertune==0.1.0.dev6", "pandas==2.2.3", "pyarrow==18.1.0",
                                               "scikit-learn==1.6.1", "gcsfs==2024.12.0"],
        args=[f"--data={a.data}"], machine_type="n1-standard-4", replica_count=1)
    tuning = aiplatform.HyperparameterTuningJob(
        display_name="gift-lapse-tuning", custom_job=job,
        metric_spec={"evaluation_roc_auc": "maximize"},
        parameter_spec={
            "max_depth": hpt.IntegerParameterSpec(min=3, max=10, scale="linear"),
            "learning_rate": hpt.DoubleParameterSpec(min=0.02, max=0.3, scale="log"),
            "min_child_weight": hpt.DoubleParameterSpec(min=1, max=20, scale="log"),
            "subsample": hpt.DoubleParameterSpec(min=0.6, max=1.0, scale="linear"),
        },
        max_trial_count=a.trials, parallel_trial_count=a.parallel)
    tuning.run(service_account=f"gift-pipelines@{a.project}.iam.gserviceaccount.com", sync=True)
    trials = sorted((t for t in tuning.trials if t.final_measurement.metrics),
                    key=lambda t: -t.final_measurement.metrics[0].value)
    g = tuning.gca_resource
    print(f"tuning job: {g.state.name.replace('JOB_STATE_', '')}, {len(tuning.trials)} trials in "
          f"{(g.end_time - g.start_time).total_seconds() / 60:.1f} minutes")
    for t in trials:
        p = {x.parameter_id: x.value for x in t.parameters}
        print(f"  trial {t.id:>2}: AUC {t.final_measurement.metrics[0].value:.4f}  max_depth {int(p['max_depth'])}, "
              f"learning_rate {p['learning_rate']:.3f}, min_child_weight {p['min_child_weight']:.1f}, "
              f"subsample {p['subsample']:.2f}")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--location", default="europe-west2")
    ap.add_argument("--trials", type=int, default=8)
    ap.add_argument("--parallel", type=int, default=2)
    sys.exit(main(ap.parse_args()))
