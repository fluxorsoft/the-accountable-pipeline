# The Accountable Pipeline: the lab repository

This is the code for the book *The Accountable Pipeline: MLOps on Vertex AI with Experiments, Approval-Gated
Releases and Monitored Serving*.

The book follows one model from a notebook on a laptop to a governed service in production. The model predicts which
customers of an online gift retailer are about to stop buying ("lapse"), so that a retention team can call or email
them in time. Along the way you build every control an organisation needs to trust a model: a data contract, recorded
experiments, an evaluation gate, a registry, a promotion that a named person approves, weekly batch scoring, an
online endpoint with an A/B test, drift monitoring, and CI/CD that holds no keys.

Everything here has been run for real. The outputs in `labs/*/*.out.txt` are what the commands printed, and this
README quotes them so you know what to expect.

The data is invented by `data/generate.py`: no record describes a real person or business.

## Contents

1. [What is in the repository](#what-is-in-the-repository)
2. [How the labs map to the book](#how-the-labs-map-to-the-book)
3. [Prerequisites](#prerequisites)
4. [The Python environment](#the-python-environment)
5. [The architecture: a test project and a prod project](#the-architecture-a-test-project-and-a-prod-project)
6. [Setting up the projects with Terraform](#setting-up-the-projects-with-terraform)
7. [Or: setting up the projects with the scripts](#or-setting-up-the-projects-with-the-scripts)
8. [The data foundation: Dataform or dbt](#the-data-foundation-dataform-or-dbt)
9. [The labs, in order](#the-labs-in-order)
10. [GitHub Actions](#github-actions)
11. [Costs, and how to keep them small](#costs-and-how-to-keep-them-small)
12. [Tearing it all down](#tearing-it-all-down)
13. [Troubleshooting](#troubleshooting)
14. [Security notes](#security-notes)

## What is in the repository

| Folder | What it holds |
|---|---|
| `data/` | `generate.py` invents two years of retailer data; `load_bronze.py` loads it into BigQuery (`gift_bronze`) |
| `dataform/` | The Dataform project that builds the silver and gold layers, including the feature tables in `gift_gold` |
| `dbt/` | The same silver and gold layers as a dbt Core project ([dbt/README.md](dbt/README.md)) |
| `pipelines/` | The three Vertex AI pipelines: `lapse_pipeline.py` (first pipeline), `training_pipeline.py` (the full one), `scoring_pipeline.py` (weekly batch scoring) |
| `training/` | `trial.py`, one hyperparameter tuning trial |
| `deploy/` | Setup scripts (`setup_vertex.py`, `setup_github_ci.py`, `deploy_dataform.py`), promotion (`promote_vertex.py`), the online endpoint (`endpoint.py`) and tuning (`tune.py`) |
| `labs/` | One folder per lab: the scripts that only a lab uses, and the real output of every lab command |
| `tools/` | Helpers: watch a pipeline run, print a failed job's logs, freeze a training snapshot, run SQL |
| `terraform/` | The same project setup as the scripts, as Terraform |
| `docs/diagrams/` | The diagrams in this README, as draw.io files and PNGs |
| `.github/workflows/` | `checks.yml`, `train.yml` and `promote.yml` |

## How the labs map to the book

Each lab folder is numbered after its chapter in the book, and the comments in the code use the same numbers. If your
edition numbers the chapters differently, go by the chapter title.

| Lab folder | What you do | Book chapter |
|---|---|---|
| `labs/ch01` | Train the model in a "notebook" on your laptop, and list what it did not do | 1. From notebook to production |
| `labs/ch04` | Set up the projects, then check what the pipelines' account can and cannot do | 4. Projects, identities and least privilege |
| `labs/ch08` | Build the training table and run the leakage test, on an honest and a leaky copy | 8. Features without leakage |
| `labs/ch09` | Your first pipeline: extract, train, evaluate | 9. Your first pipeline |
| `labs/ch10` | The full pipeline with a data contract; watch the contract stop a run | 10. Data contracts as a pipeline step (and 15, the registry) |
| `labs/ch11` | Compare runs in Vertex AI Experiments; freeze a snapshot | 11. Reproducible runs |
| `labs/ch12` | A hyperparameter tuning job, then train the tuned challenger | 12. Training at scale |
| `labs/ch13` | A weak model meets the gate, strict and with a margin | 13. Evaluation gates |
| `labs/ch14` | Explain the champion: TreeSHAP, and slices by country | 14. Explaining a model |
| `labs/ch16` | Promote a model from test to prod with an approval record | 16. Promotion between projects with an approval |
| `labs/ch17` | Score this week's customers with a batch job | 17. Batch prediction |
| `labs/ch19` | Deploy the champion to an online endpoint and call it | 19. Online endpoints |
| `labs/ch20` | Add a challenger with 10% of the traffic, compare, tear down | 20. Canaries and A/B tests |
| `labs/ch21` | Vertex AI Model Monitoring: this week, and a week with broken web tracking | 21. Monitoring drift and performance |
| `labs/ch22` | A weekly training schedule (paused) and the review a person does | 22. Retraining with a person in the loop |
| `labs/ch23` | CI/CD: checks on every pull request, keyless training and promotion | 23. CI/CD in GitHub |
| `labs/ch24` | Lineage from prod back to BigQuery; real cost from the billing export | 24. Lineage, cost and security |
| `labs/ch25` | Synthetic customers, with fidelity, usefulness and privacy checks | 25. Synthetic data for safe sharing |

The chapters without a lab (machine learning from zero, governance, networks, data quality, serving layers, and the
platform chapter) are reading chapters; the rest reuse what the labs above built.

## Prerequisites

| What | Version | Why |
|---|---|---|
| Two Google Cloud projects with billing | | One for test, one for prod. You need Owner on both, or enough to enable APIs, create service accounts and grant roles |
| Google Cloud CLI (`gcloud`) | any recent | To sign in (`gcloud auth application-default login`) |
| Python | 3.11 | The pipelines' containers and CI use 3.11. 3.12 works on your laptop for most labs |
| Terraform | 1.5 or later (tested with 1.8.4) | Optional: the scripts do the same setup |
| GitHub CLI (`gh`) | any recent | Optional: only for the GitHub Actions setup |
| Git | any | To clone the repository |

The region is `europe-west2` (London) throughout. Every command takes `--location` if you want another region, but
the bucket, the datasets and Vertex AI must all be in the same one.

Sign in once. Every script and Terraform use these application-default credentials:

```bash
gcloud auth login
gcloud auth application-default login
gcloud auth application-default set-quota-project <test-project>
```

In the commands below, replace `<test-project>` and `<prod-project>` with your project IDs. The book's own projects
were `pw-ebook` (test) and `pw-ebook-prod` (prod), so you will see those names in the lab outputs.

## The Python environment

```bash
git clone https://github.com/fluxorsoft/the-accountable-pipeline.git
cd the-accountable-pipeline
python -m venv .venv                      # or: uv venv -p 3.11 .venv
.venv/bin/pip install -r requirements.txt # Windows: .venv\Scripts\pip install -r requirements.txt
source .venv/bin/activate                 # Windows PowerShell: .venv\Scripts\Activate.ps1
```

`requirements.txt` pins every package. Two pins matter more than the others:

- **`protobuf==4.25.9`**. kfp 2.13, which writes and compiles the pipelines, needs protobuf below 5. If pip installs
  protobuf 5 or 6 (because something else asked for it), compiling fails with protobuf import errors. Keep the pin.
- **`xgboost==3.2.0`** is for Chapter 1 on your laptop only. The pipelines pin XGBoost 2.1 inside their own
  containers, so the saved model loads in Vertex AI's prebuilt XGBoost 2.1 serving container.

The pipeline steps do not use your virtual environment: each step installs its own pinned packages in its container
(`PACKAGES` at the top of each pipeline file).

## The architecture: a test project and a prod project

![Two projects: test builds and checks, prod serves](docs/diagrams/architecture.png)

- **Test** holds the data (bronze, silver and the feature tables in `gift_gold`), trains every model, keeps every
  run in Vertex AI Experiments, and registers candidates in its Model Registry. It is also where you try endpoints
  and where the CI identities live.
- **Prod** never trains. A model reaches prod only through promotion, which copies the model files into prod's own
  bucket and registers them as the `champion`, with who approved it and why. Prod scores customers every week and
  writes the list to `gift_ml`.
- **Prod reads test's features.** Prod's pipelines account may read `<test-project>.gift_gold` and nothing else in
  test, so there is one copy of the features, not two that can drift apart.

Each project has the same foundation:

| Resource | Name | What it is for |
|---|---|---|
| APIs | Vertex AI, BigQuery, Cloud Storage, Artifact Registry | What the labs use |
| Bucket | `gs://<project>-gift-vertex` (uniform access) | Pipeline files (`pipelines/`), snapshots, model files, tuning code (`staging/`), monitoring output (`monitoring/`) |
| Service account | `gift-pipelines@<project>.iam.gserviceaccount.com` | Every pipeline, batch job, tuning job and endpoint runs as it |
| Dataset | `gift_ml` | Predictions, the weekly at-risk list, approvals, online calls |

And what Terraform (or the scripts) gives each identity:

![What Terraform creates: who may do what](docs/diagrams/identities.png)

| Identity | Where | Roles |
|---|---|---|
| `gift-pipelines` | test and prod | Vertex AI User, BigQuery Job User, Logs Writer on its project; Service Account User on itself (a pipeline starts its steps as the same account); Storage Object Admin on its own bucket; reader on `<test-project>.gift_gold`; writer on its project's `gift_ml` |
| `gift-ci` | test | Vertex AI User on test; Service Account User on test's `gift-pipelines`; Storage Object Admin and Legacy Bucket Reader on the test bucket. Only GitHub jobs in the `test` environment may use it |
| `gift-promote` | test | Vertex AI User on test and on prod; Storage Object Viewer on the test bucket; BigQuery Job User on prod; Storage Object Admin on the prod bucket; writer on prod's `gift_ml`. Only GitHub jobs in the `production` environment may use it |

Notice what is missing: no Editor or Owner anywhere, no access to `gift_bronze` or `gift_silver`, no right to list
every bucket, and no service account key. Chapter 4's lab checks exactly this.

## Setting up the projects with Terraform

The `terraform/` folder creates exactly what `deploy/setup_vertex.py` (run for each project) and
`deploy/setup_github_ci.py` create:

```
terraform/
  versions.tf                 Terraform 1.5+, the google provider 8.x, the github provider (optional)
  variables.tf                test_project, prod_project, location, github_repository, ...
  main.tf                     the module called twice: test, and prod (reading test's gift_gold)
  ci.tf                       Workload Identity pool and provider, gift-ci, gift-promote (all in test)
  github.tf                   GitHub environments and variables, only when manage_github = true
  outputs.tf                  what the GitHub workflows need
  terraform.tfvars.example    copy to terraform.tfvars
  imports.tf.example          adopt resources the scripts already created
  modules/gift_project/       one project's foundation: APIs, bucket, gift-pipelines and its roles, gift_ml
```

**Before you start:** the feature tables must exist, because Terraform grants read on `<test-project>.gift_gold`.
Build them first ([the data foundation](#the-data-foundation-dataform-or-dbt)), or run Terraform twice: the first
apply fails only on that grant, and the second, after the data is built, completes it.

### Step by step

```bash
cd terraform
cp terraform.tfvars.example terraform.tfvars   # then edit: your two project IDs, and your fork if you forked
terraform init                                 # downloads the providers (once)
terraform fmt -check                           # the files are tidy
terraform validate                             # the configuration makes sense
terraform plan                                 # what it WOULD do; changes nothing
terraform apply                                # does it, after you type yes
```

On fresh projects the plan says `Plan: 47 to add, 0 to change, 0 to destroy.`: 14 things in each project's module
(4 APIs, the bucket, the account, 3 project roles, act-as-itself, the bucket grant, `gift_ml` and its two dataset
grants), plus 19 for CI in test (3 APIs, the pool, the provider, two accounts and their 12 grants).

When it finishes, Terraform prints the values the GitHub workflows need:

```bash
terraform output                 # GCP_WIF_PROVIDER, GCP_CI_SA, GCP_PROMOTE_SA, project IDs, bucket names
terraform output -raw gh_commands
```

New grants take a few minutes to reach every Google service. If the first lab right after `apply` says "permission
denied", wait five minutes and run it again ([IAM propagation delay](#iam-propagation-delay)).

### If the scripts already created everything

If you (or the book's projects) ran the setup scripts first, `terraform plan` wants to create 47 things that already
exist, and `apply` would fail with "already exists" errors. That is expected. Adopt them instead:

```bash
cp imports.tf.example imports.tf  # edit the project IDs and the test project's number if yours differ
terraform init
terraform plan -out tfplan        # should say: 47 to import, 0 to add, 0 to change, 0 to destroy
terraform apply tfplan            # applies exactly that plan: "47 imported, 0 added, 0 changed, 0 destroyed"
rm imports.tf tfplan              # the blocks have done their job
terraform plan                    # should say: No changes. Your infrastructure matches the configuration.
```

Read the plan before you apply it. Imports and `0 to change` are what you want. If it shows anything to destroy or
replace (`-/+`), or a change to an IAM policy, stop: something in your projects differs from the scripts' setup.
Every grant here is a `*_iam_member` resource, which adds one member to one role and never removes anyone else's.

This was run for real on the book's projects on 2026-11-27: `47 imported, 0 added, 0 changed, 0 destroyed`, then
`No changes`, then the train workflow signed in keylessly and submitted its pipeline as before (the record is in
[docs/live-test-2026-11-27.md](docs/live-test-2026-11-27.md)).

### The GitHub side

By default Terraform does not touch GitHub (`manage_github = false`). Either run the commands it prints:

```bash
terraform output -raw gh_commands   # gh api -X PUT .../environments/test, gh variable set ..., and so on
```

or let Terraform do it:

```bash
export GITHUB_TOKEN=$(gh auth token)     # a token with admin rights on the repository
terraform apply -var manage_github=true -var 'production_reviewer_ids=[12345678]'
```

`production_reviewer_ids` are numeric GitHub user IDs (`gh api users/<login> --jq .id`); see
[required reviewers](#required-reviewers).

### Keeping the state

Terraform remembers what it manages in `terraform.tfstate`, in the `terraform/` folder. It holds no keys or
passwords (nothing here creates a key), but it does list your project IDs, project number and account emails, so it
is git-ignored and lives only on your machine. So are `terraform.tfvars`, `imports.tf`, saved plans (`tfplan`) and
the `.terraform/` folder of downloaded providers. `.terraform.lock.hcl` IS committed: it pins the provider versions
that were tested.

- **Keep the file.** Every later `plan` compares the configuration with it. `terraform.tfstate.backup` is the
  version before the last apply.
- **If you lose it**, nothing in Google Cloud changes, but Terraform no longer knows it manages anything, and its
  next plan wants to create all 47 things again. Adopt them again with `imports.tf` (above).
- **One person at a time.** A local file has no lock: two people applying from two copies overwrite each other's
  state. For a team, keep it in a Cloud Storage bucket instead (with versioning on, so old states can be recovered):
  uncomment the `backend "gcs"` block in `versions.tf` and run `terraform init -migrate-state`. The bucket backend
  also locks the state while someone applies.
- **Destroy removes what was adopted too.** Once imported, the script-made resources belong to Terraform, and
  `terraform destroy` would delete them. If you only want Terraform to forget them, use `terraform state rm`.

## Or: setting up the projects with the scripts

The book's chapters use the scripts; they do exactly what Terraform does, and are safe to run again.

```bash
python deploy/setup_vertex.py --project <test-project>
python deploy/setup_vertex.py --project <prod-project> --features-project <test-project>
```

The second one is the prod project. Its real output (`labs/ch04/setup_prod.out.txt`):

```
APIs on: aiplatform, bigquery, storage, artifactregistry
service account gift-pipelines@pw-ebook-prod.iam.gserviceaccount.com
project: roles/aiplatform.user
project: roles/bigquery.jobUser
project: roles/logging.logWriter
it may act as itself (pipelines start their steps as the same account)
bucket gs://pw-ebook-prod-gift-vertex: object admin for the account
dataset pw-ebook.gift_gold: reader for the account
dataset pw-ebook-prod.gift_ml: writer for the account
note: new grants can take a few minutes to apply everywhere
```

The CI setup is in [GitHub Actions](#github-actions). Pick one way and stay with it: if you started with the
scripts and move to Terraform, use the import file above.

## The data foundation: Dataform or dbt

The pipelines read the feature tables in `<test-project>.gift_gold`, built from the invented data in `data/`.

```bash
python data/generate.py                                     # writes data/out/*.parquet (git-ignored)
python data/load_bronze.py --project <test-project>         # gift_bronze: four append-only tables
python deploy/deploy_dataform.py setup --project <test-project>
python deploy/deploy_dataform.py run --project <test-project>
python deploy/deploy_dataform.py status --project <test-project>
```

`setup` creates a Dataform repository (`gift-feature-tables`) with the code in `dataform/`, a service account
`dataform-gift` that can read `gift_bronze` and write `gift_silver`, `gift_gold` and `gift_assertions`, and two
schedules (silver every hour, gold on Mondays at 04:00). `run` builds everything now. This part is not in Terraform:
it belongs to the data team.

### With dbt instead

`dbt/` builds the same tables with dbt Core from your laptop ([dbt/README.md](dbt/README.md)). It writes to
`gift_dbt_silver` and `gift_dbt_gold`, so it never clashes with Dataform. To feed the pipelines from dbt instead of
Dataform, set the gold folder's `+schema` in `dbt/dbt_project.yml` to `gift_gold` (and do not run the Dataform gold
schedule as well).

### Scheduling dbt

dbt Core has no scheduler: it runs when you run it. The usual ways, none of which is built here:

- **cron** on a machine that is always on (simple, but that machine becomes something to look after);
- **a Cloud Run job started by Cloud Scheduler** (a container with dbt and this folder, run weekly as its own
  service account);
- **CI**: a scheduled GitHub Actions workflow (`on: schedule`) signing in with Workload Identity Federation;
- **an orchestrator** you already run (Cloud Composer, Airflow, Dagster);
- **dbt Cloud**, the paid service from dbt Labs.

## The labs, in order

Run every command from the repository root with the virtual environment active. Most labs take minutes; the
pipeline runs take 7 to 20 minutes. `tools/watch_pipeline.py <run name> --project <project>` prints a run's steps,
times and metrics when it finishes; that is what most of the outputs below are.

### Chapter 1: the notebook (`labs/ch01`)

The notebook reads a frozen training snapshot, so make it first (Chapter 11's tool), then train on your laptop:

```bash
python tools/snapshot.py --project <test-project>
python labs/ch01/notebook.py --project <test-project>
```

You should see a good score, then the list of what is missing, which the rest of the book adds:

```
433274 rows, 32 inputs; trained 110 trees on this laptop
test AUC 0.911 in 13 seconds

What this did not do:
  - check the data before training (a broken feed would train a broken model)
  - record which data, code, packages and settings made this score
  ...
```

### Chapter 4: what the pipelines' account can and cannot do (`labs/ch04`)

After the setup (Terraform or scripts), ask Google's Policy Troubleshooter about `gift-pipelines`. It reads
policies only, and never acts as the account:

```bash
python labs/ch04/what_it_cannot_do.py --project <test-project>
```

```
what gift-pipelines@pw-ebook.iam.gserviceaccount.com may do:
  read the feature tables (gift_gold)        allowed
  change the feature tables (gift_gold)      refused
  read raw customer changes (gift_bronze)    refused
  ...
  give itself more roles                     refused
  create other service accounts              refused
no surprises
```

### Chapter 8: the leakage test (`labs/ch08`)

After the data foundation is built, build the training table and test it; then do the same for the deliberately
leaky copy:

```bash
python tools/run_sql.py labs/ch08/training_table.sql --project <test-project>
python tools/run_sql.py labs/ch08/leakage_test.sql --project <test-project>
python tools/run_sql.py labs/ch08/leaky_training_table.sql --project <test-project>
python tools/run_sql.py labs/ch08/leakage_test_leaky.sql --project <test-project>
```

Expect 0 rows that disagree on the honest table, and thousands on the leaky one.

### Chapter 9: your first pipeline (`labs/ch09`)

```bash
python pipelines/lapse_pipeline.py --project <test-project> --run
python tools/watch_pipeline.py <run name printed above> --project <test-project>
```

```
run gift-lapse-risk-training: SUCCEEDED in 7.2 minutes
  extract                      SUCCEEDED    3.7 min
      bigquery_job ..., rows 433274, until 2026-08-10
  train                        SUCCEEDED    1.7 min
      evaluation_roc_auc 0.9113, trees 134
  evaluate                     SUCCEEDED    1.7 min
      ... precision 0.7492, recall 0.7231, test_roc_auc 0.911, test_rows 90733 ...
```

Each step is a small Python function that runs in its own container. Open the run in the console (Vertex AI,
Pipelines) to see the graph.

### Chapter 10: the full pipeline and its data contract (`labs/ch10`)

![The training pipeline](docs/diagrams/training-pipeline.png)

```bash
python pipelines/training_pipeline.py --project <test-project> --run --wait
```

```
run gift-lapse-risk-full: SUCCEEDED in 16.3 minutes
  check-contract               SUCCEEDED    2.4 min
  extract                      SUCCEEDED    4.9 min
  train                        SUCCEEDED    2.7 min
      evaluation_roc_auc 0.911, learning_rate 0.1, max_depth 6, trees 94
  evaluate                     SUCCEEDED    2.0 min
      ... test_roc_auc 0.9109, test_roc_auc_bronze 0.8756, test_roc_auc_gold 0.9204, test_roc_auc_silver 0.8598 ...
  gate                         SUCCEEDED    1.9 min
  register                     SUCCEEDED    2.2 min
```

The first model has no champion to beat, so it is registered as version 1 with the alias `candidate`. Now break the
contract on purpose by training on data up to a date when there was hardly any:

```bash
python pipelines/training_pipeline.py --project <test-project> --until 2025-02-03 --run --wait
```

```
run gift-lapse-risk-full: FAILED in 2.2 minutes
  check-contract               FAILED       2.2 min
RuntimeError: DATA CONTRACT BROKEN: only 4428 training rows (expected at least 100000)
```

Nothing after the contract ran. Add `--cache` to reuse unchanged steps from earlier runs: they show as `SKIPPED` and
cost nothing (`labs/ch10/full_run_v3.out.txt`).

### Chapter 11: reproducible runs (`labs/ch11`)

```bash
python labs/ch11/compare_runs.py --project <test-project>
python tools/snapshot.py --project <test-project>
```

Every run of the experiment `gift-lapse-risk`, side by side (after the labs of Chapters 12 and 13 there are more):

```
           run    state      until  depth  rate  margin  eval AUC  trees  test AUC
20261127132345 COMPLETE 2026-08-10    6.0  0.10   0.005    0.9110   94.0    0.9109
20261127134424 COMPLETE 2026-08-10    1.0  0.02   0.005    0.9060  500.0    0.9085
...
20261127154244   FAILED 2025-02-03    6.0  0.10   0.005       NaN    NaN       NaN
```

The snapshot run twice prints the same fingerprint, which proves the two runs read the same bytes:

```
433274 rows up to 2026-08-10 -> gs://pw-ebook-gift-vertex/snapshots/lapse_until_2026-08-10.parquet
fingerprint sha256 a5bcb7ec6e01caca, 9.0 MB
```

### Chapter 12: training at scale (`labs/ch12`)

A tuning job: eight trials, two at a time, each on one `n1-standard-4` machine:

```bash
python deploy/tune.py --project <test-project> \
    --data gs://<test-project>-gift-vertex/snapshots/lapse_until_2026-08-10.parquet
```

```
tuning job: SUCCEEDED, 8 trials in 36.9 minutes
  trial  7: AUC 0.9148  max_depth 10, learning_rate 0.020, min_child_weight 1.0, subsample 0.60
  trial  5: AUC 0.9139  max_depth 9, learning_rate 0.039, min_child_weight 1.2, subsample 0.71
  ...
  trial  2: AUC 0.9105  max_depth 6, learning_rate 0.137, min_child_weight 6.5, subsample 0.85
```

Then train the best settings through the pipeline, so the challenger goes through the contract and the gate too:

```bash
python pipelines/training_pipeline.py --project <test-project> --max-depth 10 --learning-rate 0.02 --cache --run --wait
```

Its evaluation AUC is higher (0.9145) but its test AUC is lower (0.9086): the tuning overfitted the evaluation weeks
a little. That is the chapter's lesson, and why the gate looks at the test weeks.

### Chapter 13: evaluation gates (`labs/ch13`)

A deliberately weak model (trees one question deep) against the champion, first with the default margin of 0.005,
then with no margin at all:

```bash
python pipelines/training_pipeline.py --project <test-project> --max-depth 1 --learning-rate 0.02 --cache --run --wait
python pipelines/training_pipeline.py --project <test-project> --max-depth 1 --learning-rate 0.02 --margin 0 --cache --run --wait
```

With the margin, its test AUC of 0.9085 is within 0.005 of the champion's 0.9109, so it is registered. With no
margin, the gate refuses: `condition-1`, the register branch, shows `NOT_TRIGGERED`, and nothing is registered. A margin is a business
decision: how much worse is still acceptable for a fresher model?

### Chapter 16: promotion with an approval (`labs/ch16`)

![Promotion](docs/diagrams/promotion.png)

```bash
python deploy/promote_vertex.py --test-project <test-project> --prod-project <prod-project> \
    --version 1 --approved-by "<your name and role>" --reason "<why>"
```

```
candidate gift-lapse-risk version 1 in pw-ebook: test AUC 0.9109
prod champion: none yet
copied 3 files to gs://pw-ebook-prod-gift-vertex/models/gift-lapse-risk/test-version-1
prod registry: version 1 is now champion
approval recorded in pw-ebook-prod.gift_ml.vertex_model_approvals
test registry: version 1 is champion too, so the gate compares with it
```

Run it again with a later version and it compares with prod's champion first (`labs/ch16/promote_again.out.txt`).
The approvals table is only ever added to: it is the record an auditor asks for. In CI the same script runs only
after a required reviewer approves ([GitHub Actions](#github-actions)).

### Chapter 17: weekly batch scoring (`labs/ch17`)

![Weekly batch scoring](docs/diagrams/weekly-scoring.png)

In the **prod** project, reading the features in test:

```bash
python pipelines/scoring_pipeline.py --project <prod-project> --features-project <test-project> --run --wait
```

```
run gift-weekly-at-risk: SUCCEEDED in 19.1 minutes
  prepare                      SUCCEEDED    1.5 min
  batch-predict                SUCCEEDED   16.1 min
  write-list                   SUCCEEDED    1.4 min
this week: call 1798 (average risk 0.823), email 928 (average risk 0.558)
```

The list is in `<prod-project>.gift_ml.weekly_at_risk_vertex`, one partition per week. To run it every Monday at
06:00 UTC, add `--schedule "0 6 * * 1"` instead of `--run`.

### Chapter 19: an online endpoint (`labs/ch19`)

An endpoint bills for every hour a model is deployed on it, used or not. Do Chapters 19 and 20 in one sitting and
tear down at the end.

```bash
python deploy/endpoint.py --project <test-project> deploy --version champion
python deploy/endpoint.py --project <test-project> call --customers 200
```

```
version 3 deployed to gift-lapse-online in 17.8 minutes, 100% of traffic
200 calls; latency median 45 ms, 95th percentile 103 ms (from this laptop, including the network)
answered by: v3 200
```

Every call is logged to `gift_ml.online_predictions`: which version answered, the risk, and how long it took.

### Chapter 20: an A/B test, and the teardown (`labs/ch20`)

```bash
python deploy/endpoint.py --project <test-project> split --version 4 --percent 10
python deploy/endpoint.py --project <test-project> call --customers 500
python deploy/endpoint.py --project <test-project> report
python deploy/endpoint.py --project <test-project> teardown
```

```
challenger version 4 deployed in 5.0 minutes
traffic: v4 10%, v3 90%
500 calls; latency median 47 ms, 95th percentile 82 ms (from this laptop, including the network)
answered by: v3 452, v4 48
v3: 652 calls, average risk 0.291, median 46 ms
v4: 48 calls, average risk 0.344, median 52 ms
...
gift-lapse-online: every model undeployed and the endpoint deleted; nothing is billed now
```

The teardown is part of the lab, not an option. Check in the console (Vertex AI, Online prediction) that no
endpoint is left.

### Chapter 21: monitoring drift (`labs/ch21`)

```bash
python labs/ch21/monitor.py --project <test-project>             # this week, as it really is
python labs/ch21/monitor.py --project <test-project> --broken    # as if the web tracking had broken
```

The first run creates a model monitor for the champion; each run starts a monitoring job that compares a week of
customers with the training weeks, and writes its results to `gs://<project>-gift-vertex/monitoring`.

```
using monitor gift-lapse-risk-monitor (champion version 3)
monitoring job 3912906796557139968 finished in 4.4 minutes
  DRIFT sessions_7d                1.000 (threshold 0.1, raw-feature-drift)
  DRIFT sessions_30d               1.000 (threshold 0.1, raw-feature-drift)
  ... (all six web features at 1.000)
  DRIFT tenure_days                0.387 (threshold 0.1, raw-feature-drift)
  DRIFT open_tickets               0.310 (threshold 0.1, raw-feature-drift)
  DRIFT loyalty_tier               0.256 (threshold 0.1, raw-feature-drift)
```

The normal week drifts on three features only (customers age, tickets and tiers change slowly). The broken week
also lights up all six web features at 1.000: the alarm you want before the scores go wrong.

### Chapter 22: retraining with a person in the loop (`labs/ch22`)

A weekly training schedule, created **paused** so it does not run (and bill) until you decide:

```bash
python pipelines/training_pipeline.py --project <test-project> --schedule "0 5 * * 1" --pause
python labs/ch22/review_candidate.py --project <test-project> --prod-project <prod-project>
```

```
schedule projects/.../schedules/5466353998883717120 cron 0 5 * * 1 (UTC)
schedule paused (resume it in the console, or with schedule.resume())

                  champion     candidate    change
version                  3             4
test AUC            0.9109        0.9086   -0.0023
gold                0.9204        0.9185   -0.0019
silver              0.8598        0.8575   -0.0023
bronze              0.8756        0.8699   -0.0057
...
If no, do nothing: the champion stays, and this report is your record of looking.
```

The schedule retrains, checks, gates and registers a candidate on its own. It never promotes: that is a person's
decision.

### Chapter 23: CI/CD (`labs/ch23`)

See [GitHub Actions](#github-actions). The real run (`labs/ch23/ci_runs.out.txt`):

```
checks on push to main: success in 21s (lint, compile three pipelines)
train (workflow_dispatch, environment test, Workload Identity Federation, no key):
  submitted: projects/.../pipelineJobs/gift-lapse-risk-full-20261127170515
pull request #1, a typo on purpose (untl instead of until): checks failed in 18s
  TypeError: extract() got an unexpected keyword argument "untl".
  closed without merging
```

## GitHub Actions

![CI/CD with Workload Identity Federation](docs/diagrams/cicd.png)

| Workflow | When | Environment and identity | What it does |
|---|---|---|---|
| `checks.yml` | Every pull request, and every push to `main` | None: no cloud access at all | `ruff check .`, then compiles all three pipelines. Free and fast |
| `train.yml` | By hand (Actions, train, Run workflow), or a merge to `main` that changes a training pipeline | `test`, signs in as `gift-ci` | Submits the training pipeline in test, as `gift-pipelines` |
| `promote.yml` | By hand, with a version and a reason | `production`, signs in as `gift-promote` | Runs `deploy/promote_vertex.py`; `--approved-by` is the person who started it, with the run ID |

**Workload Identity Federation** means no key is stored anywhere. GitHub gives each job a short-lived token that
says which repository and which environment it runs in. Google's Security Token Service checks it against the pool's
provider (which accepts only `fluxorsoft/the-accountable-pipeline`) and hands back a token for `gift-ci` or
`gift-promote`, valid for an hour. `gift-ci` accepts only the `test` environment, `gift-promote` only `production`, so
a pull request cannot promote anything.

### Setting it up

With Terraform: [the GitHub side](#the-github-side). With the script:

```bash
python deploy/setup_github_ci.py --test-project <test-project> --prod-project <prod-project> \
    --repo <owner>/<repository>
```

It needs `gh` signed in with admin rights on the repository. It creates the pool `github-vertex-mlops`, the provider,
both accounts and their roles, then the GitHub environments `test` and `production` with these variables (names and
IDs, not secrets):

| Environment | Variables |
|---|---|
| `test` | `GCP_WIF_PROVIDER`, `GCP_CI_SA`, `GCP_TEST_PROJECT` |
| `production` | `GCP_WIF_PROVIDER`, `GCP_PROMOTE_SA`, `GCP_TEST_PROJECT`, `GCP_PROD_PROJECT` |

If you forked the repository, use your fork's name: the provider refuses tokens from any other repository.

### Required reviewers

Promotion must wait for a named person. In the repository, open Settings, Environments, `production`, tick
**Required reviewers** and add one or more people. The promote job then pauses until one of them approves, and GitHub
records who and when.

Required reviewers are free on **public** repositories. On a **private** repository they need **GitHub
Enterprise**; on GitHub Free, Pro and Team a private repository cannot have required reviewers, so the promote job would
not wait for anyone. If that is your case, do not rely on CI for the approval: run `promote_vertex.py` by hand as the
approver, as in Chapter 16.

## Costs, and how to keep them small

Prices are list prices for London (`europe-west2`) at the time of writing, before any free tier or discount. Check
the Google Cloud pricing pages before you rely on them.

| What | How it bills | What the labs used |
|---|---|---|
| Vertex AI Pipelines | USD 0.03 per run, plus the machines each step runs on, by the second | About a dozen runs of 7 to 20 minutes |
| Custom training and tuning | Per machine-hour while the job runs | 8 tuning trials on `n1-standard-4`, about 37 minutes, 2 at a time |
| Batch prediction | Per machine-hour while the job runs (the machine exists only for the job) | One `n1-standard-2` for about 16 minutes a week |
| **Online endpoints** | **Per machine-hour for every hour a model is deployed, used or not** | One `n1-standard-2` replica is about GBP 0.09 an hour: about GBP 2 a day, GBP 65 a month if forgotten. The A/B test doubles it |
| Model Monitoring | Per GB of data analysed | Two jobs over one week of customers |
| BigQuery | Queries: per TiB scanned (the first 1 TiB a month is free); storage: per GiB a month (the first 10 GiB free) | A few GB in all |
| Cloud Storage | Per GB a month | Under 1 GB |
| Service accounts, IAM, Workload Identity Federation | Free | |
| GitHub Actions | Free on public repositories; private ones have free minutes each month | `checks.yml` takes about 20 seconds |

The whole book, run once, costs a few pounds, as long as the endpoint is torn down the same day. To keep it there:

- **Tear down endpoints** the moment Chapter 20 ends (`deploy/endpoint.py ... teardown`). An endpoint is the only
  thing here that bills while nothing is happening.
- **Leave schedules paused** (`--pause`) unless you want weekly runs. A paused schedule costs nothing.
- **Use `--cache`** when you rerun the training pipeline with only a setting changed: unchanged steps are reused.
- Do not raise `--trials` or `--parallel` on the tuning job unless you mean to.
- Set a **budget alert** on each project (Billing, Budgets and alerts) at, say, GBP 10.

## Tearing it all down

Undo it in this order:

1. **The endpoint**, if any: `python deploy/endpoint.py --project <test-project> teardown`.
2. **Schedules**: in the console, Vertex AI, Pipelines, Schedules, delete `gift-lapse-risk-weekly` and
   `gift-weekly-at-risk` (in each project). Dataform's schedules: delete the repository `gift-feature-tables` in
   Dataform, or keep it if other work still uses it.
3. **The model monitor**: Vertex AI, Monitoring, delete `gift-lapse-risk-monitor`.
4. **Models**: Vertex AI, Model Registry, delete `gift-lapse-risk` in each project (undeploy first if it is on an
   endpoint).
5. **Files and tables**: `gcloud storage rm -r gs://<project>-gift-vertex/**` and delete the tables in `gift_ml` (or
   the whole dataset in the console).
6. **The setup**: with Terraform, `terraform destroy` (it refuses to delete a bucket or dataset that still holds data:
   that is on purpose). With the scripts, delete the service accounts `gift-pipelines`, `gift-ci` and `gift-promote`,
   and the Workload Identity pool, in the console.

The quickest complete teardown is to **shut down both projects** (IAM and Admin, Settings, Shut down). Everything in
them stops billing at once, and you have 30 days to change your mind.

Notes on `terraform destroy`: APIs are left on (turning an API off can break other things in a project, and an API
that is on costs nothing). A deleted Workload Identity pool keeps its ID for 30 days, so a new pool with the same ID
fails until then; undelete it (`gcloud iam workload-identity-pools undelete github-vertex-mlops --location=global`)
or change `wif_pool_id`.

## Troubleshooting

These are the real problems met while building the labs.

### The `dbdate` error when writing or reading parquet

BigQuery's `DATE` columns arrive in pandas as the `dbdate` type (from the `db-dtypes` package). Written to parquet,
the file can only be read where `db-dtypes` is installed, so a later step or your laptop fails with an error that
names `dbdate`. The extract steps convert the column first:

```python
df["snapshot_date"] = pd.to_datetime(df["snapshot_date"])  # a plain date, readable without BigQuery libraries
```

Do the same for any date column you add.

### A step's output is empty or missing in the next step

A KFP component must write its output artifacts to **`data.path`** (or `model.path`, `metrics.path`): a local path
that Vertex AI uploads to the pipeline root when the step ends. Writing to `data.uri` yourself, or to a `gs://` path
of your own, means the next step finds nothing. A directory output (`model.path`) needs `os.makedirs(model.path,
exist_ok=True)` first.

### A batch job "succeeds" while every row failed

The first batch job in Chapter 17 finished with state `SUCCEEDED` and no usable predictions. Every row had
failed, and the failures went to an `errors_` table beside the (empty) `predictions_` table. The cause: the model was
saved with its feature names, while the prebuilt XGBoost container sends each customer as a plain list of numbers
with no names, so XGBoost refused every row.

The fixes, both in the code now:

- `train` drops the names before saving (`booster.feature_names = None`) and keeps the column order in
  `columns.json`; the scoring and endpoint code send the columns in that order.
- `batch_predict` counts the rows in `errors_` and fails the pipeline if more than 1% (or 10 rows) failed, printing
  the first error. Never trust a batch job's state alone.

### "key_field is not supported" with BigQuery output

A batch job's `instance_config.key_field` (to carry an ID through to the output) is not supported when the output is
BigQuery. You do not need it: with BigQuery input and output, the predictions table keeps the input row's columns,
so `customer_id` is there to join on. `included_fields` chooses which columns are sent to the model.

### "Permission denied" just after setup: IAM propagation delay

A new role can take a few minutes (occasionally up to seven) to reach every Google service. If a lab fails with a
permission error right after the setup, wait five minutes and run it again before changing anything. The setup
scripts print this reminder.

### "Permission iam.serviceAccounts.getAccessToken denied": impersonation needs Token Creator

To act as a service account yourself (for example `gcloud ... --impersonate-service-account=gift-pipelines@...`), you
need **Service Account Token Creator** on that account. Owner on the project is not enough. The labs avoid
impersonation on purpose: Chapter 4 asks the Policy Troubleshooter instead, which reads policies without borrowing
the account. If you do want to impersonate, grant yourself the role on that one account, not on the project.

### The Policy Troubleshooter asks for a quota project

With your own (user) credentials, some APIs, the Policy Troubleshooter and Cloud Logging among them, must be told
which project to bill the request to. Without one you get an error saying the API is not enabled, or that it requires
a quota project. `labs/ch04/what_it_cannot_do.py` and `tools/job_logs.py` set it in the code
(`creds.with_quota_project(project)`); for your own calls, run:

```bash
gcloud auth application-default set-quota-project <test-project>
```

### Other things worth knowing

- **Compiling fails with protobuf errors**: protobuf 5 or later got installed; `pip install protobuf==4.25.9`.
- **The CI train job fails checking the bucket**: the Vertex AI SDK reads the pipeline root bucket's metadata
  before submitting; that is why `gift-ci` has Legacy Bucket Reader on the test bucket.
- **A pipeline step failed and the console link is long**: `python tools/job_logs.py <job id> --project <project>`
  prints its error lines.
- **`terraform plan` wants to create things that exist**: you ran the scripts first; see
  [if the scripts already created everything](#if-the-scripts-already-created-everything).
- **Terraform fails with "x509: certificate signed by unknown authority"**: something on your network inspects TLS
  (a corporate proxy, or antivirus web protection). Point `SSL_CERT_FILE` at a bundle that includes its certificate.
  Some antivirus products also intercept Terraform's own local connection to its providers; then run Terraform
  somewhere else (WSL, Cloud Shell or CI).

## Security notes

- **No keys.** No service account key is created anywhere: you use your own sign-in, pipelines run as
  `gift-pipelines`, and CI uses Workload Identity Federation. Consider the organisation policy
  `iam.disableServiceAccountKeyCreation` to keep it that way.
- **Least privilege.** Each account has the few roles its job needs, mostly on single resources (one bucket, one
  dataset), not the project. `gift-pipelines` cannot read raw data, change features or give itself more rights.
- **Separation of duties.** The account that trains (`gift-ci`) cannot touch prod. The account that promotes
  (`gift-promote`) is usable only from the `production` environment, after a required reviewer approves, and every
  promotion is written to an append-only table with who and why.
- **Tokens from one repository only.** The provider's condition accepts only this repository; each account accepts
  only one environment. If you fork, change `github_repository`, or nothing will sign in.
- **GitHub variables are not secrets.** Provider names, account emails and project IDs grant nothing by themselves.
- **Uniform bucket access** is on, so the bucket's IAM is the only way in. The buckets are not public; to make sure
  they never can be, set the organisation policy `storage.publicAccessPrevention` (the setup leaves the bucket's own
  setting at "inherited").
- **Terraform state** can hold project details: it is git-ignored. Keep a team's state in a bucket only your platform
  team can read.
- **Endpoints are public addresses** protected by sign-in. Chapter 5 of the book covers private endpoints, VPC
  Service Controls and customer-managed keys; none of them is built here.
- **The data is invented**, so the labs are safe to share. With real customer data, read the governance chapters
  first.

## Licence

Apache License 2.0: see [LICENSE](LICENSE) and [NOTICE](NOTICE).
