# One project's foundation, as deploy/setup_vertex.py creates it (Chapter 2):
#   - the APIs the book uses;
#   - the bucket <project>-gift-vertex, uniform access (no per-object permissions);
#   - the service account gift-pipelines, that every pipeline, batch job, tuning job and endpoint runs as;
#   - its roles, and nothing more: Vertex AI User, BigQuery Job User and Logs Writer on the project, act as itself,
#     Storage Object Admin on its own bucket, read on <features_project>.gift_gold, write on gift_ml;
#   - the dataset gift_ml (predictions, the weekly list, approvals, online calls).

locals {
  apis   = ["aiplatform.googleapis.com", "bigquery.googleapis.com", "storage.googleapis.com", "artifactregistry.googleapis.com"]
  member = "serviceAccount:${google_service_account.pipelines.email}"
}

resource "google_project_service" "api" {
  for_each = toset(local.apis)
  project  = var.project_id
  service  = each.value
  # Leaving an API on costs nothing, and turning one off can break other things in the project.
  disable_on_destroy = false
}

resource "google_storage_bucket" "gift" {
  project                     = var.project_id
  name                        = "${var.project_id}-gift-vertex"
  location                    = upper(var.location)
  uniform_bucket_level_access = true
  force_destroy               = false # terraform destroy refuses while the bucket holds files
  depends_on                  = [google_project_service.api]
}

resource "google_service_account" "pipelines" {
  project      = var.project_id
  account_id   = "gift-pipelines"
  display_name = "The book's pipelines"
}

resource "google_project_iam_member" "pipelines" {
  for_each = toset(["roles/aiplatform.user", "roles/bigquery.jobUser", "roles/logging.logWriter"])
  project  = var.project_id
  role     = each.value
  member   = local.member
}

# A pipeline starts its steps as the same account, so the account must be allowed to act as itself.
resource "google_service_account_iam_member" "acts_as_itself" {
  service_account_id = google_service_account.pipelines.name
  role               = "roles/iam.serviceAccountUser"
  member             = local.member
}

resource "google_storage_bucket_iam_member" "pipelines_objects" {
  bucket = google_storage_bucket.gift.name
  role   = "roles/storage.objectAdmin"
  member = local.member
}

resource "google_bigquery_dataset" "gift_ml" {
  project    = var.project_id
  dataset_id = "gift_ml"
  location   = var.location
  # What it holds: batch predictions, the weekly at-risk list, approval records and online calls.
  # Never delete the tables with the dataset: destroy refuses while it holds tables.
  delete_contents_on_destroy = false
  depends_on                 = [google_project_service.api]

  # gift_ml is shared with Book 1, whose labs (and their own Terraform) may give it a description. Terraform here
  # leaves the description alone, so the two never undo each other.
  lifecycle {
    ignore_changes = [description]
  }
}

# WRITER on gift_ml (the dataset role behind roles/bigquery.dataEditor).
resource "google_bigquery_dataset_iam_member" "writes_gift_ml" {
  project    = var.project_id
  dataset_id = google_bigquery_dataset.gift_ml.dataset_id
  role       = "roles/bigquery.dataEditor"
  member     = local.member
}

# READER on the feature tables (the dataset role behind roles/bigquery.dataViewer). gift_gold is built by the data
# foundation (Dataform or dbt), not by Terraform, and must exist before this is applied. In prod it is the test
# project's gift_gold.
resource "google_bigquery_dataset_iam_member" "reads_gift_gold" {
  project    = var.features_project
  dataset_id = "gift_gold"
  role       = "roles/bigquery.dataViewer"
  member     = local.member
}
