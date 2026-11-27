# Chapter 23: what GitHub Actions needs to reach Google Cloud with no key stored anywhere. Everything here lives in
# the TEST project, as deploy/setup_github_ci.py creates it.

data "google_project" "test" {
  project_id = var.test_project
}

locals {
  ci_apis   = ["iam.googleapis.com", "iamcredentials.googleapis.com", "sts.googleapis.com"]
  pool_path = "projects/${data.google_project.test.number}/locations/global/workloadIdentityPools/${var.wif_pool_id}"
  principal = "principalSet://iam.googleapis.com/${local.pool_path}"
  ci        = "serviceAccount:${google_service_account.ci.email}"
  promote   = "serviceAccount:${google_service_account.promote.email}"
}

resource "google_project_service" "ci" {
  for_each           = toset(local.ci_apis)
  project            = var.test_project
  service            = each.value
  disable_on_destroy = false
}

# 1. The pool and the provider: GitHub proves which repository and environment a job runs in, and only tokens
#    from var.github_repository are accepted.
resource "google_iam_workload_identity_pool" "github" {
  project                   = var.test_project
  workload_identity_pool_id = var.wif_pool_id
  display_name              = "GitHub: vertex-mlops"
  depends_on                = [google_project_service.ci]
}

resource "google_iam_workload_identity_pool_provider" "github" {
  project                            = var.test_project
  workload_identity_pool_id          = google_iam_workload_identity_pool.github.workload_identity_pool_id
  workload_identity_pool_provider_id = "github"
  display_name                       = "GitHub Actions"
  attribute_mapping = {
    "google.subject"        = "assertion.sub"
    "attribute.repository"  = "assertion.repository"
    "attribute.environment" = "assertion.environment"
  }
  attribute_condition = "assertion.repository == '${var.github_repository}'"
  oidc {
    issuer_uri = "https://token.actions.githubusercontent.com"
  }
}

# 2. gift-ci: starts training pipelines in test, as gift-pipelines. Only jobs in the GitHub environment "test".
resource "google_service_account" "ci" {
  project      = var.test_project
  account_id   = "gift-ci"
  display_name = "GitHub Actions: submits training pipelines"
  depends_on   = [google_project_service.ci]
}

resource "google_project_iam_member" "ci_vertex_user" {
  project = var.test_project
  role    = "roles/aiplatform.user"
  member  = local.ci
}

resource "google_service_account_iam_member" "ci_acts_as_pipelines" {
  service_account_id = module.test.pipelines_sa_name
  role               = "roles/iam.serviceAccountUser"
  member             = local.ci
}

resource "google_storage_bucket_iam_member" "ci_test_bucket_objects" {
  bucket = module.test.bucket
  role   = "roles/storage.objectAdmin"
  member = local.ci
}

# The Vertex AI SDK checks that the pipeline root bucket exists before it submits; this role lets gift-ci read the
# bucket's metadata (storage.buckets.get) and list it, nothing more.
resource "google_storage_bucket_iam_member" "ci_test_bucket_metadata" {
  bucket = module.test.bucket
  role   = "roles/storage.legacyBucketReader"
  member = local.ci
}

resource "google_service_account_iam_member" "ci_wif_test_env" {
  service_account_id = google_service_account.ci.name
  role               = "roles/iam.workloadIdentityUser"
  member             = "${local.principal}/attribute.environment/test"
  depends_on         = [google_iam_workload_identity_pool.github]
}

# 3. gift-promote: reads test, writes prod. Only jobs in the GitHub environment "production".
resource "google_service_account" "promote" {
  project      = var.test_project
  account_id   = "gift-promote"
  display_name = "GitHub Actions: promotes reviewed models to prod"
  depends_on   = [google_project_service.ci]
}

resource "google_storage_bucket_iam_member" "promote_test_bucket_read" {
  bucket = module.test.bucket
  role   = "roles/storage.objectViewer"
  member = local.promote
}

# Moves the champion alias in the test registry, so the training gate compares with what prod uses.
resource "google_project_iam_member" "promote_test_vertex_user" {
  project = var.test_project
  role    = "roles/aiplatform.user"
  member  = local.promote
}

resource "google_project_iam_member" "promote_prod" {
  for_each = toset(["roles/aiplatform.user", "roles/bigquery.jobUser"])
  project  = var.prod_project
  role     = each.value
  member   = local.promote
}

resource "google_storage_bucket_iam_member" "promote_prod_bucket" {
  bucket = module.prod.bucket
  role   = "roles/storage.objectAdmin"
  member = local.promote
}

# WRITER on prod's gift_ml (BigQuery's dataset role for roles/bigquery.dataEditor): the approvals table.
resource "google_bigquery_dataset_iam_member" "promote_prod_gift_ml" {
  project    = var.prod_project
  dataset_id = module.prod.gift_ml_dataset_id
  role       = "roles/bigquery.dataEditor"
  member     = local.promote
}

resource "google_service_account_iam_member" "promote_wif_production_env" {
  service_account_id = google_service_account.promote.name
  role               = "roles/iam.workloadIdentityUser"
  member             = "${local.principal}/attribute.environment/production"
  depends_on         = [google_iam_workload_identity_pool.github]
}
