output "bucket" {
  description = "The bucket's name (without gs://)."
  value       = google_storage_bucket.gift.name
}

output "pipelines_sa_email" {
  description = "gift-pipelines' email address."
  value       = google_service_account.pipelines.email
}

output "pipelines_sa_name" {
  description = "gift-pipelines' full resource name, for IAM bindings on the account."
  value       = google_service_account.pipelines.name
}

output "gift_ml_dataset_id" {
  description = "The dataset ID of gift_ml."
  value       = google_bigquery_dataset.gift_ml.dataset_id
}
