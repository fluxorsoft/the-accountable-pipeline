output "GCP_WIF_PROVIDER" {
  description = "The provider's full name, for google-github-actions/auth (both GitHub environments)."
  value       = google_iam_workload_identity_pool_provider.github.name
}

output "GCP_CI_SA" {
  description = "The service account the train workflow uses (GitHub environment test)."
  value       = google_service_account.ci.email
}

output "GCP_PROMOTE_SA" {
  description = "The service account the promote workflow uses (GitHub environment production)."
  value       = google_service_account.promote.email
}

output "GCP_TEST_PROJECT" {
  description = "The test project ID."
  value       = var.test_project
}

output "GCP_PROD_PROJECT" {
  description = "The prod project ID."
  value       = var.prod_project
}

output "test_bucket" {
  description = "Pipeline files, snapshots, model files and monitoring output in test."
  value       = "gs://${module.test.bucket}"
}

output "prod_bucket" {
  description = "Promoted model files, scoring pipeline files and monitoring output in prod."
  value       = "gs://${module.prod.bucket}"
}

output "pipelines_service_accounts" {
  description = "The account every pipeline, batch job, tuning job and endpoint runs as, in each project."
  value       = { test = module.test.pipelines_sa_email, prod = module.prod.pipelines_sa_email }
}

output "github_variables" {
  description = "The variables each GitHub environment needs."
  value       = local.github_variables
}

output "gh_commands" {
  description = "With manage_github = false: run these once (gh signed in, repository admin)."
  value = join("\n", concat(
    [for env in keys(local.github_variables) : "gh api -X PUT repos/${var.github_repository}/environments/${env}"],
    flatten([for env, values in local.github_variables : [
      for name, value in values : "gh variable set ${name} --env ${env} --body \"${value}\" --repo ${var.github_repository}"
    ]])
  ))
}
