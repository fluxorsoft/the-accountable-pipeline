# Optional (manage_github = true): the GitHub environments and their variables, the same as the last step of
# deploy/setup_github_ci.py. The values are names and IDs, not secrets: none of them grants access by itself.

locals {
  github_repo_name = split("/", var.github_repository)[1]
  github_variables = {
    test = {
      GCP_WIF_PROVIDER = google_iam_workload_identity_pool_provider.github.name
      GCP_CI_SA        = google_service_account.ci.email
      GCP_TEST_PROJECT = var.test_project
    }
    production = {
      GCP_WIF_PROVIDER = google_iam_workload_identity_pool_provider.github.name
      GCP_PROMOTE_SA   = google_service_account.promote.email
      GCP_TEST_PROJECT = var.test_project
      GCP_PROD_PROJECT = var.prod_project
    }
  }
  # Keys are known when Terraform plans ("test/GCP_CI_SA"); only the values wait for the resources above.
  github_variable_names = {
    test       = ["GCP_WIF_PROVIDER", "GCP_CI_SA", "GCP_TEST_PROJECT"]
    production = ["GCP_WIF_PROVIDER", "GCP_PROMOTE_SA", "GCP_TEST_PROJECT", "GCP_PROD_PROJECT"]
  }
  github_variable_keys = var.manage_github ? toset(flatten([
    for env, names in local.github_variable_names : [for name in names : "${env}/${name}"]
  ])) : toset([])
}

resource "github_repository_environment" "test" {
  count       = var.manage_github ? 1 : 0
  repository  = local.github_repo_name
  environment = "test"
}

resource "github_repository_environment" "production" {
  count       = var.manage_github ? 1 : 0
  repository  = local.github_repo_name
  environment = "production"

  dynamic "reviewers" {
    for_each = length(var.production_reviewer_ids) > 0 ? [1] : []
    content {
      users = var.production_reviewer_ids
    }
  }
}

resource "github_actions_environment_variable" "all" {
  for_each      = local.github_variable_keys
  repository    = local.github_repo_name
  environment   = split("/", each.key)[0]
  variable_name = split("/", each.key)[1]
  value         = local.github_variables[split("/", each.key)[0]][split("/", each.key)[1]]
  depends_on    = [github_repository_environment.test, github_repository_environment.production]
}
