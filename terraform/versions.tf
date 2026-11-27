# Terraform 1.5 or later (import blocks), the Google provider 8.x and, only if you turn it on, the GitHub provider.
terraform {
  required_version = ">= 1.5"

  required_providers {
    google = {
      source  = "hashicorp/google"
      version = "~> 8.0"
    }
    github = {
      source  = "integrations/github"
      version = "~> 6.0"
    }
  }

  # State is kept in a local file (terraform.tfstate, git-ignored). For a team, keep it in a bucket instead:
  # backend "gcs" {
  #   bucket = "<a bucket you create once, by hand>"
  #   prefix = "the-accountable-pipeline"
  # }
}

# Signs in with your application-default credentials (gcloud auth application-default login).
provider "google" {
  region = var.location
}

# Used only when manage_github = true. It reads a token from the GITHUB_TOKEN environment variable
# (for example: export GITHUB_TOKEN=$(gh auth token)). With manage_github = false it creates nothing.
provider "github" {
  owner = split("/", var.github_repository)[0]
}
