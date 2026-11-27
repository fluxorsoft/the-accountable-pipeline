variable "test_project" {
  description = "The test project: holds the feature tables (gift_gold), trains models, and hosts the CI identities."
  type        = string
}

variable "prod_project" {
  description = "The prod project: holds the champion model, the weekly scoring and the approval records."
  type        = string
}

variable "location" {
  description = "The region for the buckets, the datasets and Vertex AI. Must match where gift_gold lives."
  type        = string
  default     = "europe-west2"
}

variable "github_repository" {
  description = "owner/name of the GitHub repository whose workflows may sign in. Only its tokens are accepted."
  type        = string
  default     = "fluxorsoft/the-accountable-pipeline"

  validation {
    condition     = length(split("/", var.github_repository)) == 2
    error_message = "Use owner/name, for example fluxorsoft/the-accountable-pipeline."
  }
}

variable "wif_pool_id" {
  description = "The Workload Identity pool ID. Keep the default: the pool exists already in the book's projects, and a deleted pool ID cannot be reused for 30 days."
  type        = string
  default     = "github-vertex-mlops"
}

variable "manage_github" {
  description = "true: also create the GitHub environments test and production and their variables (needs GITHUB_TOKEN with repository admin). false: set them yourself with gh (see the README)."
  type        = bool
  default     = false
}

variable "production_reviewer_ids" {
  description = "With manage_github = true: numeric GitHub user IDs who must approve every production job (gh api users/<login> --jq .id). Required reviewers need a public repository, or GitHub Team or Enterprise for a private one."
  type        = list(number)
  default     = []
}
