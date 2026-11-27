variable "project_id" {
  description = "The project to set up."
  type        = string
}

variable "features_project" {
  description = "The project that holds the dataset gift_gold: the same project for test, the test project for prod."
  type        = string
}

variable "location" {
  description = "The region for the bucket and gift_ml."
  type        = string
  default     = "europe-west2"
}
