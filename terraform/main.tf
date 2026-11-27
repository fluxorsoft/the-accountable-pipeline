# The two projects of the book. Each gets the same foundation (modules/gift_project): APIs, a bucket, the
# gift-pipelines service account and the gift_ml dataset. Both read the feature tables (gift_gold) in test:
# prod never keeps its own copy of the features.

module "test" {
  source           = "./modules/gift_project"
  project_id       = var.test_project
  features_project = var.test_project
  location         = var.location
}

module "prod" {
  source           = "./modules/gift_project"
  project_id       = var.prod_project
  features_project = var.test_project # the same as: setup_vertex.py --features-project <test project>
  location         = var.location
}
