output "api_url" {
  value = google_cloud_run_v2_service.api.uri
}

output "registry" {
  value = local.registry
}

output "bucket" {
  value = google_storage_bucket.store.name
}

output "fea_job" {
  value = google_cloud_run_v2_job.fea.id
}

output "api_service_account" {
  value = google_service_account.api.email
}
