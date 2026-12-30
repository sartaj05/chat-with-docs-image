# Public launch checklist

Run every item in staging before opening the public URL.

- [ ] `python -m scripts.staging_validation` passes with PostgreSQL/pgvector, R2, Redis, Gemini, and OIDC configured.
- [ ] `python -m scripts.deployment_smoke_test --url <staging-url>` passes.
- [ ] `python -m scripts.r2_backup_restore_test` passes.
- [ ] `python -m scripts.queue_validation` passes with a live worker.
- [ ] `python -m scripts.load_test --url <staging-url>/_stcore/health --requests 1000 --workers 50` passes.
- [ ] `python -m scripts.rollback_verification --current-url <url> --rollback-url <previous-url>` passes.
- [ ] Auth0/OIDC sign-in, logout, session expiry, and denied access are manually verified.
- [ ] Two test users cannot read or modify each other's workspaces.
- [ ] Upload, OCR, indexing, search, chat, export, restore, and retry workflows are manually verified.
- [ ] Database and R2 backups have been restored successfully in staging.
- [ ] `ALLOW_DEGRADED_STARTUP=false` is set in production.
- [ ] Monitoring alerts are connected to the operator notification channel.
