# Public launch checklist

Run every item in staging before opening the public URL.

- [ ] `python staging_validation.py` passes with PostgreSQL/pgvector, R2, Redis, Gemini, and OIDC configured.
- [ ] `python deployment_smoke_test.py --url <staging-url>` passes.
- [ ] `python r2_backup_restore_test.py` passes.
- [ ] `python queue_validation.py` passes with a live worker.
- [ ] `python load_test.py --url <staging-url>/_stcore/health --requests 1000 --workers 50` passes.
- [ ] `python rollback_verification.py --current-url <url> --rollback-url <previous-url>` passes.
- [ ] Auth0/OIDC sign-in, logout, session expiry, and denied access are manually verified.
- [ ] Two test users cannot read or modify each other's workspaces.
- [ ] Upload, OCR, indexing, search, chat, export, restore, and retry workflows are manually verified.
- [ ] Database and R2 backups have been restored successfully in staging.
- [ ] `ALLOW_DEGRADED_STARTUP=false` is set in production.
- [ ] Monitoring alerts are connected to the operator notification channel.
