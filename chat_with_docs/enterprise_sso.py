"""Enterprise SSO configuration validation for OIDC and SAML deployments."""

from __future__ import annotations

import os
from typing import Any, Dict


def enterprise_sso_status() -> Dict[str, Any]:
    enabled = os.getenv("ENTERPRISE_SSO_ENABLED", "false").strip().lower() in {"1", "true", "yes", "on"}
    provider = os.getenv("ENTERPRISE_SSO_PROVIDER", "oidc").strip().lower()
    required = {
        "oidc": ("OIDC_CLIENT_ID", "OIDC_CLIENT_SECRET", "OIDC_REDIRECT_URI"),
        "saml": ("ENTERPRISE_SSO_ENTITY_ID", "ENTERPRISE_SSO_METADATA_URL", "ENTERPRISE_SSO_CERTIFICATE"),
    }.get(provider, ())
    missing = [name for name in required if not os.getenv(name, "").strip()]
    return {
        "enabled": enabled,
        "provider": provider,
        "configured": enabled and not missing and provider in {"oidc", "saml"},
        "missing": missing,
        "assertion_validation": "delegated to the configured identity provider",
    }
