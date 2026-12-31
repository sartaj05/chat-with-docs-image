from pathlib import Path


def test_staged_pipeline_has_build_canary_and_rollback_gates():
    workflow = Path(".github/workflows/staged-deployment.yml").read_text(encoding="utf-8")
    assert "name: Staged deployment and rollback gate" in workflow
    assert "verify-build:" in workflow
    assert "canary-smoke:" in workflow
    assert "production-rollback-gate:" in workflow
    assert "scripts.rollback_verification" in workflow
