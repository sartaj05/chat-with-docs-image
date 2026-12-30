from scripts.deployment_e2e_test import run_e2e_test


def test_e2e_runner_blocks_browser_flow_when_deployment_health_fails():
    report = run_e2e_test(
        "http://127.0.0.1:1",
        "smoke-user",
        "smoke-password",
        timeout_seconds=0.1,
    )

    assert report["ready"] is False
    assert report["checks"]["health"]["status"] == "failed"
    assert report["checks"]["login"]["status"] == "blocked"
