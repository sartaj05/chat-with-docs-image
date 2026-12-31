from monitoring.uptime_monitor import run_uptime_monitor


def test_uptime_monitor_alerts_once_and_then_on_recovery(tmp_path):
    states = iter([
        {"healthy": False, "status_code": None, "error": "connection refused"},
        {"healthy": False, "status_code": None, "error": "connection refused"},
        {"healthy": True, "status_code": 200, "error": ""},
    ])
    alerts = []

    def probe(_url, _timeout):
        return next(states)

    def notifier(_url, payload, _timeout):
        alerts.append(payload["event"])
        return True

    state_path = tmp_path / "uptime.json"
    first = run_uptime_monitor("https://example.test/_stcore/health", str(state_path), webhook_url="https://hook.test", probe=probe, notifier=notifier)
    second = run_uptime_monitor("https://example.test/_stcore/health", str(state_path), webhook_url="https://hook.test", probe=probe, notifier=notifier)
    third = run_uptime_monitor("https://example.test/_stcore/health", str(state_path), webhook_url="https://hook.test", probe=probe, notifier=notifier)

    assert first["healthy"] is False
    assert first["alert_sent"] is True
    assert second["alert_sent"] is False
    assert third["recovered"] is True
    assert third["alert_sent"] is True
    assert alerts == ["uptime_down", "uptime_recovered"]
