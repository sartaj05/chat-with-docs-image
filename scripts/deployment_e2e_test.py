"""Run a browser-based deployment flow against a Streamlit instance.

Install the optional browser dependency first::

    python -m pip install -r requirements-e2e.txt
    playwright install chromium

Usage::

    python -m scripts.deployment_e2e_test --url https://your-app.example.com \
        --username smoke-user --password "$E2E_PASSWORD"
"""

from __future__ import annotations

import argparse
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Dict

from scripts.deployment_smoke_test import run_smoke_test


def _check(status: str, message: str = "") -> Dict[str, str]:
    return {"status": status, "message": message}


def run_e2e_test(
    base_url: str,
    username: str,
    password: str,
    *,
    file_path: str = "",
    timeout_seconds: float = 30.0,
) -> Dict[str, Any]:
    """Run the six user-facing checks and return a machine-readable report."""
    base_url = base_url.rstrip("/")
    report: Dict[str, Any] = {
        "ready": False,
        "base_url": base_url,
        "checks": {},
    }
    preflight = run_smoke_test(base_url, timeout=min(timeout_seconds, 10.0))
    report["checks"]["health"] = _check(
        "passed" if preflight["ready"] else "failed",
        "Health and Streamlit root probes completed." if preflight["ready"] else str(preflight),
    )
    if not preflight["ready"]:
        for name in ("login", "upload", "search", "chat", "export", "logout"):
            report["checks"][name] = _check("blocked", "Deployment health probe failed.")
        return report
    if not username or not password:
        for name in ("login", "upload", "search", "chat", "export", "logout"):
            report["checks"][name] = _check("skipped", "Provide --username and --password or E2E_USERNAME/E2E_PASSWORD.")
        return report

    try:
        from playwright.sync_api import TimeoutError as PlaywrightTimeoutError
        from playwright.sync_api import sync_playwright
    except ImportError:
        for name in ("login", "upload", "search", "chat", "export", "logout"):
            report["checks"][name] = _check("skipped", "Install requirements-e2e.txt and the Chromium browser.")
        return report

    generated_file = None
    if file_path:
        upload_path = Path(file_path).resolve()
    else:
        generated_file = tempfile.NamedTemporaryFile(
            prefix="deployment-e2e-",
            suffix=".txt",
            delete=False,
            mode="w",
            encoding="utf-8",
        )
        generated_file.write("Deployment E2E document. It contains the searchable phrase smoke-test-eligibility.")
        generated_file.close()
        upload_path = Path(generated_file.name)

    browser = None
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            page = browser.new_page(accept_downloads=True)
            page.set_default_timeout(max(1000, int(timeout_seconds * 1000)))
            page.goto(base_url, wait_until="domcontentloaded")

            page.get_by_label("Username").fill(username)
            page.get_by_label("Password").fill(password)
            page.get_by_role("button", name=re.compile(r"^Sign in$", re.I)).click()
            page.get_by_text("Document Summary Assistant").wait_for()
            report["checks"]["login"] = _check("passed")

            page.locator("input[type=file]").first.set_input_files(str(upload_path))
            page.get_by_role("button", name=re.compile("Process Files Into Collection", re.I)).click()
            page.get_by_text("Hybrid search is ready").wait_for()
            report["checks"]["upload"] = _check("passed")

            question = page.get_by_label("Your question")
            question.fill("What phrase is included in the deployment document?")
            page.get_by_role("button", name=re.compile("Ask and Save to Chat", re.I)).click()
            page.get_by_text("Answer saved to chat history").wait_for()
            report["checks"]["search"] = _check("passed", "Hybrid retrieval returned a document answer.")
            report["checks"]["chat"] = _check("passed")

            with page.expect_download() as download_info:
                page.get_by_role("button", name=re.compile("Download Answer TXT", re.I)).click()
            download = download_info.value
            if not download.suggested_filename:
                raise RuntimeError("The answer export did not provide a filename.")
            report["checks"]["export"] = _check("passed", download.suggested_filename)

            page.get_by_role("button", name=re.compile("Log out", re.I)).click()
            page.get_by_label("Username").wait_for()
            report["checks"]["logout"] = _check("passed")
    except (PlaywrightTimeoutError, RuntimeError, OSError) as error:
        report["checks"].setdefault("browser", _check("failed", str(error)[:500]))
        for name in ("login", "upload", "search", "chat", "export", "logout"):
            report["checks"].setdefault(name, _check("failed", str(error)[:500]))
    finally:
        if browser is not None:
            browser.close()
        if generated_file:
            try:
                upload_path.unlink(missing_ok=True)
            except OSError:
                pass

    required_checks = ("login", "upload", "search", "chat", "export", "logout")
    report["ready"] = all(report["checks"].get(name, {}).get("status") == "passed" for name in required_checks)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=os.getenv("E2E_BASE_URL", ""), help="Deployed app base URL")
    parser.add_argument("--username", default=os.getenv("E2E_USERNAME", ""))
    parser.add_argument("--password", default=os.getenv("E2E_PASSWORD", ""))
    parser.add_argument("--file", default=os.getenv("E2E_UPLOAD_FILE", ""), help="Optional text fixture to upload")
    parser.add_argument("--timeout", type=float, default=float(os.getenv("E2E_TIMEOUT_SECONDS", "30")))
    args = parser.parse_args()
    if not args.url:
        parser.error("Provide --url or E2E_BASE_URL.")
    report = run_e2e_test(
        args.url,
        args.username,
        args.password,
        file_path=args.file,
        timeout_seconds=max(1.0, args.timeout),
    )
    print(json.dumps(report, indent=2))
    return 0 if report["ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
