"""Start the web application against a real PostgreSQL server for the browser tests.

A throwaway PostgreSQL instance is started with the `pgserver` package. If that
package is not installed the tests fall back to SQLite and say so.
"""
import os
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PORT = int(os.environ.get("TEST_PORT", "5055"))
BASE = os.environ.get("BASE_URL", f"http://127.0.0.1:{PORT}")
SHOTS = ROOT / "tests" / "screenshots"


@pytest.fixture(scope="session")
def base_url():
    if os.environ.get("BASE_URL"):          # test an already deployed instance
        yield BASE
        return
    env = dict(os.environ, PORT=str(PORT))
    pg = None
    try:
        import pgserver
        pg = pgserver.get_server(tempfile.mkdtemp(prefix="pg_test_"), cleanup_mode="stop")
        env["DATABASE_URL"] = pg.get_uri()
    except Exception as exc:                 # pragma: no cover
        print("PostgreSQL not available, using SQLite:", exc)
        env["DATABASE_URL"] = ""
        db = ROOT / "app" / "local.db"
        if db.exists():
            db.unlink()
    proc = subprocess.Popen([sys.executable, "-m", "app.app"], cwd=ROOT, env=env)
    for _ in range(120):
        try:
            urllib.request.urlopen(BASE + "/api/health", timeout=2)
            break
        except Exception:
            time.sleep(0.5)
    else:
        proc.kill()
        raise RuntimeError("the application did not start")
    yield BASE
    proc.terminate()
    proc.wait(timeout=20)
    if pg is not None:
        pg.cleanup()


@pytest.fixture(scope="session")
def browser():
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        b = p.chromium.launch()
        yield b
        b.close()


@pytest.fixture()
def page(browser):
    SHOTS.mkdir(exist_ok=True)
    ctx = browser.new_context(viewport={"width": 1280, "height": 900})
    pg = ctx.new_page()
    pg.errors = []
    pg.on("pageerror", lambda e: pg.errors.append(str(e)))
    pg.on("response", lambda r: pg.errors.append(f"{r.status} {r.url}") if r.status >= 500 else None)
    yield pg
    assert not pg.errors, pg.errors
    ctx.close()
