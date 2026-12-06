"""Verify committed backend/openapi.json and generated TS client match FastAPI app.openapi()."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ML_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = ML_ROOT.parent
BACKEND_ROOT = PROJECT_ROOT / "backend"
FRONTEND_ROOT = PROJECT_ROOT / "frontend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from sunoguard_api.config import APISettings  # noqa: E402
from sunoguard_api.main import create_app  # noqa: E402


def main() -> int:
    openapi_path = BACKEND_ROOT / "openapi.json"
    generated_ts_path = FRONTEND_ROOT / "src" / "services" / "api" / "generated.ts"

    if not openapi_path.exists():
        print(f"ERROR: Missing {openapi_path}. Run `python scripts/export_openapi.py`.")
        return 1
    if not generated_ts_path.exists():
        print(f"ERROR: Missing {generated_ts_path}. Run `npm run gen:api`.")
        return 1

    live_schema = json.dumps(create_app(APISettings()).openapi(), indent=2, sort_keys=True) + "\n"
    committed_schema = openapi_path.read_text(encoding="utf-8").replace("\r\n", "\n")
    if live_schema != committed_schema:
        print("ERROR: backend/openapi.json is out of date with FastAPI app.openapi()!")
        return 1

    before_ts = generated_ts_path.read_text(encoding="utf-8").replace("\r\n", "\n")
    cmd = ["npm", "run", "gen:api"]
    proc = subprocess.run(cmd, cwd=FRONTEND_ROOT, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        print("ERROR: `npm run gen:api` failed:\n", proc.stdout, proc.stderr)
        return proc.returncode

    after_ts = generated_ts_path.read_text(encoding="utf-8").replace("\r\n", "\n")
    if before_ts != after_ts:
        generated_ts_path.write_text(before_ts, encoding="utf-8")
        print("ERROR: frontend/src/services/api/generated.ts differs from OpenAPI codegen!")
        return 1

    print("OK: OpenAPI schema and frontend generated TypeScript types match cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
