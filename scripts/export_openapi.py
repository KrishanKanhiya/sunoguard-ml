"""Export canonical FastAPI OpenAPI JSON schema for frontend TypeScript codegen."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ML_ROOT = Path(__file__).resolve().parents[1]
BACKEND_ROOT = ML_ROOT.parent / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from sunoguard_api.config import APISettings  # noqa: E402
from sunoguard_api.main import create_app  # noqa: E402


def main() -> None:
    out_path = BACKEND_ROOT / "openapi.json"
    app = create_app(APISettings())
    schema = app.openapi()
    out_path.write_text(json.dumps(schema, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote canonical OpenAPI schema to {out_path}")


if __name__ == "__main__":
    main()
