"""
FRUITVISION AI - Portable Cross-Platform Application Launcher
Works identically on Windows, macOS, Linux, and containers without editing code.

Examples:
    python run_app.py
    python run_app.py --host 0.0.0.0 --port 8080
    python run_app.py --lazy-models
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import Config  # noqa: E402
from setup_folders import create_project_structure  # noqa: E402
from app import create_app  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch FRUITVISION AI Web Application")
    parser.add_argument("--host", default=Config.HOST, help="Bind host (default: 127.0.0.1 or FRUITVISION_HOST)")
    parser.add_argument("--port", type=int, default=Config.PORT, help="Bind port (default: 5000 or PORT)")
    parser.add_argument("--debug", action="store_true", help="Enable Flask debug mode")
    parser.add_argument(
        "--lazy-models",
        action="store_true",
        help="Start web server immediately and load AI models on first prediction",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    os.chdir(PROJECT_ROOT)
    create_project_structure(PROJECT_ROOT)

    print("=" * 60)
    print(f" {Config.APP_NAME} ({sys.platform}) -> http://{args.host}:{args.port}")
    print("=" * 60)
    application = create_app(init_predictor=not args.lazy_models)
    application.run(host=args.host, port=args.port, debug=args.debug)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
