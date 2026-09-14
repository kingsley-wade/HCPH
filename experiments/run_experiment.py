"""Common configuration dry-run and execution guard CLI."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from hcph_acda.config import ConfigError, ExecutionMode, config_summary, load_config


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate an HCPH/ACDA27 experiment configuration")
    parser.add_argument("config", type=Path)
    parser.add_argument("--dry-run", action="store_true", help="print the validated configuration summary")
    args = parser.parse_args()
    try:
        config = load_config(args.config)
    except ConfigError as exc:
        parser.error(str(exc))
    if config.mode is ExecutionMode.TRACK_A:
        parser.error("track_a is documentation-only; no experiment execution is permitted")
    print(json.dumps(config_summary(config), sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

