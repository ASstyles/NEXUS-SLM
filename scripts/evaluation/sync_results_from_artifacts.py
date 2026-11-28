"""Thin wrapper delegating documentation synchronization to `nexus.reports`."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nexus.reports import build_results_summary_block, generate_all_reports


def build_authoritative_summary_block() -> str:
    return build_results_summary_block()


if __name__ == "__main__":
    res = generate_all_reports()
    print("Synchronized canonical reports:", res["updated_files"])
