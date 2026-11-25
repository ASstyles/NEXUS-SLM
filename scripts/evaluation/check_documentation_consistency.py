"""Thin wrapper delegating artifact, hash, archive, and doc verification to `nexus.validate`."""

import sys
from pathlib import Path
from typing import List

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nexus.validate import validate_all


def check_all() -> List[str]:
    return validate_all()


def main() -> None:
    errs = check_all()
    if errs:
        print("DOCUMENTATION & ARTIFACT CONSISTENCY ERRORS:")
        for e in errs:
            print(f"  - {e}")
        sys.exit(1)
    print("PASS: All canonical artifacts, hashes, archives, manifests, and synced docs verified.")
    sys.exit(0)


if __name__ == "__main__":
    main()
