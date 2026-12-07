"""Run every pytest function and unittest class; forward extra pytest arguments."""
import sys
from pathlib import Path

import pytest

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "src"))
if __name__ == "__main__":
    raise SystemExit(pytest.main([str(root / "tests"), *sys.argv[1:]]))
