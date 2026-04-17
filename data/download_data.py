from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import download_and_prepare_dataset


def main() -> None:
    download_and_prepare_dataset(PROJECT_ROOT / "data")


if __name__ == "__main__":
    main()
