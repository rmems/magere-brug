from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))
sys.path.append(str(ROOT / "src"))

from benchmarks.cli import main  # noqa: E402


if __name__ == "__main__":
    main()
