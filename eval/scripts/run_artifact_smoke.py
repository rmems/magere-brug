from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(REPO_ROOT))
sys.path.append(str(REPO_ROOT / "src"))

from benchmarks.artifact_smoke import run_artifact_smoke  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run artifact metadata smoke from a Magere-Brug manifest or recipe handoff."
    )
    parser.add_argument("--manifest", type=Path, required=True, help="Path to a JSON/YAML manifest or handoff.")
    parser.add_argument("--output-dir", type=Path, default=Path("reports"), help="Directory for JSON/CSV outputs.")
    parser.add_argument("--formats", default="json,csv", help="Comma-separated output formats (json,csv).")
    parser.add_argument("--dataset", type=Path, default=None, help="Optional dataset JSONL override.")
    parser.add_argument("--max-samples", type=int, default=2, help="Maximum dataset samples for the smoke run.")
    parser.add_argument("--seed", type=int, default=42, help="Seed for deterministic mock evaluation.")
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    formats = [value.strip() for value in args.formats.split(",") if value.strip()]
    if not formats or set(formats) - {"json", "csv"}:
        raise SystemExit("smoke formats must be json, csv or both")
    payload = run_artifact_smoke(
        manifest_path=args.manifest.absolute(),
        output_dir=args.output_dir,
        formats=formats,
        dataset_path=args.dataset.resolve() if args.dataset is not None else None,
        max_samples=args.max_samples,
        seed=args.seed,
    )
    print(payload["result"]["status"])
    if payload["result"]["status"] != "success":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
