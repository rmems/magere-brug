"""Archives and rendering helpers shared by plot tests."""

import json
from pathlib import Path

from magere_eval.plot_reports import generate_reports

FIXTURES = Path(__file__).parent / "fixtures"
ROOT = Path(__file__).parents[1]
CONFIG = ROOT / "configs" / "plots.sample.json"


def archive(tmp_path, records):
    path = tmp_path / "archive.json"
    path.write_text(
        json.dumps({"schema_version": "peira.plot-evidence.v1", "records": records})
    )
    return path


def fixture_records():
    return json.loads((FIXTURES / "plot_evidence.sample.json").read_text())["records"]


def report(path, tmp_path, *, plots=False):
    written = generate_reports([path], tmp_path / "reports", CONFIG, plots=plots)
    return written, json.loads(written["json"].read_text())
