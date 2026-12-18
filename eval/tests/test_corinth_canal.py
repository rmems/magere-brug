from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from benchmarks.cli import parse_args
from benchmarks.corinth_canal import (
    LATENT_CSV_HEADER,
    classify_json_artifact,
    load_corinth_canal,
    parse_latent_telemetry_csv,
    parse_run_manifest,
    parse_summary,
    parse_tick_telemetry,
    try_load_corinth_canal,
)
from benchmarks.metrics import MetricsAccumulator, SnnMetricOverlay
from benchmarks.runner import run_benchmarks
from benchmarks.telemetry import (
    CorinthCanalArtifact,
    SystemSnapshot,
    TelemetrySnapshot,
    merge_upstream_artifacts,
)


FIXTURES = Path(__file__).resolve().parent / "fixtures"
RUN_DIR = FIXTURES / "corinth_canal"
CANONICAL_LATENT_CSV = "latent_telemetry.csv"


@pytest.mark.parametrize("formats", ["", "pdf", "json,pdf"])
def test_invalid_report_formats_fail_before_execution(formats: str) -> None:
    with pytest.raises(SystemExit) as error:
        parse_args(["--config", "unused", "--formats", formats])
    assert error.value.code == 2


def test_cli_relative_telemetry_preserves_identity(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(FIXTURES.parents[1])
    metadata = run_benchmarks(
        Path("configs/benchmark.sample.json"), tmp_path, ["json", "csv"],
        corinth_canal_dir=Path("tests/fixtures/corinth_canal"),
    )
    snapshot = tmp_path / "telemetry" / f"{metadata.run_id}.telemetry.json"
    with (tmp_path / "csv" / f"{metadata.run_id}.csv").open(newline="") as handle:
        row = next(csv.DictReader(handle))
    for payload in (json.loads(snapshot.read_bytes()), row):
        assert payload["telemetry_run_id"] == "snn-telemetry-001"
        assert payload["telemetry_source"] == "synthetic"


def test_boolean_telemetry_is_unavailable(tmp_path: Path) -> None:
    path = tmp_path / "legacy.json"
    path.write_text(json.dumps({"experiment_id": "toy", "routing_entropy": True, "firing_rate": False}))
    run = load_corinth_canal(path)
    assert run.routing_entropy is None and run.firing_rate is None


def test_snn_csv_header_matches_corinth_canal() -> None:
    csv_path = RUN_DIR / "latent_telemetry.csv"
    header = csv_path.read_text(encoding="utf-8").splitlines()[0]
    assert header == LATENT_CSV_HEADER


def test_parse_latent_telemetry_csv_activity() -> None:
    series = parse_latent_telemetry_csv(RUN_DIR / "latent_telemetry.csv")
    assert series.row_count == 4
    assert series.firing_rate_mean == pytest.approx(7.3875)
    assert series.membrane_dv_dt_mean == pytest.approx(0.4375)
    assert series.timestamps_ms == (1, 2, 3, 4)
    assert series.routing_entropy_mean == pytest.approx(0.8175)


def test_parse_latent_telemetry_csv_legacy_columns_only(tmp_path: Path) -> None:
    path = tmp_path / "latent_telemetry.csv"
    path.write_text(
        "timestamp_ms,avg_pop_firing_rate_hz,membrane_dv_dt,routing_entropy\n"
        "1,12.0,2.4,0.5\n",
        encoding="utf-8",
    )
    series = parse_latent_telemetry_csv(path)
    assert series.firing_rate_mean == pytest.approx(12.0)
    assert series.membrane_dv_dt_mean == pytest.approx(2.4)


def test_parse_summary_and_manifest() -> None:
    summary = parse_summary(RUN_DIR / "summary.json")
    manifest = parse_run_manifest(RUN_DIR / "run_manifest.json")
    assert classify_json_artifact(summary) == "summary"
    assert classify_json_artifact(manifest) == "manifest"
    assert summary["metrics"]["latent_rows"] == 4
    assert "latent_telemetry.csv" in manifest["generated_files"]


def test_parse_tick_telemetry() -> None:
    ticks = parse_tick_telemetry(RUN_DIR / "tick_telemetry.txt")
    assert ticks.tick_count == 4
    assert ticks.mean_elapsed_us == pytest.approx(42.5)
    assert ticks.last_best_walker == 3


def test_overflowing_summary_counts_use_observed_rows(tmp_path: Path) -> None:
    summary = json.loads((RUN_DIR / "summary.json").read_bytes())
    summary["metrics"].update(ticks_completed=1e999, latent_rows=1e999)
    (tmp_path / "summary.json").write_text(json.dumps(summary))
    for name in ("latent_telemetry.csv", "tick_telemetry.txt"):
        (tmp_path / name).write_bytes((RUN_DIR / name).read_bytes())
    run = load_corinth_canal(tmp_path)
    assert run.ticks_completed == run.latent_rows == 4


def test_load_run_directory() -> None:
    run = load_corinth_canal(RUN_DIR)
    assert run.experiment_id == "snn-telemetry-001"
    assert run.model_family == "Olmoe"
    assert run.model_slug == "olmoe_baseline"
    assert run.firing_rate == pytest.approx(7.3875)
    assert run.membrane_dv_dt == pytest.approx(0.4375)
    assert run.ticks_completed == 4
    assert run.latent_rows == 4
    assert run.skipped == ()
    assert run.spike_density is None
    assert run.event_rate is None


@pytest.mark.parametrize("name", ["summary.json", "run_manifest.json", "latent_telemetry.csv"])
def test_canonical_input_in_run_dir_pulls_siblings(name: str) -> None:
    run = load_corinth_canal(RUN_DIR / name)
    assert run.experiment_id == "snn-telemetry-001"
    assert run.telemetry_source == "synthetic"
    assert run.firing_rate == pytest.approx(7.3875)
    assert run.run_manifest is not None


def test_standalone_summary_is_classified_by_content(tmp_path: Path) -> None:
    source = FIXTURES / "corinth_canal.sample.json"
    path = tmp_path / "summary.json"
    path.write_bytes(source.read_bytes())
    assert load_corinth_canal(path).routing_entropy == load_corinth_canal(source).routing_entropy == 0.8175


def test_missing_path_is_skipped() -> None:
    assert try_load_corinth_canal(FIXTURES / "does-not-exist") is None
    assert CorinthCanalArtifact.try_from_path(FIXTURES / "does-not-exist") is None


def test_partial_run_directory_skips_missing_files(tmp_path: Path) -> None:
    (tmp_path / "summary.json").write_text(
        (RUN_DIR / "summary.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    run = load_corinth_canal(tmp_path)
    assert run.experiment_id == "snn-telemetry-001"
    assert run.firing_rate is None
    assert CANONICAL_LATENT_CSV in run.skipped
    assert "tick_telemetry.txt" in run.skipped
    assert "run_manifest.json" in run.skipped


def test_header_only_csv_has_zero_rows_while_missing_csv_is_unknown(tmp_path: Path) -> None:
    (tmp_path / "summary.json").write_text('{"run_id": "empty"}', encoding="utf-8")
    assert load_corinth_canal(tmp_path).latent_rows is None
    (tmp_path / CANONICAL_LATENT_CSV).write_text("timestamp_ms,routing_entropy\n", encoding="utf-8")
    run = load_corinth_canal(tmp_path)
    assert run.latent_rows == 0
    assert run.routing_entropy is None


def test_malformed_sibling_does_not_discard_csv(tmp_path: Path) -> None:
    (tmp_path / "latent_telemetry.csv").write_text(
        (RUN_DIR / "latent_telemetry.csv").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    (tmp_path / "summary.json").write_text("{not-json", encoding="utf-8")
    run = try_load_corinth_canal(tmp_path)
    assert run is not None
    assert run.firing_rate == pytest.approx(7.3875)
    assert "summary.json" in run.skipped


def test_unreadable_json_is_skipped(tmp_path: Path) -> None:
    bad = tmp_path / "broken.json"
    bad.write_text("{not-json", encoding="utf-8")
    assert try_load_corinth_canal(bad) is None


def test_metrics_accumulator_maps_snn_overlay() -> None:
    accumulator = MetricsAccumulator()
    accumulator.apply_snn(
        SnnMetricOverlay(
            firing_rate=7.3875,
            membrane_dv_dt=0.4375,
            spike_density=0.3078,
        )
    )
    summary = accumulator.summary(total_time_s=1.0, vram_gb=14.0)
    assert summary.accuracy is None
    assert summary.perplexity is None
    assert summary.routing_entropy is None
    assert summary.firing_rate == pytest.approx(7.3875)
    assert summary.membrane_dv_dt == pytest.approx(0.4375)
    assert summary.spike_density == pytest.approx(0.3078)


def test_artifact_to_overlay_and_merge() -> None:
    artifact = CorinthCanalArtifact.from_path(RUN_DIR)
    overlay = artifact.to_snn_overlay()
    assert overlay.firing_rate == pytest.approx(7.3875)

    telemetry = TelemetrySnapshot(
        system=SystemSnapshot(
            cpu_count_logical=4,
            cpu_count_physical=2,
            memory_total_gb=16.0,
            memory_available_gb=8.0,
            gpu_count=None,
            gpu_names=None,
            gpu_driver_version=None,
            cuda_version=None,
            platform="Linux",
            python_version="3.14.0",
        )
    )
    merged = merge_upstream_artifacts(telemetry, corinth=artifact)
    assert merged.routing is not None
    assert merged.routing.firing_rate == pytest.approx(7.3875)
    assert merged.routing.membrane_dv_dt == pytest.approx(0.4375)
    assert merged.model_family == "Olmoe"


def test_cli_corinth_canal_dir_flag() -> None:
    args = parse_args(
        [
            "--config",
            "configs/benchmark.sample.json",
            "--corinth-canal-dir",
            str(RUN_DIR),
        ]
    )
    assert args.corinth_canal_dir == Path(str(RUN_DIR))


def test_benchmark_merges_snn_into_json_and_csv(tmp_path: Path) -> None:
    dataset_path = tmp_path / "data.jsonl"
    dataset_path.write_text(
        json.dumps({"prompt": "hello", "reference": "world"}) + "\n",
        encoding="utf-8",
    )
    config_path = tmp_path / "benchmark.json"
    config = {
        "run_name": "snn-overlay",
        "seed": 1,
        "model": {"backend": "mock", "name": "toy-model", "revision": "local"},
        "quantization": ["fp16"],
        "datasets": [
            {
                "name": "smoke",
                "source": "jsonl",
                "path": str(dataset_path),
                "split": "validation",
                "max_samples": 1,
            }
        ],
        "telemetry": {"corinth_canal_dir": str(RUN_DIR)},
    }
    config_path.write_text(json.dumps(config), encoding="utf-8")
    output_dir = tmp_path / "reports"

    run_benchmarks(config_path, output_dir, ["json", "csv"], seed_override=7)

    json_files = list((output_dir / "json").glob("*.json"))
    csv_files = list((output_dir / "csv").glob("*.csv"))
    assert len(json_files) == 1
    report = json.loads(json_files[0].read_text(encoding="utf-8"))
    telemetry = report["run"]["telemetry"]
    assert telemetry["firing_rate"] == pytest.approx(7.3875)
    assert telemetry["membrane_dv_dt"] == pytest.approx(0.4375)
    row = report["results"][0]
    assert row["firing_rate"] == pytest.approx(7.3875)
    assert row["membrane_dv_dt"] == pytest.approx(0.4375)
    assert row["telemetry_firing_rate"] == pytest.approx(7.3875)
    assert row["telemetry_model_family"] == "Olmoe"
    assert row["routing_entropy"] == pytest.approx(0.8175)
    assert row["routing_entropy"] == row["telemetry_routing_entropy"]

    with csv_files[0].open("r", encoding="utf-8") as handle:
        csv_row = next(csv.DictReader(handle))
    assert float(csv_row["firing_rate"]) == pytest.approx(7.3875)


def test_benchmark_cli_dir_overrides_missing_config(tmp_path: Path) -> None:
    dataset_path = tmp_path / "data.jsonl"
    dataset_path.write_text(
        json.dumps({"prompt": "hello", "reference": "world"}) + "\n",
        encoding="utf-8",
    )
    config_path = tmp_path / "benchmark.json"
    config = {
        "run_name": "snn-cli",
        "seed": 1,
        "model": {"backend": "mock", "name": "toy-model", "revision": "local"},
        "quantization": ["fp16"],
        "datasets": [
            {
                "name": "smoke",
                "source": "jsonl",
                "path": str(dataset_path),
                "split": "validation",
                "max_samples": 1,
            }
        ],
    }
    config_path.write_text(json.dumps(config), encoding="utf-8")
    output_dir = tmp_path / "reports"
    run_benchmarks(
        config_path,
        output_dir,
        ["json"],
        seed_override=5,
        corinth_canal_dir=RUN_DIR,
    )
    report = json.loads(next((output_dir / "json").glob("*.json")).read_text(encoding="utf-8"))
    assert report["run"]["telemetry"]["firing_rate"] == pytest.approx(7.3875)
    assert report["results"][0]["firing_rate"] == pytest.approx(7.3875)


def test_missing_corinth_dir_does_not_break_benchmark(tmp_path: Path) -> None:
    dataset_path = tmp_path / "data.jsonl"
    dataset_path.write_text(
        json.dumps({"prompt": "hello", "reference": "world"}) + "\n",
        encoding="utf-8",
    )
    config_path = tmp_path / "benchmark.json"
    config = {
        "run_name": "snn-missing",
        "seed": 1,
        "model": {"backend": "mock", "name": "toy-model", "revision": "local"},
        "quantization": ["fp16"],
        "datasets": [
            {
                "name": "smoke",
                "source": "jsonl",
                "path": str(dataset_path),
                "split": "validation",
                "max_samples": 1,
            }
        ],
        "telemetry": {"corinth_canal_dir": str(tmp_path / "absent-run")},
    }
    config_path.write_text(json.dumps(config), encoding="utf-8")
    output_dir = tmp_path / "reports"
    run_benchmarks(config_path, output_dir, ["json"], seed_override=3)
    report = json.loads(next((output_dir / "json").glob("*.json")).read_text(encoding="utf-8"))
    assert report["run"]["telemetry"]["firing_rate"] is None
    assert report["results"][0]["firing_rate"] is None
    assert report["results"][0]["accuracy"] is not None
    assert report["results"][0]["routing_entropy"] is None


def test_header_only_csv_has_zero_rows(tmp_path: Path) -> None:
    path = tmp_path / "empty.csv"
    path.write_text(LATENT_CSV_HEADER + "\n", encoding="utf-8")
    series = parse_latent_telemetry_csv(path)
    assert series.row_count == 0


def test_non_finite_csv_cells_are_skipped(tmp_path: Path) -> None:
    path = tmp_path / "nan.csv"
    path.write_text(
        "timestamp_ms,avg_pop_firing_rate_hz,membrane_dv_dt,routing_entropy\n"
        "1,nan,0.1,0.2\n",
        encoding="utf-8",
    )
    series = parse_latent_telemetry_csv(path)
    assert series.row_count == 1
    assert series.firing_rate_mean is None
    assert series.membrane_dv_dt_mean == pytest.approx(0.1)


def test_invalid_tick_value_is_skipped(tmp_path: Path) -> None:
    path = tmp_path / "ticks.txt"
    path.write_text(
        "tick= best_walker=1 elapsed_us=2\n"
        "tick=3 best_walker=1 elapsed_us=4\n",
        encoding="utf-8",
    )
    ticks = parse_tick_telemetry(path)
    assert ticks.tick_count == 1
    assert ticks.mean_elapsed_us == pytest.approx(4.0)


def test_legacy_json_preserves_model_family(tmp_path: Path) -> None:
    path = tmp_path / "legacy.json"
    path.write_text(
        json.dumps(
            {
                "experiment_id": "x",
                "model_family": "Olmoe",
            }
        ),
        encoding="utf-8",
    )
    run = load_corinth_canal(path)
    assert run.model_family == "Olmoe"
