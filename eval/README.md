# Quantization evaluation

This Python project rehosts the quantization lanes from
[Peira's migration](https://github.com/rmems/peira/issues/72). It runs independently
of Peira. The source and fixtures moved from Peira commit
[`767f68b`](https://github.com/rmems/peira/commit/767f68b) under Apache-2.0.
Archived report and journal schema identifiers remain readable under their
original names. The Rust CLI still owns artifact production and registration.

| Lane | Implementation |
| --- | --- |
| Manifest ingestion | Python loader for native manifests, recipe handoffs, and legacy JSON/YAML eval manifests |
| GOZ1 and SAAQ | Python header smoke, experiment importer, control/treatment comparison, and Corinth-Canal telemetry reader |
| Matrix campaigns | Python campaign runner with existing progress and resumable journal modes |
| MoE/SNN report fields | Python CSV and JSON writers and headless plotting |

Run from `eval/` with Python 3.14 and uv. Use Linux for the matrix command,
whose journal requires POSIX file locking. The commands below use bundled fixtures and run
without model weights.

```bash
uv sync --frozen --extra plots
bash scripts/run_smoke_benchmark.sh configs/manifests/safetensors_hf.sample.json
uv run --frozen python scripts/run_matrix.py --config configs/matrix.sample.json
uv run --frozen python scripts/import_goz_experiment.py --input tests/fixtures/goz_multiblock_metrics.sample.json
uv run --frozen --extra plots python scripts/plot_reports.py --input tests/fixtures/goz_multiblock_metrics.sample.json
```

For journal runs, set the seed and selected datasets in the config. For classic
matrix runs, use `--fresh` once if the saved progress predates local dataset
fingerprinting, or whenever the dataset contents change.

To check a local artifact, pass a native Magere-Brug manifest or the handoff
file emitted by `magere recipe apply` as the first argument to
`scripts/run_smoke_benchmark.sh`. New recipes use `handoff.quantization_eval`.
Existing recipes using `handoff.combine_for_ai` and earlier handoff files with
the legacy schema identifier still load. Keep the emitted `handoff/` and
`manifests/` directories together. Handoffs with relative artifact paths
need the original manifest location recorded by the new emitter. Use the
original manifest directly when an older handoff cannot resolve a relative path.

GOZ1 smoke checks the pack header in the layout declared by the manifest.
Missing packs and invalid headers fail the check for successful builds. The check
does not inspect tensor payloads. Imported observations and
mock campaign results remain labeled with their provenance. Measured inference
and qualification are tracked in the Magere-Brug evaluation roadmap.

```bash
uv run --frozen --extra plots ruff check .
uv run --frozen --extra plots pytest -q
```

The CI job builds `magere` and sets `MAGERE_EVAL_TEST_BIN` to its absolute
path so the Python suite also exercises the actual recipe-to-smoke handoff.
