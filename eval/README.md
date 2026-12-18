# Quantization evaluation

Run these examples from `eval/` with Python 3.14 and uv. They use bundled
fixtures. Use Linux or WSL for matrix runs because the resume journal uses
POSIX file locks.

## Compare a quantized model with its control

```bash
input=tests/fixtures/multiblock_metrics.sample.json
uv run --frozen python scripts/import_experiment.py --input "$input"
uv run --frozen python scripts/compare_runs.py --input "$input"
uv run --frozen --extra plots python scripts/plot_reports.py --input "$input"
```

The importer accepts block measurements in `chain.per_block` or a routing
report with `pilot` and `summary`. It writes JSON and CSV under `reports/`.
Use [the multiblock fixture](tests/fixtures/multiblock_metrics.sample.json)
and [the routing fixture](tests/fixtures/route_preservation.sample.json) as
input examples. Supply `model_family` when known. Missing model information
and unreported metrics remain unset.

The comparison command reads raw JSON or a normalized import. It pairs
`fp16_control` with `expert_only` by block and reports treatment minus
control. All selected pairs must share a schema, model family, token count,
and seed. Declared experiment IDs and issues must agree across files.
The reports mark comparisons that include fixture data.
Set `--baseline-arm` and `--treatment-arm` for other names. The
control carries no quantized artifact metadata. Use `--no-plots` with the
plotting command to generate summaries without Matplotlib.

## Check an artifact

```bash
bash scripts/run_smoke_benchmark.sh configs/manifests/safetensors_hf.sample.json
```

The first argument can be a native model manifest, a JSON or YAML evaluation
manifest, or a [registration handoff](../docs/ARCHITECTURE.md#registration-and-handoffs).
Native manifests require `metadata.schema_version` equal to `1`. Evaluation
manifests use `manifest_version` equal to `"1.0.0"` by default.
The sample supplies a Hugging Face repository ID. No weights are downloaded.
Use relative local paths under the native manifest directory. For handoffs
with local artifacts, keep the original manifest under the registration root
or pass it directly. Hub-only handoffs need just the emitted copy.
A generated artifact marked successful or partial needs a local file. If
none of those files exists, the check fails even when the original source is
available. Planned outputs allow a source check. Binary outputs and formats
without a matching mock profile receive metadata checks only. For example,
the OLMoE GGUF control uses the FP16 mock profile. The 6-bit DeepSeek GGUF
has no matching profile, so the smoke check leaves perplexity unset.

Smoke verifies metadata and availability. For supported profiles the mock
adapter computes perplexity from token log probabilities over each document.
The CSV includes the execution kind and the provenance of that score. The evidence record marks hardware and inference
measurements unavailable or unsupported.

## Run a matrix

For comparisons, include the baseline profile (by default `fp16`) for
each model and dataset. You can also run a single profile. Without a
matching baseline, comparison metrics stay unset. Likelihood-only datasets
contribute perplexity and are excluded from mean accuracy. Generation-only
predictions without token likelihoods leave perplexity unset. Family summaries
list the execution kinds of completed cells in `execution_kinds`. JSON uses
an array and CSV uses a comma-separated field.

```bash
uv run --frozen python scripts/run_matrix.py --config configs/matrix.sample.json --output-dir reports/journal
uv run --frozen python scripts/run_matrix.py --config configs/matrix/corinth_canal.sample.toml --output-dir reports/classic
```

For Hugging Face datasets, install the locked clients with
`uv sync --frozen --extra hub` and keep `--extra hub` on `uv run` commands.
For example, use `uv run --frozen --extra hub python scripts/run_matrix.py --config "$config"`
with your Hub dataset config. The bundled examples work without this extra.
The named PIQA default uses the Parquet conversion of `ybisk/piqa` pinned in
the dataset catalog. An explicit revision takes precedence.
Named datasets can fall back to bundled samples when the Hub is unavailable.
Split expressions require matching Hub or cached rows.
Check `dataset_fallback` and `dataset_resolved_revision` in each cell report.
A failed online refresh that reuses cached Hub rows sets `dataset_stale`
independently of fixture fallback.

Use separate `--output-dir` paths for independent campaigns. For journal
runs set the seed and selected datasets in the config. Both runners use
config-relative dataset names and verify local contents on resume. Moving
a checkout preserves matching results for local files. Hub and fallback
inputs are reevaluated on resume because a branch can move or the selected
source can change. A missing per-cell report also triggers reevaluation.
If a saved run predates portable dataset identities, start in a new output
directory.

The classic runner loads each dataset once per run so baseline and quantized
cells score the same rows, even if the Hub becomes available midway through.
It also checks local files before and after each cell. If a file changes,
the runner stops without saving the affected cell as complete.
Restore the original data to resume, or use `--fresh` for changed data or
version 1 progress files that predate per-cell checks.

The larger JSON and TOML examples describe the same 21 mock cells across
six model families.

## Compatibility and tests

The evaluation tools originated in [Peira](https://github.com/rmems/peira/commit/767f68b)
under Apache-2.0 and run independently. The importer writes
`magere_eval.multiblock_metrics.v1` and `magere_eval.route_preservation.v1`.
Reimport raw measurements to regenerate normalized reports with these schema
identifiers. Existing matrix journals retain their schema identifiers.

```bash
uv run --frozen --extra plots ruff check .
uv run --frozen --extra plots pytest -q
```

To exercise the Rust producer and Python reader together, first build
`cargo build --locked --bin magere` at the repository root. Set
`MAGERE_EVAL_TEST_RUST=1` for pytest as CI does.
