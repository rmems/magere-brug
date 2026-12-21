# Agent guidance for magere-brug

## Project purpose

Magere-Brug evaluates quantized model artifacts. Keep evidence traceable to
the source manifest, experiment or fixture. Separate mock results, metadata
checks and imported observations from measured inference.

## Scope

- `crates/magere-cli` owns model manifests, the registry, registration recipes,
  checksum verification and handoffs to `eval/`.
- `eval/` owns artifact checks, experiment import and comparison, matrix runs,
  optional MoE/SNN telemetry and reporting.
- `crates/magere-corinth-core` processes CPU telemetry through an encoder,
  spiking layers and a projector. Preserve that abstraction.
- `crates/magere-grok-process` contains tensor selection and precision helpers.
- Keep schemas, examples, CLI validation and Python readers consistent.
  Leave unavailable metrics unset. A successful smoke run cannot establish
  inference quality or hardware performance.

Model training belongs in `rmems/agoge-forger`, GPU kernels in
`myelin-accelerator`, Grok checkpoint analysis in `xai-dissect` and
post-training LLM evaluation in `peira`. `corinth-canal` supplies optional
telemetry. Keep training loops out of the telemetry pipeline.

All changes go through PRs. Never push directly to `main`.

## Validation

Run from the repository root on Linux. Matrix journals use POSIX locks.

```bash
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo build --locked --bin magere
(cd scripts && uv run --frozen --extra dev pytest -q)
cd eval
uv run --frozen --extra plots ruff check .
MAGERE_EVAL_TEST_RUST=1 uv run --frozen --extra plots pytest -q
```

See [the architecture guide](docs/ARCHITECTURE.md) for manifest and recipe
checks and [the evaluation guide](eval/README.md) for smoke commands.
