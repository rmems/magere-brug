# magere-brug

Magere-Brug evaluates quantized model artifacts. Use it to register a model,
check that a declared artifact is available, and compare recorded routing
and residual metrics against a full-precision control.

The Rust CLI manages model manifests, checksums, registration and handoffs.
The [Python evaluation tools](eval/README.md) import observations, compare
experiments, run mock matrices and plot results. The bundled examples work
on a CPU without model weights.

## Try a comparison

With Python 3.14 and uv, run these commands from the repository root.

```bash
cd eval
uv run --frozen python scripts/compare_runs.py --input tests/fixtures/multiblock_metrics.sample.json
```

Open the Markdown report under `eval/reports/markdown/`. Each row pairs the
`fp16_control` and `expert_only` results for one block. Deltas are treatment
minus control. The fixture demonstrates the calculation. To evaluate your own
experiment, supply a report with measurements from both arms.

## Validate a model and a recipe

From the repository root, use stable Rust to check the example metadata.

```bash
cargo build --locked --bin magere
cargo run --locked --bin magere -- validate manifests/examples/olmoe-1b-7b-instruct.json
cargo run --locked --bin magere -- recipe validate configs/recipes/register-gguf-example.json
```

To register local files, set the paths in a copy of the manifest and point
the recipe at that copy. See [registration and handoffs](docs/ARCHITECTURE.md#registration-and-handoffs)
for the next steps.

## Interpreting results

Artifact checks inspect metadata and file availability. Smoke and matrix
runs use a mock adapter. Use independently measured results for claims about
model quality, memory use or speed. The importer and plotter preserve the
distinction between reported observations and simulated results.

[Peira](https://github.com/rmems/peira) handles post-training LLM evaluation.
Training and GPU kernel development live in
[Agoge Forger](https://github.com/rmems/agoge-forger) and
[Myelin Accelerator](https://github.com/rmems/myelin-accelerator).
