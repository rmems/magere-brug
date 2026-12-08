# magere-brug

**Spiking Adaptive Activity Quantization (SAAQ) lab** for selected MoE/SNN experiments.

`magere-brug` owns the artifact registry, recipe system, experiment manifests, and evaluation tools for SAAQ quantization experiments. It is **not** a general model-training framework. For model training, see [`rmems/agoge-forger`](https://github.com/rmems/agoge-forger).

## Scope

Owns:
- Model artifact registry and manifests
- SAAQ quantization recipes
- Calibration dataset configuration
- Per-experiment run logs and handoff files
- Artifact smoke checks, quantization campaigns, and archived GOZ1/SAAQ evaluation reports
- CPU-only SNN pipeline components (`magere-corinth-core`) for SAAQ validation

Does not own:
- CUDA kernels for neuromorphic inference (see `myelin-accelerator`)
- General model-training code (see `rmems/agoge-forger`)
- Grok-family checkpoint analysis (see `xai-dissect`)

## Related repositories

- [`corinth-canal`](https://github.com/rmems/corinth-canal) — reference SAAQ implementation
- [`rmems/agoge-forger`](https://github.com/rmems/agoge-forger) — model-training forge
- [`xai-dissect`](https://github.com/rmems/xai-dissect) — static analysis of Grok-family checkpoints
- [`myelin-accelerator`](https://github.com/rmems/myelin-accelerator) — Blackwell-first CUDA kernels for neuromorphic inference
- [`peira`](https://github.com/rmems/peira) — post-training LLM evaluation harness

## Quick start

```bash
cargo build --workspace
cargo test --workspace
cargo run --bin magere -- recipe validate configs/recipes/register-gguf-example.json
cargo run --bin magere -- recipe apply configs/recipes/register-gguf-example.json --registry artifacts/registry.json
```

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the manifest format, recipe pipeline, and crate layout.

See [quantization evaluation](eval/README.md) for the artifact smoke, import, comparison, and matrix commands.
