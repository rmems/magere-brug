# Quantization evaluation architecture

Magere-Brug keeps the identity of a model separate from the observations
recorded about it. The Rust CLI registers manifests. The Python tools check
artifacts, compare recorded measurements and run reproducible mock campaigns.

```text
source manifest + registration recipe
    └── magere recipe apply
        ├── registry.json
        ├── manifests/<id>.json
        └── handoff/<id>.json ──► artifact smoke ──► JSON + CSV

recorded experiment ──► import ──► compare by block ──► JSON + CSV + Markdown
                    └─► plot ──► summaries and optional figures

matrix config + dataset fixtures ──► mock runs ──► per-cell reports + progress
```

## Model manifests

The [model schema](../schemas/model_manifest.schema.json) defines the native
format. [Example manifests](../manifests/examples/) use placeholder local
paths and checksums. Replace them with the values for the artifact under
evaluation before registration.

| Field | Meaning |
| --- | --- |
| `metadata` | A stable manifest ID, creation time in RFC 3339 format and schema version. The evaluation reader supports version 1. |
| `model` | Model slug, name, family, active parameter count and architecture. An MoE model also needs its expert layout. |
| `source_artifact` | The source format and a local path or repository ID. Optional fields record the checksum, size, dtype and shards. |
| `generated_artifact` | An optional GGUF, ternary or binary output supplied by an external producer. Records status, path, version and lineage. |
| `quantization` | Method, bit width and optional calibration provenance. A planned configuration describes intent only. |
| `backend_compatibility` | Reported support for safetensors, GGUF or Myelin Accelerator. |
| `benchmark_linkage` | Optional pipeline ID, status and result location. |

The CLI accepts `gguf`, `safetensors`, `hf_repo` and `local_dir` sources.
The native quantization methods are `none`, `gguf`, `ternary` and `binary`.
The standalone Python evaluation format also supports AWQ and GPTQ fixtures.
Those profiles do not extend the Rust recipe schema.

A generated artifact may be planned, running, successful, failed or skipped.
Supply a path unless its status is `planned` or `skipped`. When a ternary
tensor summary lists all three counts, the FP16 and ternary counts must add
up to the total. Registration records the producer's declaration. Run a
separate checksum verification before relying on a file's identity.

```bash
cargo build --locked --bin magere
target/debug/magere validate manifests/examples/olmoe-1b-7b-instruct.json
target/debug/magere inspect manifests/examples/olmoe-1b-7b-instruct.json
target/debug/magere verify "$ARTIFACT_PATH" "$EXPECTED_SHA256"
```

## Registration and handoffs

A [recipe](../schemas/recipe.schema.json) points to a source manifest.
`register` records an existing artifact. `gguf_export` describes a future
conversion from safetensors, a local directory or a repository. The CLI can
validate and inspect this declaration but refuses to execute it.

The CLI embeds the recipe schema. Validation also resolves
`inputs.source_manifest` from the recipe directory up to its repository
root. Use a relative JSON file path without parent-directory segments.
If supplied, the source format, registration manifest ID and generated
format must agree with the referenced manifest. A registration recipe
cannot request calibration or disable registration.

Start with [the GGUF recipe](../configs/recipes/register-gguf-example.json).
The first two commands work with the example paths. For the last two,
place the GGUF at the path listed in the manifest, relative to
`manifests/examples/`. Use a relative artifact path for evaluation. A
safetensors source also requires an existing file at apply time.

```bash
recipe=configs/recipes/register-gguf-example.json
target/debug/magere recipe validate "$recipe"
target/debug/magere recipe inspect "$recipe"
target/debug/magere recipe apply "$recipe"
bash eval/scripts/run_smoke_benchmark.sh handoff/olmoe-1b-7b-instruct-v1.json
```

For the [local directory recipe](../configs/recipes/register-local-dir-example.json),
place the checkpoint directory at
`manifests/examples/models/grok/grok-1-checkpoint/`. The
[safetensors recipe](../configs/recipes/register-safetensors-example.json)
expects the two shards under `manifests/examples/models/redpajama/INCITE-7B-Chat/`.
The first shard is the registered file. Both examples leave ternary output
planned, so smoke checks the source only.

For registration alone, use `magere register <manifest> --registry <file>`.
Use `recipe apply` when the evaluation reader also needs a manifest copy
and handoff. The registry destination comes from `--registry`, then
`outputs.registry_path`, then `registry.json`. The output base is
`outputs.output_dir` when specified, otherwise the registry directory.

| Output | Contents |
| --- | --- |
| Registry | Model identity and artifact records updated under a file lock |
| `manifests/<manifest_id>.json` | Copy of the validated manifest |
| `handoff/<manifest_id>.json` | Recipe and model identity, original and emitted manifest paths, source details and benchmark linkage |

The current handoff schema is `magere-brug/quantization-eval-handoff/1`.
New recipes use `handoff.quantization_eval`. The CLI also reads the older
`handoff.combine_for_ai` spelling. Specify only one. The Python reader
accepts the earlier `magere-brug/combine-for-ai-handoff/1` schema as well.

Keep the handoff beside its matching manifest directory. The reader checks
that the referenced copy is the sibling with the same filename and that the
manifest ID and model slug match. New handoffs include `emitted_manifest_sha256`.
Evaluation verifies this digest against the exact bytes it parses, so an
interrupted registration cannot pair an earlier handoff with a changed
manifest. Older handoffs without a digest retain the identity checks.
For Hub-only handoffs, the emitted copy
contains the repository ID and the reader skips the original manifest.
If either a source or generated artifact has a local path, the source
manifest must exist under the registration root that contains both directories.
If it lives elsewhere or a legacy handoff omits its location, pass the original
manifest directly. Local paths must be relative to that manifest and stay
inside its directory.

## Evaluation and evidence

See [the evaluation guide](../eval/README.md) for runnable commands.

- **Artifact smoke** selects an existing generated file declared successful
  or partial. If such outputs are declared but none exists, the check fails.
  A source-only check accepts a local file, directory or repository ID as
  appropriate. A repository ID does not establish remote availability.
- **Experiment import** reads multiblock fidelity results or routing
  summaries. The importer records the source path and supplied model
  identity. It preserves zero observations and leaves missing fields unset.
- **Comparison** pairs the selected arms by block. It reports routing
  agreement, output cosine similarity, residual drift and expert load
  divergence where supplied. Each delta is treatment minus baseline.
- **Campaigns** combine models, quantization profiles and datasets. The
  classic runner stores progress by cell. The journal runner records
  attempts and supports resumption. Keep the seed, dataset contents and
  model revision with the report.
- **Telemetry** can accompany a report. The optional Corinth Canal reader
  accepts a run directory with `latent_telemetry.csv`, `summary.json`,
  `run_manifest.json` and `tick_telemetry.txt`. It averages available
  firing rates, membrane voltage changes and routing entropy. Missing files
  leave gaps in the report. Myelin Accelerator can supply kernel metrics.

The mock adapter exercises the reporting path without running model
weights. The smoke evidence record distinguishes mock perplexity from
unavailable inference and hardware measurements. Imported observations
retain the limitations of their original experiment.

## Workspace and fixtures

| Location | Responsibility |
| --- | --- |
| `crates/magere-cli` | Manifest and recipe validation, registry I/O, checksums and handoffs |
| `crates/magere-corinth-core` | CPU telemetry encoding, signed spike conversion, hidden activity and projection |
| `crates/magere-grok-process` | Tensor selection, precision policies and reference conversions |
| `eval/benchmarks` | Smoke checks, matrix execution and telemetry |
| `eval/src/magere_eval` | Manifest readers, evidence records, experiment import, comparisons and plots |
| `scripts/` | GGUF and safetensors inspection and manifest consistency checks |

The [model batches](../configs/models/) group local GGUF routing targets,
safetensors files and directory checkpoints. The [cloud stubs](../configs/models/cloud/)
are disabled examples. Keep credentials out of these files.

Run the metadata checks from the repository root.

```bash
for file in manifests/examples/*.json; do target/debug/magere validate "$file"; done
for file in configs/recipes/*.json; do target/debug/magere recipe validate "$file"; done
python3 scripts/validate_configs.py configs/models/*.json
for file in configs/models/cloud/*.json; do python3 scripts/validate_configs.py "$file"; done
python3 scripts/check_required_fields.py manifests/examples/*.json
python3 scripts/check_artifact_shape.py manifests/examples/*.json
```
