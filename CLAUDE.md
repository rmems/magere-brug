@AGENTS.md

# Claude-specific notes

See `AGENTS.md` for project scope and test commands, and
[the architecture guide](docs/ARCHITECTURE.md) for the CLI and schema contracts.

- Run Rust commands from the workspace root. Commit `Cargo.lock` updates with
  dependency changes. CI uses stable Rust with rustfmt and Clippy.
- `scripts/` and `eval/` have separate Python projects and lockfiles.
  Run the evaluation suite on Linux for POSIX file locking. Build the debug
  CLI before enabling the recipe handoff integration test.
- Keep the two schema files in sync with example manifests and recipes.
  Run the checks in `manifest-validate.yml` after changing either schema.
- `docs-check.yml` requires a README, the architecture guide and valid JSON
  schemas. Use generic paths such as `/models/...` in examples and placeholder
  credentials in cloud stubs.
- Keep local registries, handoffs, reports and agent state out of commits.
- Preserve the `Apache-2.0 OR MIT` SPDX headers on Rust sources in
  `magere-corinth-core` and `magere-grok-process`. The CLI and bridge
  sources have no SPDX header. Never run `cargo publish`.
