use super::{
    DEFAULT_REGISTRY_PATH, Recipe,
    apply_emit::{
        emit_base_dir, emit_file_name, prepare_emit_tree, reject_registration_path_collisions,
        write_emitted_manifest, write_regular_file_under_base,
    },
    resolve::reference_is_manifest_path,
};
use crate::manifest::{GeneratedArtifact, Manifest};
use crate::registry::ArtifactRegistry;
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

struct RegisterSource {
    manifest: Manifest,
    path: PathBuf,
    bytes: Vec<u8>,
}

impl Recipe {
    pub(super) fn apply_register(
        &self,
        registry_override: Option<&Path>,
    ) -> Result<String, String> {
        let source = self.load_register_source()?;
        let registry_path = self.registry_destination(registry_override);
        // Pin the spelled registry's directory entry before taking the lock:
        // a symlinked directory must not switch targets while the lock is
        // held, or emission and the registry store would land in different
        // releases. The destination then resolves from that pinned entry, so
        // lock, load, collision checks, and store all name the same file.
        let registry_entry = crate::registry_io::entry_identity(&registry_path)?;
        let registry_dest = crate::registry_io::registry_identity(&registry_entry);
        let _lock = crate::registry_io::RegistryLock::acquire(&registry_dest)?;
        let registry = prepare_registry_update(&source.manifest, &source.path, &registry_dest)?;
        let (emitted_manifest, emitted_handoff) =
            self.emit_registered_artifacts(&source, &registry_entry, &registry_dest)?;
        crate::registry_io::store_registry(&registry, &registry_dest)?;
        Ok(format_register_report(
            self,
            &source.manifest,
            &source.path,
            &registry_path,
            &emitted_manifest,
            &emitted_handoff,
        ))
    }

    fn load_register_source(&self) -> Result<RegisterSource, String> {
        let reference = require_manifest_path_ref(self)?;
        require_registration_requested(self)?;
        let path = self.resolve_reference(reference).ok_or_else(|| {
            format!("inputs.source_manifest '{reference}' could not be resolved to a file on disk")
        })?;
        // Freeze directory aliases, retaining the name of a final file symlink.
        let path = crate::registry_io::canonicalize_parent(&path)
            .ok_or_else(|| format!("cannot resolve manifest directory for {}", path.display()))?;
        let source = read_validated_manifest(path)?;
        validate_local_source_artifact(&source)?;
        Ok(source)
    }

    fn registry_destination(&self, registry_override: Option<&Path>) -> PathBuf {
        match registry_override {
            Some(path) => path.to_path_buf(),
            None => self
                .outputs
                .as_ref()
                .and_then(|outputs| outputs.registry_path.as_deref())
                .map_or_else(|| PathBuf::from(DEFAULT_REGISTRY_PATH), PathBuf::from),
        }
    }

    fn emit_registered_artifacts(
        &self,
        source: &RegisterSource,
        registry_entry: &Path,
        registry_dest: &Path,
    ) -> Result<(PathBuf, PathBuf), String> {
        // The emit base derives from the pinned registry entry: a symlinked
        // registry still emits beside where the user pointed, not beside the
        // link's target, and a directory alias cannot move mid-apply.
        let base = prepare_emit_tree(&emit_base_dir(self, registry_entry))?;
        let manifests_dir = base.join("manifests");
        let handoff_dir = base.join("handoff");

        let file_name = emit_file_name(&source.manifest.metadata.manifest_id)?;
        let emitted_manifest = manifests_dir.join(&file_name);
        let emitted_handoff = handoff_dir.join(&file_name);
        reject_registration_path_collisions(
            &[registry_entry, registry_dest],
            &source.path,
            &emitted_manifest,
            &emitted_handoff,
        )?;
        write_emitted_manifest(&base, &source.path, &source.bytes, &emitted_manifest)?;

        let payload = eval_handoff_payload(self, source, &emitted_manifest);
        let serialized = serde_json::to_string_pretty(&payload)
            .map_err(|e| format!("failed to serialize quantization eval handoff: {e}"))?;
        write_regular_file_under_base(&base, &emitted_handoff, serialized.as_bytes(), "handoff")
            .map_err(|e| {
                format!(
                    "failed to write quantization eval handoff {}: {e}",
                    emitted_handoff.display()
                )
            })?;
        Ok((emitted_manifest, emitted_handoff))
    }
}

fn read_validated_manifest(path: PathBuf) -> Result<RegisterSource, String> {
    let bytes = std::fs::read(&path)
        .map_err(|e| format!("failed to load manifest {}: {e}", path.display()))?;
    let text = std::str::from_utf8(&bytes)
        .map_err(|e| format!("failed to load manifest {}: {e}", path.display()))?;
    let manifest = Manifest::from_json(text)
        .map_err(|e| format!("failed to load manifest {}: {e}", path.display()))?;
    manifest.validate()?;
    Ok(RegisterSource {
        manifest,
        path,
        bytes,
    })
}

fn validate_local_source_artifact(source: &RegisterSource) -> Result<(), String> {
    if !matches!(
        source.manifest.source_artifact.format.as_str(),
        "safetensors" | "gguf"
    ) {
        return Ok(());
    }

    let declared = Path::new(&source.manifest.source_artifact.path);
    let artifact_path = if declared.is_absolute() {
        declared.to_path_buf()
    } else {
        source
            .path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."))
            .join(declared)
    };
    if artifact_path.is_file() {
        Ok(())
    } else {
        Err(format!(
            "source_artifact.path '{}' for local format '{}' is not an existing file",
            artifact_path.display(),
            source.manifest.source_artifact.format
        ))
    }
}

fn require_manifest_path_ref(recipe: &Recipe) -> Result<&str, String> {
    let reference = recipe
        .source_manifest_ref()
        .ok_or_else(|| "register recipe requires inputs.source_manifest".to_string())?;
    if !reference_is_manifest_path(reference) {
        return Err(format!(
            "recipe '{}': inputs.source_manifest '{reference}' looks like a registry id; \
             `magere recipe apply` needs a manifest path (a *.json file)",
            recipe.recipe_id
        ));
    }
    Ok(reference)
}

fn require_registration_requested(recipe: &Recipe) -> Result<(), String> {
    let should_register = recipe
        .outputs
        .as_ref()
        .is_none_or(|outputs| recipe.registers_output(outputs));
    if should_register {
        Ok(())
    } else {
        Err(format!(
            "recipe '{}': outputs.register is false, so there is nothing to apply",
            recipe.recipe_id
        ))
    }
}

fn prepare_registry_update(
    manifest: &Manifest,
    manifest_path: &Path,
    registry_path: &Path,
) -> Result<ArtifactRegistry, String> {
    let mut registry = crate::registry_io::load_registry(registry_path)?;
    if let Some(owner) =
        registry.conflicting_manifest_owner(&manifest.metadata.manifest_id, &manifest.model.slug)
    {
        return Err(format!(
            "manifest_id '{}' is already registered to model slug '{}'; cannot assign it to '{}'",
            manifest.metadata.manifest_id, owner.slug, manifest.model.slug
        ));
    }
    registry.register_or_update(manifest, Some(manifest_path))?;
    Ok(registry)
}

fn eval_handoff_payload(
    recipe: &Recipe,
    source: &RegisterSource,
    emitted_manifest: &Path,
) -> Value {
    let manifest = &source.manifest;
    let status = benchmark_linkage_status(recipe, manifest);
    let mut payload = json!({
        "schema": "magere-brug/quantization-eval-handoff/1",
        "recipe_id": recipe.recipe_id,
        "manifest_ref": manifest.metadata.manifest_id,
        "model_slug": manifest.model.slug,
        "source_artifact": {
            "format": manifest.source_artifact.format,
            "path": manifest.source_artifact.path,
        },
        "emitted_manifest": emitted_manifest.display().to_string(),
        "emitted_manifest_sha256": crate::checksum::compute_bytes_sha256(&source.bytes),
        "source_manifest": source.path.display().to_string(),
        "benchmark_linkage": { "status": status },
    });
    if let Some(checksum) = source_checksum(manifest) {
        payload["source_artifact"]["checksum"] = Value::String(checksum);
    }
    if let Some(pipeline_id) = handoff_pipeline_id(recipe, manifest) {
        payload["benchmark_linkage"]["pipeline_id"] = Value::String(pipeline_id);
    }
    if let Some(kernel_types) = handoff_kernel_types(recipe, manifest) {
        payload["kernel_placeholders"] =
            Value::Array(kernel_types.into_iter().map(Value::String).collect());
    }
    payload
}

fn benchmark_linkage_status(recipe: &Recipe, manifest: &Manifest) -> String {
    if let Some(target) = recipe
        .handoff
        .as_ref()
        .and_then(|handoff| handoff.quantization_eval.as_ref())
    {
        return target.effective_status().to_string();
    }
    manifest
        .benchmark_linkage
        .as_ref()
        .and_then(|linkage| linkage.status.clone())
        .unwrap_or_else(|| "pending".to_string())
}

fn handoff_pipeline_id(recipe: &Recipe, manifest: &Manifest) -> Option<String> {
    recipe
        .handoff
        .as_ref()
        .and_then(|handoff| handoff.quantization_eval.as_ref())
        .and_then(|target| target.pipeline_id.clone())
        .or_else(|| {
            manifest
                .benchmark_linkage
                .as_ref()
                .and_then(|linkage| linkage.pipeline_id.clone())
        })
}

fn handoff_kernel_types(recipe: &Recipe, manifest: &Manifest) -> Option<Vec<String>> {
    recipe
        .handoff
        .as_ref()
        .and_then(|handoff| handoff.myelin_accelerator.as_ref())
        .and_then(|target| target.kernel_types.clone())
        .or_else(|| {
            manifest
                .backend_compatibility
                .as_ref()
                .and_then(|backends| backends.get("myelin_accelerator"))
                .and_then(|status| status.kernel_types.clone())
        })
}

fn source_checksum(manifest: &Manifest) -> Option<String> {
    manifest
        .source_artifact
        .checksum
        .as_ref()
        .and_then(|checksum| checksum.sha256.as_deref())
        .map(|sha256| format!("sha256:{sha256}"))
}

fn format_register_report(
    recipe: &Recipe,
    manifest: &Manifest,
    manifest_path: &Path,
    registry_path: &Path,
    emitted_manifest: &Path,
    emitted_handoff: &Path,
) -> String {
    let mut out = format!(
        "✓ Recipe '{}' ({}) applied\n  Manifest: {} ({})\n  Model: {} (slug: {}, family: {})\n  Source: {} {}\n",
        recipe.recipe_id,
        recipe.recipe_type,
        manifest_path.display(),
        manifest.metadata.manifest_id,
        manifest.model.name,
        manifest.model.slug,
        manifest.model.family,
        manifest.source_artifact.format,
        manifest.source_artifact.path
    );
    if let Some(generated) = &manifest.generated_artifact {
        append_generated_lines(&mut out, generated);
    }
    out.push_str(&format!(
        "  Registered to: {}\n  Emitted manifest: {}\n  quantization eval handoff: {}",
        registry_path.display(),
        emitted_manifest.display(),
        emitted_handoff.display()
    ));
    out
}

fn append_generated_lines(out: &mut String, generated: &GeneratedArtifact) {
    out.push_str(&format!(
        "  Generated artifact: {}{}{}\n",
        generated.format,
        generated
            .path
            .as_deref()
            .map(|path| format!(" {path}"))
            .unwrap_or_default(),
        generated
            .status
            .as_deref()
            .map(|status| format!(" (status: {status})"))
            .unwrap_or_default()
    ));
    if let Some(version) = generated.version {
        out.push_str(&format!("  Generated version: {version}\n"));
    }
    if let Some(sha256) = generated
        .checksum
        .as_ref()
        .and_then(|checksum| checksum.sha256.as_deref())
    {
        out.push_str(&format!("  Generated sha256: {sha256}\n"));
    }
    if let Some(lineage) = &generated.source_lineage {
        out.push_str(&format!(
            "  Generated lineage: {} <- {}\n",
            lineage.manifest_id.as_deref().unwrap_or("<unknown>"),
            lineage.path.as_deref().unwrap_or("<unknown>")
        ));
    }
}
