//! Validate artifact registration and optional GGUF export recipes.

mod apply;
mod apply_emit;
pub(crate) mod resolve;
mod summary;
mod validate;

use clap::Subcommand;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::path::{Path, PathBuf};

/// Source of truth for the recipe shape, embedded so the CLI never depends on
/// the working directory to find `schemas/recipe.schema.json`.
const RECIPE_SCHEMA: &str = include_str!("../../../../schemas/recipe.schema.json");

/// Registry used when neither `--registry` nor `outputs.registry_path` is set.
const DEFAULT_REGISTRY_PATH: &str = "registry.json";

const VALID_GENERATED_FORMATS: &[&str] = &["gguf", "ternary", "binary"];
const VALID_SOURCE_FORMATS: &[&str] = &["gguf", "safetensors", "hf_repo", "local_dir"];
/// Source formats that an optional GGUF export recipe may convert from.
/// Existing GGUF files skip this step and use `type: register`.
const EXPORTABLE_SOURCE_FORMATS: &[&str] = &["safetensors", "hf_repo", "local_dir"];

/// `magere recipe <...>` subcommands.
///
/// Kept in this module so `main.rs` only needs a single additive enum variant.
#[derive(Subcommand)]
pub enum RecipeCommands {
    /// Validate a recipe against the recipe JSON schema and its manifest references
    Validate {
        /// Path to recipe JSON file
        #[arg(value_name = "FILE")]
        path: PathBuf,
    },
    /// Inspect a recipe
    Inspect {
        /// Path to recipe JSON file
        #[arg(value_name = "FILE")]
        path: PathBuf,
    },
    /// Register an existing artifact and emit a quantization evaluation handoff.
    Apply {
        /// Path to recipe JSON file
        #[arg(value_name = "FILE")]
        path: PathBuf,

        /// Path to save registry (overrides `outputs.registry_path`)
        #[arg(short, long)]
        registry: Option<PathBuf>,
    },
}

/// Recipe kind. Mirrors the `type` enum in `schemas/recipe.schema.json`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RecipeType {
    /// Register an existing source artifact (GGUF, safetensors, HF repo, local dir).
    Register,
    /// Optional GGUF conversion from a safetensors/HF/local-dir source. Placeholder.
    GgufExport,
}

impl RecipeType {
    fn as_str(&self) -> &'static str {
        match self {
            RecipeType::Register => "register",
            RecipeType::GgufExport => "gguf_export",
        }
    }
}

impl std::fmt::Display for RecipeType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// A pipeline recipe.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Recipe {
    pub recipe_id: String,
    #[serde(rename = "type")]
    pub recipe_type: RecipeType,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub inputs: Option<RecipeInputs>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub outputs: Option<RecipeOutputs>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub calibration: Option<CalibrationConfig>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub handoff: Option<Handoff>,
    /// Path the recipe was loaded from. Never serialized; used to resolve
    /// relative manifest references without depending on the caller's cwd.
    #[serde(skip)]
    source_path: Option<PathBuf>,
    /// Original JSON document, retained so schema validation sees explicit
    /// `null` values that typed deserialization would otherwise drop.
    #[serde(skip)]
    source_json: Option<Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RecipeInputs {
    /// Manifest path (`*.json`, resolved and parsed). Registry ids are reserved.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source_manifest: Option<String>,
    /// Asserted `source_artifact.format` of the referenced manifest.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source_format: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RecipeOutputs {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub generated_format: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub manifest_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output_dir: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub artifact_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub checksum_algorithm: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub register: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub registry_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lineage: Option<RecipeLineage>,
}

/// Provenance recorded on an emitted artifact.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RecipeLineage {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parent_manifest_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parent_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub recipe_id: Option<String>,
}

/// Calibration config for export recipes that consume calibration data.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CalibrationConfig {
    pub dataset: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dataset_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub config_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sample_count: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
}

/// Forward-declared handoff placeholders. magere-brug never executes these.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Handoff {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub myelin_accelerator: Option<HandoffTarget>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub corinth_canal: Option<HandoffTarget>,
    #[serde(alias = "combine_for_ai", skip_serializing_if = "Option::is_none")]
    pub quantization_eval: Option<HandoffTarget>,
}

impl Handoff {
    /// Declared targets, in a stable order, paired with the owning repo name.
    fn targets(&self) -> Vec<(&'static str, &HandoffTarget)> {
        let mut targets = Vec::new();
        if let Some(target) = &self.myelin_accelerator {
            targets.push(("myelin_accelerator", target));
        }
        if let Some(target) = &self.corinth_canal {
            targets.push(("corinth_canal", target));
        }
        if let Some(target) = &self.quantization_eval {
            targets.push(("quantization_eval", target));
        }
        targets
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HandoffTarget {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub enabled: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub status: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kernel_types: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pipeline_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub notes: Option<String>,
}

impl HandoffTarget {
    pub(super) fn effective_enabled(&self) -> bool {
        self.enabled.unwrap_or(false)
    }

    pub(super) fn effective_status(&self) -> &str {
        match (self.effective_enabled(), self.status.as_deref()) {
            (false, Some("ready") | None) => "placeholder",
            (true, None) => "ready",
            (_, Some(status)) => status,
        }
    }
}

impl Recipe {
    /// Load a recipe from a JSON string. Relative references resolve against cwd.
    pub fn from_json(json: &str) -> Result<Self, serde_json::Error> {
        let value: Value = serde_json::from_str(json)?;
        let mut recipe: Self = serde_json::from_value(value.clone())?;
        recipe.source_json = Some(value);
        Ok(recipe)
    }

    /// Load a recipe from a file. Relative references resolve against the recipe
    /// file's directory and its ancestors up to the repository root.
    pub fn from_file<P: AsRef<Path>>(path: P) -> Result<Self, Box<dyn std::error::Error>> {
        let path = path.as_ref();
        let content = std::fs::read_to_string(path)?;
        let mut recipe = Self::from_json(&content)?;
        recipe.source_path = Some(path.to_path_buf());
        Ok(recipe)
    }

    /// Validate the recipe against `schemas/recipe.schema.json`, then apply the
    /// semantic checks the schema cannot express (manifest references resolve
    /// and parse, cross-field consistency). AWQ/GPTQ rejection is enforced by the
    /// schema itself: every string leaf is a `safe_string` (which pattern-bans them)
    /// or a closed enum, and unknown keys are refused by `additionalProperties: false`.
    pub fn validate(&self) -> Result<(), String> {
        let owned;
        let instance = if let Some(value) = &self.source_json {
            value
        } else {
            owned = serde_json::to_value(self)
                .map_err(|e| format!("failed to serialize recipe for validation: {e}"))?;
            &owned
        };

        validate::reject_explicit_nulls(instance, "")?;
        resolve::validate_against_schema(instance)?;
        self.validate_semantics()
    }

    /// Execute the recipe.
    ///
    /// `register` writes the source manifest into the artifact registry, copies
    /// the manifest, and emits a quantization evaluation handoff file.
    pub fn apply(&self, registry_override: Option<&Path>) -> Result<String, String> {
        self.validate()?;

        match self.recipe_type {
            RecipeType::Register => self.apply_register(registry_override),
            RecipeType::GgufExport => Err(format!(
                "recipe '{}': gguf_export is an optional conversion placeholder — \
                 existing GGUF artifacts should be registered without conversion \
                 (type: register). Conversion from safetensors/HF is not implemented here",
                self.recipe_id
            )),
        }
    }

    pub(crate) fn registers_output(&self, outputs: &RecipeOutputs) -> bool {
        outputs
            .register
            .unwrap_or(self.recipe_type == RecipeType::Register)
    }

    fn runner_owner(&self) -> &'static str {
        match self.recipe_type {
            RecipeType::Register => "magere recipe apply (implemented here)",
            RecipeType::GgufExport => {
                "optional GGUF conversion placeholder — register existing GGUF without conversion"
            }
        }
    }

    fn source_manifest_ref(&self) -> Option<&str> {
        self.inputs
            .as_ref()
            .and_then(|inputs| inputs.source_manifest.as_deref())
    }
}

/// Dispatch for `magere recipe <...>`.
pub fn run(command: RecipeCommands) -> Result<String, String> {
    match command {
        RecipeCommands::Validate { path } => validate_command(&path),
        RecipeCommands::Inspect { path } => inspect_command(&path),
        RecipeCommands::Apply { path, registry } => apply_command(&path, registry.as_deref()),
    }
}

fn validate_command(path: &Path) -> Result<String, String> {
    let recipe = Recipe::from_file(path).map_err(|e| format!("Failed to load recipe: {e}"))?;
    recipe.validate()?;
    let mut out = format!(
        "✓ Recipe '{}' is valid (type: {}, runner: {})",
        recipe.recipe_id,
        recipe.recipe_type,
        recipe.runner_owner()
    );
    for (label, resolved) in recipe.resolved_references() {
        out.push_str(&format!("\n  {label} -> {}", resolved.display()));
    }
    Ok(out)
}

fn inspect_command(path: &Path) -> Result<String, String> {
    let recipe = Recipe::from_file(path).map_err(|e| format!("Failed to load recipe: {e}"))?;
    Ok(recipe.summary())
}

fn apply_command(path: &Path, registry: Option<&Path>) -> Result<String, String> {
    let recipe = Recipe::from_file(path).map_err(|e| format!("Failed to load recipe: {e}"))?;
    recipe.apply(registry)
}

#[cfg(test)]
mod test_support;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_apply_emit;
#[cfg(test)]
mod tests_apply_register;
#[cfg(test)]
mod tests_resolve;
