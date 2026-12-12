use super::{
    EXPORTABLE_SOURCE_FORMATS, Recipe, RecipeOutputs, RecipeType, VALID_GENERATED_FORMATS,
    VALID_SOURCE_FORMATS,
};
use crate::manifest::Manifest;

impl Recipe {
    pub(super) fn validate_semantics(&self) -> Result<(), String> {
        self.require_inputs_for_type()?;
        self.reject_register_calibration()?;
        self.validate_declared_source_format()?;
        self.validate_outputs()?;
        self.validate_source_manifest_reference()
    }

    fn require_inputs_for_type(&self) -> Result<(), String> {
        if self.source_manifest_ref().is_none() {
            return Err(format!(
                "recipe type '{}' requires inputs.source_manifest",
                self.recipe_type
            ));
        }
        Ok(())
    }

    fn reject_register_calibration(&self) -> Result<(), String> {
        if self.recipe_type == RecipeType::Register && self.calibration.is_some() {
            return Err("calibration is only accepted for gguf_export recipes; \
                 a register recipe must not carry it"
                .to_string());
        }
        Ok(())
    }

    fn validate_declared_source_format(&self) -> Result<(), String> {
        let Some(source_format) = self
            .inputs
            .as_ref()
            .and_then(|inputs| inputs.source_format.as_deref())
        else {
            return Ok(());
        };
        if !VALID_SOURCE_FORMATS.contains(&source_format) {
            return Err(format!(
                "inputs.source_format '{source_format}' must be one of: {}",
                VALID_SOURCE_FORMATS.join(", ")
            ));
        }
        self.reject_unexportable_source_format(source_format)
    }

    fn reject_unexportable_source_format(&self, source_format: &str) -> Result<(), String> {
        if self.recipe_type == RecipeType::GgufExport
            && !EXPORTABLE_SOURCE_FORMATS.contains(&source_format)
        {
            return Err(format!(
                "recipe type 'gguf_export' cannot convert source format '{source_format}'; \
                 existing GGUF artifacts should use type 'register'. Conversion accepts: {}",
                EXPORTABLE_SOURCE_FORMATS.join(", ")
            ));
        }
        Ok(())
    }

    fn validate_outputs(&self) -> Result<(), String> {
        let Some(outputs) = &self.outputs else {
            return Ok(());
        };
        self.validate_generated_format(outputs)?;
        self.validate_checksum_algorithm(outputs)?;
        self.validate_lineage_recipe_id(outputs)?;
        self.validate_register_flags(outputs)
    }

    fn validate_generated_format(&self, outputs: &RecipeOutputs) -> Result<(), String> {
        let Some(generated_format) = outputs.generated_format.as_deref() else {
            return self.require_generated_format_when_needed();
        };
        if !VALID_GENERATED_FORMATS.contains(&generated_format) {
            return Err(format!(
                "outputs.generated_format '{generated_format}' must be one of: {}",
                VALID_GENERATED_FORMATS.join(", ")
            ));
        }
        self.generated_format_matches_type(generated_format)
    }

    fn require_generated_format_when_needed(&self) -> Result<(), String> {
        if self.recipe_type == RecipeType::GgufExport {
            return Err(format!(
                "recipe type '{}' requires outputs.generated_format",
                self.recipe_type
            ));
        }
        Ok(())
    }

    fn generated_format_matches_type(&self, generated_format: &str) -> Result<(), String> {
        match self.recipe_type {
            RecipeType::GgufExport if generated_format != "gguf" => Err(format!(
                "a gguf_export recipe must set outputs.generated_format to 'gguf' (got '{generated_format}')"
            )),
            _ => Ok(()),
        }
    }

    fn validate_checksum_algorithm(&self, outputs: &RecipeOutputs) -> Result<(), String> {
        match outputs.checksum_algorithm.as_deref() {
            Some(algorithm) if algorithm != "sha256" => Err(format!(
                "outputs.checksum_algorithm '{algorithm}' is not supported; use sha256"
            )),
            _ => Ok(()),
        }
    }

    fn validate_lineage_recipe_id(&self, outputs: &RecipeOutputs) -> Result<(), String> {
        match outputs
            .lineage
            .as_ref()
            .and_then(|lineage| lineage.recipe_id.as_deref())
        {
            Some(recipe_id) if recipe_id != self.recipe_id => Err(format!(
                "outputs.lineage.recipe_id '{recipe_id}' must match recipe_id '{}'",
                self.recipe_id
            )),
            _ => Ok(()),
        }
    }

    fn validate_register_flags(&self, outputs: &RecipeOutputs) -> Result<(), String> {
        if outputs.register == Some(false) && self.recipe_type == RecipeType::Register {
            return Err(
                "a register recipe exists to add its source manifest to the artifact registry, \
                 so outputs.register must not be false"
                    .to_string(),
            );
        }
        Ok(())
    }

    fn validate_source_manifest_reference(&self) -> Result<(), String> {
        let Some(reference) = self.source_manifest_ref() else {
            return Ok(());
        };
        let Some(manifest) = self.load_referenced_manifest(reference, "inputs.source_manifest")?
        else {
            return Ok(());
        };
        self.assert_declared_source_format(&manifest)?;
        self.validate_typed_source_constraints(&manifest)
    }

    fn assert_declared_source_format(&self, manifest: &Manifest) -> Result<(), String> {
        let Some(expected) = self
            .inputs
            .as_ref()
            .and_then(|inputs| inputs.source_format.as_deref())
        else {
            return Ok(());
        };
        if manifest.source_artifact.format == expected {
            Ok(())
        } else {
            Err(format!(
                "inputs.source_format '{expected}' does not match the referenced manifest's \
                 source_artifact.format '{}'",
                manifest.source_artifact.format
            ))
        }
    }

    fn validate_typed_source_constraints(&self, manifest: &Manifest) -> Result<(), String> {
        if self.recipe_type == RecipeType::GgufExport {
            self.reject_unexportable_source_format(&manifest.source_artifact.format)?;
        }
        if self.recipe_type == RecipeType::Register {
            self.validate_register_manifest_identity(manifest)?;
        }
        Ok(())
    }

    fn validate_register_manifest_identity(&self, manifest: &Manifest) -> Result<(), String> {
        if let Some(manifest_id) = self
            .outputs
            .as_ref()
            .and_then(|outputs| outputs.manifest_id.as_deref())
            && manifest_id != manifest.metadata.manifest_id
        {
            return Err(format!(
                "outputs.manifest_id '{manifest_id}' does not match the referenced \
                 manifest's metadata.manifest_id '{}'; a register recipe records an \
                 existing manifest, it does not rename one",
                manifest.metadata.manifest_id
            ));
        }
        let Some(generated_format) = self
            .outputs
            .as_ref()
            .and_then(|outputs| outputs.generated_format.as_deref())
        else {
            return Ok(());
        };
        match manifest.generated_artifact.as_ref() {
            Some(generated) if generated.format == generated_format => Ok(()),
            Some(generated) => Err(format!(
                "outputs.generated_format '{generated_format}' does not match the \
                 referenced manifest's generated_artifact.format '{}'",
                generated.format
            )),
            None => Err(format!(
                "outputs.generated_format '{generated_format}' is set but the \
                 referenced manifest has no generated_artifact to register"
            )),
        }
    }
}

pub(super) fn reject_explicit_nulls(value: &serde_json::Value, path: &str) -> Result<(), String> {
    match value {
        serde_json::Value::Null => {
            let field = if path.is_empty() { "recipe" } else { path };
            Err(format!("{field} must not be null"))
        }
        serde_json::Value::Array(values) => {
            for (index, value) in values.iter().enumerate() {
                reject_explicit_nulls(value, &format!("{path}[{index}]"))?;
            }
            Ok(())
        }
        serde_json::Value::Object(fields) => {
            for (name, value) in fields {
                let field = if path.is_empty() {
                    name.clone()
                } else {
                    format!("{path}.{name}")
                };
                reject_explicit_nulls(value, &field)?;
            }
            Ok(())
        }
        _ => Ok(()),
    }
}
