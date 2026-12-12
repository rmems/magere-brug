use crate::manifest::Manifest;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

/// Artifact Registry - tracks all registered models and their manifests
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArtifactRegistry {
    pub version: u32,
    pub models: HashMap<String, RegistryEntry>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RegistryEntry {
    pub slug: String,
    pub manifest_id: String,
    pub family: String,
    pub status: String,
    pub registered_at: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub notes: Option<String>,
    /// Absolute path of the registered manifest file.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub manifest_path: Option<PathBuf>,
    /// Command that wrote this entry, when this CLI recorded one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub producer: Option<String>,
    /// `generated_artifact.status` at registration, when the manifest had one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub generated_status: Option<String>,
    /// Recipe id recorded when a command wrote the entry.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recipe_id: Option<String>,
}

impl ArtifactRegistry {
    /// Create a new empty registry
    pub fn new() -> Self {
        ArtifactRegistry {
            version: 1,
            models: HashMap::new(),
        }
    }

    /// Another slug already owns this manifest id.
    pub fn conflicting_manifest_owner(
        &self,
        manifest_id: &str,
        slug: &str,
    ) -> Option<&RegistryEntry> {
        self.models
            .values()
            .find(|entry| entry.manifest_id == manifest_id && entry.slug != slug)
    }

    /// Register a model and remember the manifest file that described it.
    pub fn register_at(
        &mut self,
        manifest: &Manifest,
        manifest_path: Option<&Path>,
    ) -> Result<(), String> {
        manifest.validate()?;

        if self.models.contains_key(&manifest.model.slug) {
            return Err(format!(
                "model slug '{}' is already registered",
                manifest.model.slug
            ));
        }

        if let Some(owner) =
            self.conflicting_manifest_owner(&manifest.metadata.manifest_id, &manifest.model.slug)
        {
            return Err(format!(
                "manifest id '{}' is already registered to slug '{}'",
                manifest.metadata.manifest_id, owner.slug
            ));
        }

        let entry = RegistryEntry {
            slug: manifest.model.slug.clone(),
            manifest_id: manifest.metadata.manifest_id.clone(),
            family: manifest.model.family.clone(),
            status: "registered".to_string(),
            registered_at: chrono::Utc::now().to_rfc3339(),
            notes: manifest.metadata.description.clone(),
            manifest_path: stored_manifest_path(manifest_path)?,
            producer: None,
            generated_status: manifest
                .generated_artifact
                .as_ref()
                .and_then(|artifact| artifact.status.clone()),
            recipe_id: None,
        };
        self.models.insert(manifest.model.slug.clone(), entry);
        Ok(())
    }

    /// Register a model, replacing an existing slug. Used by recipe apply so
    /// replaying a register recipe is idempotent.
    ///
    /// `manifest_path` is the file the manifest was loaded from. When given it is
    /// canonicalized and stored so slug / manifest-id lookups can reload it; when
    /// `None`, a previous entry's path is kept only if the manifest id is unchanged.
    pub fn register_or_update(
        &mut self,
        manifest: &Manifest,
        manifest_path: Option<&Path>,
    ) -> Result<bool, String> {
        manifest.validate()?;

        let previous = self.models.get(&manifest.model.slug).cloned();
        let replaced = previous.is_some();
        let same_manifest = previous
            .as_ref()
            .is_some_and(|entry| entry.manifest_id == manifest.metadata.manifest_id);
        let registered_at = previous
            .as_ref()
            .filter(|_| same_manifest)
            .map(|entry| entry.registered_at.clone())
            .unwrap_or_else(|| chrono::Utc::now().to_rfc3339());
        let manifest_path = match manifest_path {
            Some(path) => stored_manifest_path(Some(path))?,
            None => previous
                .as_ref()
                .filter(|_| same_manifest)
                .and_then(|entry| entry.manifest_path.clone()),
        };
        let producer = previous
            .as_ref()
            .filter(|_| same_manifest)
            .and_then(|entry| entry.producer.clone());
        let generated_status = manifest
            .generated_artifact
            .as_ref()
            .and_then(|artifact| artifact.status.clone());
        let recipe_id = previous
            .as_ref()
            .filter(|_| same_manifest)
            .and_then(|entry| entry.recipe_id.clone());
        let entry = RegistryEntry {
            slug: manifest.model.slug.clone(),
            manifest_id: manifest.metadata.manifest_id.clone(),
            family: manifest.model.family.clone(),
            status: "registered".to_string(),
            registered_at,
            notes: manifest.metadata.description.clone(),
            manifest_path,
            producer,
            generated_status,
            recipe_id,
        };

        self.models.insert(manifest.model.slug.clone(), entry);
        Ok(replaced)
    }

    /// Look up a model by slug
    #[allow(dead_code)]
    pub fn lookup(&self, slug: &str) -> Option<&RegistryEntry> {
        self.models.get(slug)
    }

    /// List all registered models
    #[allow(dead_code)]
    pub fn list_all(&self) -> Vec<&RegistryEntry> {
        self.models.values().collect()
    }

    /// Count registered models
    #[allow(dead_code)]
    pub fn count(&self) -> usize {
        self.models.len()
    }

    /// Serialize to JSON
    pub fn to_json_pretty(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }

    /// Deserialize from JSON
    pub fn from_json(json: &str) -> Result<Self, serde_json::Error> {
        serde_json::from_str(json)
    }
}

/// Store an absolute manifest path so later lookups survive a working-directory change.
pub fn canonical_manifest_path(path: &Path) -> Result<PathBuf, String> {
    std::fs::canonicalize(path).map_err(|e| {
        format!(
            "Failed to canonicalize manifest path '{}': {}",
            path.display(),
            e
        )
    })
}

fn stored_manifest_path(path: Option<&Path>) -> Result<Option<PathBuf>, String> {
    path.map(canonical_manifest_path).transpose()
}

impl Default for ArtifactRegistry {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn create_test_manifest() -> Manifest {
        use crate::manifest::*;

        Manifest {
            metadata: Metadata {
                schema_version: 1,
                created_at: "2026-05-26T00:00:00Z".to_string(),
                manifest_id: "test-model-v1".to_string(),
                description: Some("Test model".to_string()),
            },
            model: ModelInfo {
                slug: "test_model".to_string(),
                name: "Test Model".to_string(),
                family: "test".to_string(),
                parameter_count: ParameterCount {
                    active: 1000000,
                    total: Some(1000000),
                },
                architecture: "dense".to_string(),
                moe_layout: None,
            },
            source_artifact: Artifact {
                format: "safetensors".to_string(),
                path: "/models/test.safetensors".to_string(),
                source_url: None,
                checksum: None,
                dtype_summary: None,
                size_bytes: None,
                shard_info: None,
                timestamp: None,
            },
            generated_artifact: None,
            quantization: None,
            backend_compatibility: None,
            benchmark_linkage: None,
        }
    }

    #[test]
    fn test_registry_new() {
        let registry = ArtifactRegistry::new();
        assert_eq!(registry.version, 1);
        assert_eq!(registry.count(), 0);
    }

    #[test]
    fn test_registry_register() {
        let mut registry = ArtifactRegistry::new();
        let manifest = create_test_manifest();

        let result = registry.register_at(&manifest, None);
        assert!(result.is_ok());
        assert_eq!(registry.count(), 1);
    }

    #[test]
    fn test_registry_lookup() {
        let mut registry = ArtifactRegistry::new();
        let manifest = create_test_manifest();
        registry.register_at(&manifest, None).unwrap();

        let entry = registry.lookup("test_model");
        assert!(entry.is_some());
        let e = entry.unwrap();
        assert_eq!(e.slug, "test_model");
        assert_eq!(e.family, "test");
    }

    #[test]
    fn test_registry_lookup_missing() {
        let registry = ArtifactRegistry::new();
        let entry = registry.lookup("nonexistent");
        assert!(entry.is_none());
    }

    #[test]
    fn test_registry_list_all() {
        let mut registry = ArtifactRegistry::new();
        let manifest1 = create_test_manifest();
        registry.register_at(&manifest1, None).unwrap();

        let list = registry.list_all();
        assert_eq!(list.len(), 1);
    }

    #[test]
    fn test_registry_register_or_update_is_idempotent() {
        let mut registry = ArtifactRegistry::new();
        let manifest = create_test_manifest();

        assert!(!registry.register_or_update(&manifest, None).unwrap());
        let first_registered_at = registry.lookup("test_model").unwrap().registered_at.clone();
        assert!(registry.register_or_update(&manifest, None).unwrap());
        assert_eq!(registry.count(), 1);
        assert_eq!(
            registry.lookup("test_model").unwrap().manifest_id,
            "test-model-v1"
        );
        assert_eq!(
            registry.lookup("test_model").unwrap().registered_at,
            first_registered_at,
            "idempotent replay must preserve registered_at"
        );
    }

    #[test]
    fn register_or_update_drops_the_manifest_path_when_the_id_changes() {
        let dir = tempfile::TempDir::new().unwrap();
        let manifest_path = dir.path().join("source.json");
        let mut manifest = create_test_manifest();
        std::fs::write(
            &manifest_path,
            serde_json::to_string_pretty(&manifest).unwrap(),
        )
        .unwrap();

        let mut registry = ArtifactRegistry::new();
        registry
            .register_at(&manifest, Some(&manifest_path))
            .unwrap();
        manifest.metadata.manifest_id = "other-manifest".to_string();
        assert!(registry.register_or_update(&manifest, None).unwrap());
        assert!(
            registry
                .lookup("test_model")
                .unwrap()
                .manifest_path
                .is_none(),
            "a new manifest id must not keep the previous file path"
        );
    }

    #[test]
    fn register_or_update_stores_the_given_manifest_path() {
        let dir = tempfile::TempDir::new().unwrap();
        let first_path = dir.path().join("first.json");
        let second_path = dir.path().join("second.json");
        let manifest = create_test_manifest();
        for path in [&first_path, &second_path] {
            std::fs::write(path, serde_json::to_string_pretty(&manifest).unwrap()).unwrap();
        }

        let mut registry = ArtifactRegistry::new();
        registry
            .register_or_update(&manifest, Some(&first_path))
            .unwrap();
        let expected = std::fs::canonicalize(&first_path).unwrap();
        assert_eq!(
            registry
                .lookup("test_model")
                .unwrap()
                .manifest_path
                .as_deref(),
            Some(expected.as_path())
        );

        registry
            .register_or_update(&manifest, Some(&second_path))
            .unwrap();
        let expected = std::fs::canonicalize(&second_path).unwrap();
        assert_eq!(
            registry
                .lookup("test_model")
                .unwrap()
                .manifest_path
                .as_deref(),
            Some(expected.as_path()),
            "a re-registration from a new path must refresh manifest_path"
        );
    }

    #[test]
    fn register_at_rejects_a_manifest_id_owned_by_another_slug() {
        let mut registry = ArtifactRegistry::new();
        registry.register_at(&create_test_manifest(), None).unwrap();

        let mut second = create_test_manifest();
        second.model.slug = "other_model".to_string();
        let err = registry.register_at(&second, None).unwrap_err();
        assert!(
            err.contains("already registered to slug 'test_model'"),
            "{err}"
        );
    }

    #[test]
    fn register_at_stores_an_absolute_manifest_path() {
        let dir = tempfile::TempDir::new().unwrap();
        let manifest_path = dir.path().join("source.json");
        let manifest = create_test_manifest();
        std::fs::write(
            &manifest_path,
            serde_json::to_string_pretty(&manifest).unwrap(),
        )
        .unwrap();

        let mut registry = ArtifactRegistry::new();
        registry
            .register_at(&manifest, Some(&manifest_path))
            .unwrap();
        let stored = registry
            .lookup("test_model")
            .unwrap()
            .manifest_path
            .clone()
            .unwrap();
        assert!(stored.is_absolute());
        assert!(stored.is_file());
        assert_eq!(stored, std::fs::canonicalize(&manifest_path).unwrap());
    }

    #[test]
    fn register_or_update_takes_generated_status_from_the_manifest() {
        let mut registry = ArtifactRegistry::new();
        let slug = "test_model";
        registry.models.insert(
            slug.to_string(),
            RegistryEntry {
                slug: slug.to_string(),
                manifest_id: "test-model-v1".to_string(),
                family: "test".to_string(),
                status: "registered".to_string(),
                registered_at: "2026-08-01T00:00:00Z".to_string(),
                notes: None,
                manifest_path: None,
                producer: Some("export".to_string()),
                generated_status: Some("planned".to_string()),
                recipe_id: None,
            },
        );

        let mut manifest = create_test_manifest();
        manifest.generated_artifact = Some(crate::manifest::GeneratedArtifact {
            format: "gguf".to_string(),
            path: Some("/packs/test.gguf".to_string()),
            status: Some("success".to_string()),
            version: Some(1),
            source_url: None,
            checksum: None,
            dtype_summary: None,
            size_bytes: None,
            shard_info: None,
            timestamp: None,
            source_lineage: None,
            tensor_summary: None,
        });
        registry.register_or_update(&manifest, None).unwrap();
        let entry = registry.lookup(slug).unwrap();
        assert_eq!(
            entry.generated_status.as_deref(),
            Some("success"),
            "the registered manifest's own status must replace the stale one"
        );
    }
}
