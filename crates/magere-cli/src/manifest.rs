use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Model Quantization Manifest
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Manifest {
    pub metadata: Metadata,
    pub model: ModelInfo,
    pub source_artifact: Artifact,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub generated_artifact: Option<GeneratedArtifact>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub quantization: Option<Quantization>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub backend_compatibility: Option<HashMap<String, BackendStatus>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub benchmark_linkage: Option<BenchmarkLinkage>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Metadata {
    pub schema_version: u32,
    pub created_at: String,
    pub manifest_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelInfo {
    pub slug: String,
    pub name: String,
    pub family: String,
    pub parameter_count: ParameterCount,
    pub architecture: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub moe_layout: Option<MoELayout>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParameterCount {
    pub active: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MoELayout {
    pub expert_count: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub capacity_factor: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub routing_strategy: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Artifact {
    pub format: String,
    pub path: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source_url: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub checksum: Option<Checksum>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dtype_summary: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub size_bytes: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub shard_info: Option<ShardInfo>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub timestamp: Option<String>,
}

/// Generated artifact with optional path for planned artifacts.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GeneratedArtifact {
    pub format: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub status: Option<String>,
    /// Format version declared by the artifact producer.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub version: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source_url: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub checksum: Option<Checksum>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dtype_summary: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub size_bytes: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub shard_info: Option<ShardInfo>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub timestamp: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source_lineage: Option<SourceLineage>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tensor_summary: Option<TensorSummary>,
}

/// Lineage from a generated pack back to its source artifact or parent manifest.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SourceLineage {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub manifest_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub checksum: Option<Checksum>,
    /// Path of the dissect manifest that determined the pack's tensor table.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dissect_manifest_path: Option<String>,
    /// Checksum of that dissect manifest file, so the emitted tensor table is auditable.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dissect_manifest_checksum: Option<Checksum>,
}

/// Tensor counts for a generated artifact.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TensorSummary {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tensor_count: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub f16_count: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ternary_count: Option<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Checksum {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub md5: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShardInfo {
    pub shard_count: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub shard_size_bytes: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub shard_paths: Option<Vec<String>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Quantization {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub method: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bits: Option<u8>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub group_size: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub calibration_dataset: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub calibration_config_path: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BackendStatus {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub supported: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub status: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kernel_types: Option<Vec<String>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchmarkLinkage {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pipeline_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub status: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub results_path: Option<String>,
}

impl Manifest {
    /// Load manifest from JSON string
    pub fn from_json(json: &str) -> Result<Self, serde_json::Error> {
        serde_json::from_str(json)
    }

    /// Load manifest from file
    pub fn from_file<P: AsRef<std::path::Path>>(
        path: P,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let content = std::fs::read_to_string(path)?;
        Ok(Self::from_json(&content)?)
    }

    /// Validate required fields and supported format enums.
    pub fn validate(&self) -> Result<(), String> {
        const VALID_SOURCE_FORMATS: &[&str] = &["safetensors", "gguf", "hf_repo", "local_dir"];
        const VALID_GENERATED_FORMATS: &[&str] = &["gguf", "ternary", "binary"];
        const VALID_QUANT_METHODS: &[&str] = &["gguf", "ternary", "binary", "none"];
        const VALID_ARCHITECTURES: &[&str] = &["dense", "moe"];

        if self.metadata.schema_version != 1 {
            return Err("metadata.schema_version must be 1".to_string());
        }

        if self.metadata.created_at.is_empty() {
            return Err("metadata.created_at is required".to_string());
        }
        if chrono::DateTime::parse_from_rfc3339(&self.metadata.created_at).is_err() {
            return Err("metadata.created_at must be a valid RFC3339 timestamp".to_string());
        }

        if self.metadata.manifest_id.is_empty() {
            return Err("metadata.manifest_id is required".to_string());
        }

        if self.model.slug.is_empty() {
            return Err("model.slug is required".to_string());
        }

        if self.model.name.is_empty() {
            return Err("model.name is required".to_string());
        }

        if self.model.family.is_empty() {
            return Err("model.family is required".to_string());
        }
        if !VALID_ARCHITECTURES.contains(&self.model.architecture.as_str()) {
            return Err("model.architecture must be one of: dense, moe".to_string());
        }
        if self.model.architecture == "moe" && self.model.moe_layout.is_none() {
            return Err("model.moe_layout is required when architecture is moe".to_string());
        }

        if self.source_artifact.format.is_empty() {
            return Err("source_artifact.format is required".to_string());
        }
        if !VALID_SOURCE_FORMATS.contains(&self.source_artifact.format.as_str()) {
            return Err(
                "source_artifact.format must be one of: safetensors, gguf, hf_repo, local_dir"
                    .to_string(),
            );
        }

        if self.source_artifact.path.is_empty() {
            return Err("source_artifact.path is required".to_string());
        }

        if let Some(generated) = &self.generated_artifact {
            const VALID_GENERATED_STATUSES: &[&str] =
                &["planned", "running", "success", "failed", "skipped"];

            if generated.format.is_empty() {
                return Err(
                    "generated_artifact.format is required when generated_artifact is set"
                        .to_string(),
                );
            }
            if generated.format == "awq" || generated.format == "gptq" {
                return Err(format!(
                    "generated_artifact.format '{}' is not supported; use gguf, ternary or binary",
                    generated.format
                ));
            }
            if !VALID_GENERATED_FORMATS.contains(&generated.format.as_str()) {
                return Err(
                    "generated_artifact.format must be one of: gguf, ternary, binary".to_string(),
                );
            }
            if let Some(status) = &generated.status {
                if !VALID_GENERATED_STATUSES.contains(&status.as_str()) {
                    return Err(
                        "generated_artifact.status must be one of: planned, running, success, failed, skipped"
                            .to_string(),
                    );
                }
                let path_ok = generated.path.as_ref().is_some_and(|p| !p.is_empty());
                // Match scripts/check_artifact_shape.py: path required unless planned/skipped.
                if !path_ok && status != "planned" && status != "skipped" {
                    return Err(format!(
                        "generated_artifact.path is required when status is '{}'",
                        status
                    ));
                }
            }
            // If path is set, optionally check it is a file when present on disk.
            if let Some(path) = &generated.path
                && !path.is_empty()
            {
                let p = std::path::Path::new(path);
                if p.exists() && !p.is_file() {
                    return Err(format!(
                        "generated_artifact.path exists but is not a file: {}",
                        path
                    ));
                }
            }
            if generated.format == "ternary"
                && let Some(summary) = &generated.tensor_summary
                && let (Some(total), Some(f16), Some(ternary)) = (
                    summary.tensor_count,
                    summary.f16_count,
                    summary.ternary_count,
                )
            {
                let sum = f16.checked_add(ternary).ok_or_else(|| {
                        format!(
                            "generated_artifact.tensor_summary: f16_count ({}) + ternary_count ({}) overflow",
                            f16, ternary
                        )
                    })?;
                if sum != total {
                    return Err(format!(
                        "generated_artifact.tensor_summary: f16_count ({}) + ternary_count ({}) must equal tensor_count ({})",
                        f16, ternary, total
                    ));
                }
            }
        }

        if let Some(quant) = &self.quantization
            && let Some(method) = &quant.method
        {
            if method == "awq" || method == "gptq" {
                return Err(format!("quantization.method '{}' is not supported", method));
            }
            if !VALID_QUANT_METHODS.contains(&method.as_str()) {
                return Err(
                    "quantization.method must be one of: gguf, ternary, binary, none".to_string(),
                );
            }
        }

        if let Some(backends) = &self.backend_compatibility {
            const VALID_BACKEND_KEYS: &[&str] = &["safetensors", "gguf", "myelin_accelerator"];
            for key in backends.keys() {
                if key == "awq" || key == "gptq" {
                    return Err(format!(
                        "backend_compatibility.{} is not supported; use safetensors, gguf, or myelin_accelerator",
                        key
                    ));
                }
                if !VALID_BACKEND_KEYS.contains(&key.as_str()) {
                    return Err(format!(
                        "backend_compatibility key '{}' is not supported; allowed: safetensors, gguf, myelin_accelerator",
                        key
                    ));
                }
            }
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_manifest_loads_valid_json() {
        let json = r#"{
            "metadata": {
                "schema_version": 1,
                "created_at": "2026-05-26T00:00:00Z",
                "manifest_id": "test-model-v1"
            },
            "model": {
                "slug": "test_model",
                "name": "Test Model",
                "family": "test",
                "parameter_count": {"active": 1000000},
                "architecture": "dense"
            },
            "source_artifact": {
                "format": "safetensors",
                "path": "/models/test.safetensors"
            }
        }"#;

        let manifest = Manifest::from_json(json);
        assert!(manifest.is_ok());
        let m = manifest.unwrap();
        assert_eq!(m.model.slug, "test_model");
    }

    #[test]
    fn test_required_fields_validate() {
        let json = r#"{
            "metadata": {
                "schema_version": 1,
                "created_at": "2026-05-26T00:00:00Z",
                "manifest_id": "test-model-v1"
            },
            "model": {
                "slug": "test_model",
                "name": "Test Model",
                "family": "test",
                "parameter_count": {"active": 1000000},
                "architecture": "dense"
            },
            "source_artifact": {
                "format": "safetensors",
                "path": "/models/test.safetensors"
            }
        }"#;

        let mut manifest = Manifest::from_json(json).unwrap();
        assert!(manifest.validate().is_ok());
        for version in [0, 2] {
            manifest.metadata.schema_version = version;
            assert!(manifest.validate().unwrap_err().contains("schema_version"));
        }
    }

    #[test]
    fn test_missing_required_field_fails() {
        let json = r#"{
            "metadata": {
                "schema_version": 1,
                "created_at": "2026-05-26T00:00:00Z",
                "manifest_id": "test-model-v1"
            },
            "model": {
                "slug": "",
                "name": "Test Model",
                "family": "test",
                "parameter_count": {"active": 1000000},
                "architecture": "dense"
            },
            "source_artifact": {
                "format": "safetensors",
                "path": "/models/test.safetensors"
            }
        }"#;

        let manifest = Manifest::from_json(json).unwrap();
        assert!(manifest.validate().is_err());
    }

    #[test]
    fn test_checksum_field_shape() {
        let json = r#"{
            "metadata": {
                "schema_version": 1,
                "created_at": "2026-05-26T00:00:00Z",
                "manifest_id": "test-model-v1"
            },
            "model": {
                "slug": "test_model",
                "name": "Test Model",
                "family": "test",
                "parameter_count": {"active": 1000000},
                "architecture": "dense"
            },
            "source_artifact": {
                "format": "safetensors",
                "path": "/models/test.safetensors",
                "checksum": {
                    "sha256": "abc123",
                    "md5": "def456"
                }
            }
        }"#;

        let manifest = Manifest::from_json(json).unwrap();
        assert!(manifest.source_artifact.checksum.is_some());
        let checksum = manifest.source_artifact.checksum.unwrap();
        assert_eq!(checksum.sha256, Some("abc123".to_string()));
        assert_eq!(checksum.md5, Some("def456".to_string()));
    }

    #[test]
    fn test_gguf_source_format_accepted() {
        let json = r#"{
            "metadata": {
                "schema_version": 1,
                "created_at": "2026-05-26T00:00:00Z",
                "manifest_id": "test-model-v1"
            },
            "model": {
                "slug": "test_model",
                "name": "Test Model",
                "family": "test",
                "parameter_count": {"active": 1000000},
                "architecture": "dense"
            },
            "source_artifact": {
                "format": "gguf",
                "path": "/models/test.gguf"
            }
        }"#;

        let manifest = Manifest::from_json(json).unwrap();
        assert_eq!(manifest.source_artifact.format, "gguf");
        assert!(manifest.validate().is_ok());
    }

    #[test]
    fn test_safetensors_source_format_accepted() {
        let json = r#"{
            "metadata": {
                "schema_version": 1,
                "created_at": "2026-05-26T00:00:00Z",
                "manifest_id": "test-model-v1"
            },
            "model": {
                "slug": "test_model",
                "name": "Test Model",
                "family": "test",
                "parameter_count": {"active": 1000000},
                "architecture": "moe",
                "moe_layout": {
                    "expert_count": 8
                }
            },
            "source_artifact": {
                "format": "safetensors",
                "path": "/models/test.safetensors"
            }
        }"#;

        let manifest = Manifest::from_json(json).unwrap();
        assert_eq!(manifest.source_artifact.format, "safetensors");
        assert!(manifest.validate().is_ok());
    }

    #[test]
    fn test_generated_artifact_without_path() {
        let json = r#"{
            "metadata": {
                "schema_version": 1,
                "created_at": "2026-05-26T00:00:00Z",
                "manifest_id": "test-model-v1"
            },
            "model": {
                "slug": "test_model",
                "name": "Test Model",
                "family": "test",
                "parameter_count": {"active": 1000000},
                "architecture": "dense"
            },
            "source_artifact": {
                "format": "safetensors",
                "path": "/models/test.safetensors"
            },
            "generated_artifact": {
                "format": "ternary",
                "status": "planned"
            }
        }"#;

        let manifest = Manifest::from_json(json);
        assert!(manifest.is_ok());
        let m = manifest.unwrap();
        assert!(m.validate().is_ok());
        assert!(m.generated_artifact.is_some());
        let generated = m.generated_artifact.unwrap();
        assert_eq!(generated.format, "ternary");
        assert_eq!(generated.status, Some("planned".to_string()));
        assert!(generated.path.is_none());
    }

    #[test]
    fn test_ternary_generated_artifact_accepted() {
        let json = r#"{
            "metadata": {
                "schema_version": 1,
                "created_at": "2026-05-26T00:00:00Z",
                "manifest_id": "test-ternary-v1"
            },
            "model": {
                "slug": "test_model",
                "name": "Test Model",
                "family": "test",
                "parameter_count": {"active": 1000000},
                "architecture": "dense"
            },
            "source_artifact": {
                "format": "safetensors",
                "path": "/models/test.safetensors"
            },
            "generated_artifact": {
                "format": "ternary",
                "status": "success",
                "path": "/packs/test.ternary",
                "version": 1,
                "checksum": {"sha256": "abc123"},
                "size_bytes": 1024,
                "source_lineage": {
                    "manifest_id": "test-ternary-v1",
                    "path": "/models/test.safetensors"
                },
                "tensor_summary": {
                    "tensor_count": 10,
                    "f16_count": 2,
                    "ternary_count": 8
                }
            },
            "quantization": {
                "method": "ternary",
                "bits": 2
            }
        }"#;

        let m = Manifest::from_json(json).unwrap();
        assert!(m.validate().is_ok());
        let g = m.generated_artifact.unwrap();
        assert_eq!(g.format, "ternary");
        assert_eq!(g.version, Some(1));
        assert_eq!(g.tensor_summary.unwrap().tensor_count, Some(10));
    }

    #[test]
    fn test_planned_ternary_without_path_accepted() {
        let json = r#"{
            "metadata": {
                "schema_version": 1,
                "created_at": "2026-05-26T00:00:00Z",
                "manifest_id": "test-ternary-planned"
            },
            "model": {
                "slug": "test_model",
                "name": "Test Model",
                "family": "test",
                "parameter_count": {"active": 1000000},
                "architecture": "dense"
            },
            "source_artifact": {
                "format": "gguf",
                "path": "/models/test.gguf"
            },
            "generated_artifact": {
                "format": "ternary",
                "status": "planned",
                "version": 1
            },
            "quantization": {"method": "ternary", "bits": 2}
        }"#;

        let m = Manifest::from_json(json).unwrap();
        assert!(m.validate().is_ok());
    }

    #[test]
    fn test_awq_generated_format_rejected() {
        let json = r#"{
            "metadata": {
                "schema_version": 1,
                "created_at": "2026-05-26T00:00:00Z",
                "manifest_id": "test-awq"
            },
            "model": {
                "slug": "test_model",
                "name": "Test Model",
                "family": "test",
                "parameter_count": {"active": 1000000},
                "architecture": "dense"
            },
            "source_artifact": {
                "format": "safetensors",
                "path": "/models/test.safetensors"
            },
            "generated_artifact": {
                "format": "awq",
                "status": "planned"
            }
        }"#;

        let m = Manifest::from_json(json).unwrap();
        let err = m.validate().unwrap_err();
        assert!(err.contains("awq") || err.contains("not supported"));
    }

    #[test]
    fn test_awq_quantization_method_rejected() {
        let json = r#"{
            "metadata": {
                "schema_version": 1,
                "created_at": "2026-05-26T00:00:00Z",
                "manifest_id": "test-awq-method"
            },
            "model": {
                "slug": "test_model",
                "name": "Test Model",
                "family": "test",
                "parameter_count": {"active": 1000000},
                "architecture": "dense"
            },
            "source_artifact": {
                "format": "safetensors",
                "path": "/models/test.safetensors"
            },
            "quantization": {"method": "awq", "bits": 4}
        }"#;

        let m = Manifest::from_json(json).unwrap();
        let err = m.validate().unwrap_err();
        assert!(err.contains("awq") || err.contains("not supported"));
    }

    #[test]
    fn test_success_without_path_rejected() {
        let json = r#"{
            "metadata": {
                "schema_version": 1,
                "created_at": "2026-05-26T00:00:00Z",
                "manifest_id": "test-success-nopath"
            },
            "model": {
                "slug": "test_model",
                "name": "Test Model",
                "family": "test",
                "parameter_count": {"active": 1000000},
                "architecture": "dense"
            },
            "source_artifact": {
                "format": "safetensors",
                "path": "/models/test.safetensors"
            },
            "generated_artifact": {
                "format": "ternary",
                "status": "success",
                "version": 1
            }
        }"#;
        let m = Manifest::from_json(json).unwrap();
        let err = m.validate().unwrap_err();
        assert!(err.contains("path"));
    }

    #[test]
    fn test_generated_version_not_constrained() {
        let json = r#"{
            "metadata": {
                "schema_version": 1,
                "created_at": "2026-05-26T00:00:00Z",
                "manifest_id": "test-gguf-v2"
            },
            "model": {
                "slug": "test_model",
                "name": "Test Model",
                "family": "test",
                "parameter_count": {"active": 1000000},
                "architecture": "dense"
            },
            "source_artifact": {
                "format": "gguf",
                "path": "/models/test.gguf"
            },
            "generated_artifact": {
                "format": "gguf",
                "status": "success",
                "path": "/models/test.gguf",
                "version": 2
            }
        }"#;
        let m = Manifest::from_json(json).unwrap();
        assert!(m.validate().is_ok());
    }

    #[test]
    fn test_tensor_summary_partition_must_sum() {
        let json = r#"{
            "metadata": {
                "schema_version": 1,
                "created_at": "2026-05-26T00:00:00Z",
                "manifest_id": "test-tensor-sum"
            },
            "model": {
                "slug": "test_model",
                "name": "Test Model",
                "family": "test",
                "parameter_count": {"active": 1000000},
                "architecture": "dense"
            },
            "source_artifact": {
                "format": "safetensors",
                "path": "/models/test.safetensors"
            },
            "generated_artifact": {
                "format": "ternary",
                "status": "planned",
                "version": 1,
                "tensor_summary": {
                    "tensor_count": 1,
                    "f16_count": 1,
                    "ternary_count": 1
                }
            }
        }"#;
        let m = Manifest::from_json(json).unwrap();
        let err = m.validate().unwrap_err();
        assert!(err.contains("tensor_summary") || err.contains("tensor_count"));
    }

    #[test]
    fn test_awq_backend_key_rejected() {
        let json = r#"{
            "metadata": {
                "schema_version": 1,
                "created_at": "2026-05-26T00:00:00Z",
                "manifest_id": "test-awq-backend"
            },
            "model": {
                "slug": "test_model",
                "name": "Test Model",
                "family": "test",
                "parameter_count": {"active": 1000000},
                "architecture": "dense"
            },
            "source_artifact": {
                "format": "safetensors",
                "path": "/models/test.safetensors"
            },
            "backend_compatibility": {
                "awq": {"supported": true, "status": "planned"}
            }
        }"#;
        let m = Manifest::from_json(json).unwrap();
        let err = m.validate().unwrap_err();
        assert!(err.contains("awq") || err.contains("not supported"));
    }

    #[test]
    fn test_moe_requires_layout() {
        let json = r#"{
            "metadata": {
                "schema_version": 1,
                "created_at": "2026-05-26T00:00:00Z",
                "manifest_id": "test-model-v1"
            },
            "model": {
                "slug": "test_model",
                "name": "Test Model",
                "family": "test",
                "parameter_count": {"active": 1000000},
                "architecture": "moe"
            },
            "source_artifact": {
                "format": "safetensors",
                "path": "/models/test.safetensors"
            }
        }"#;

        let manifest = Manifest::from_json(json).unwrap();
        assert!(manifest.validate().is_err());
    }
}
