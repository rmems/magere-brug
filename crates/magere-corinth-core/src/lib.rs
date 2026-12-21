// SPDX-License-Identifier: Apache-2.0 OR MIT
//! # magere-corinth-core
//!
//! CPU-only SNN pipeline components extracted from `corinth-canal`.
//!
//! ## Runtime pipeline
//!
//! ```text
//! TelemetrySnapshot
//!        │
//!        ▼  TelemetryEncoder
//! ternary telemetry events (+1 / 0 / -1 per channel)
//!        │
//!        ▼  SignedSplitBankBridge
//! input spike train
//!        │
//!        ▼  SparseGifHiddenLayer
//! hidden spike train + membrane potentials
//!        │
//!        ▼  Projector
//! dense embedding [EMBEDDING_DIM = 2048]
//! ```
//!
//! This crate intentionally contains **no CUDA code** — GPU kernels live in
//! `corinth-canal` and `myelin-accelerator`. All modules here are pure CPU
//! and suitable for use in any environment without a GPU toolkit.

pub mod error;
pub mod funnel;
pub mod metric;
pub mod projector;
pub mod telemetry;
pub mod types;

pub use error::{HybridError, Result};
pub use funnel::{
    FUNNEL_HIDDEN_NEURONS, FUNNEL_INPUT_NEURONS, FunnelActivity, SignedSplitBankBridge,
    SparseGifHiddenLayer, TelemetryFunnel,
};
pub use telemetry::TelemetryEncoder;
pub use types::{
    CheckpointFormat, CloudModelSpec, EMBEDDING_DIM, ModelArchitectureClass, ModelConfig,
    ModelFamily, ModelOutput, ModelTarget, ProjectionMode, RoutingMode, TelemetrySnapshot,
};

/// Version of the CPU telemetry pipeline.
pub const CRATE_VERSION: &str = env!("CARGO_PKG_VERSION");
