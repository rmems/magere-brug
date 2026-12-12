// SPDX-License-Identifier: Apache-2.0 OR MIT
//! # magere-grok-process
//!
//! Tensor selection, precision policies and quantization helpers for Grok-1.

pub mod artifact;
pub mod error;
pub mod manifest;
pub mod precision;
pub mod quantizer;
pub mod selection;
pub mod types;

pub use error::{GrokProcessError, Result};
pub use types::{InputFormat, QuantizeConfig, TensorPrecision};
