// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! LoRA integration with frontend discovery, metrics, and event transport.

pub use dynamo_lora::*;
pub(crate) mod catalog;
pub(crate) mod host;
pub(crate) use host::LoraHost;
pub mod metrics;
pub use metrics::{controller_metrics, register_lora_allocation_metrics};
pub(crate) mod demand;
pub(crate) mod runtime_errors;

#[cfg(test)]
mod metrics_tests;
