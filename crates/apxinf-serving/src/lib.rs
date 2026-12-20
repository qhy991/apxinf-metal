//! Local serving with one device execution owner.
mod clef_identity;
pub mod contracts;
pub mod decision;
pub mod diagnostics;
pub mod gateway;
pub mod host_pressure;
mod metrics;
pub mod native_identity;
pub mod output;
pub mod request_log;
pub mod thermal;
pub mod owned_media;
pub mod sampling;
pub mod supervisor;
mod vision_identity;

pub mod anthropic;
mod api;
mod engine;
mod error;
mod media;
pub mod protocol;
pub mod tool_calling;
mod worker;

pub use api::{router, router_with_limits, serve, serve_blocking, ApiConfig, ServeConfig};
pub use engine::{ApxInfEngineConfig, ChatEngine, EngineOutput, EngineRequest};
pub use error::ApiError;
pub use media::MediaLimits;
pub use worker::{EngineStreamEvent, WorkerClient};
