//! prob-physics — Probabilistic physics library
//!
//! Physics where uncertainty is the natural state and precision costs energy.
//! Distributions are first-class values. Objects are chunks that split on damage
//! and merge on convergence. Rules self-wire based on what they observe/affect.

pub mod distribution;
pub mod chunk;
pub mod entanglement;
pub mod property;
pub mod projection;
pub mod region;
pub mod rule;
pub mod spacetime;
pub mod topology;
pub mod tunneling;

pub use distribution::Distribution;
pub use chunk::{Chunk, ChunkId};
pub use entanglement::{Entanglement, EntanglementSet};
pub use property::{PropertyId, PropertyValue};
pub use rule::{Rule, RuleId, Trigger, Effect};
pub use region::{Region, RegionId};
pub use projection::{Drift, ObservationZone, Projection};
pub use spacetime::TickRate;
pub use topology::{Edge, Topology, PositionCloud};
pub use tunneling::{TunnelingRate, apply_tunneling};
