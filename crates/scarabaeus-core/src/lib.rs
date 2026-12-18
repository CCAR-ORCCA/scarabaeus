// SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
// SPDX-License-Identifier: ISC

//! Scarabaeus Core
//!
//! Scarabaeus Rust core. Python bindings in `scarabaeus-ext`

// integration
pub mod ias15;
pub mod integration_event;
pub use ias15::IAS15;
pub use integration_event::IntegrationEvent;

pub mod ephemeris_cache;
pub use ephemeris_cache::EphemerisCache;

// dynamics
pub mod spherical_harmonics;
pub use spherical_harmonics::SphericalHarmonics;

pub mod nplate_srp;
pub use nplate_srp::NPlateSRP;

pub mod polyhedron_gravity;
pub use polyhedron_gravity::PolyhedronGravity;

pub mod polyhedron_harmonics;
pub use polyhedron_harmonics::PolyhedronHarmonics;

// units
pub mod units;