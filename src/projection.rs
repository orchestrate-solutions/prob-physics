use crate::distribution::Distribution;
use crate::property::PropertyValue;

/// A drift describes how a property changes over time, even when unobserved.
///
/// Instead of ticking N times, we project the distribution forward:
/// - mean shifts by `rate * dt`
/// - uncertainty grows by `noise * sqrt(dt)` (random walk)
/// - value is clamped to `[floor, ceiling]` if set
///
/// This is the core of "don't simulate what nobody's watching."
/// 20 years of unobserved forest? One projection call, O(1).
#[derive(Debug, Clone)]
pub struct Drift {
    /// How fast the mean changes per tick (can be negative)
    pub rate: f64,
    /// How fast uncertainty grows per tick (noise accumulation)
    pub noise: f64,
    /// Minimum possible value (e.g., population can't go below 0)
    pub floor: Option<f64>,
    /// Maximum possible value (e.g., health can't exceed 100)
    pub ceiling: Option<f64>,
}

impl Drift {
    pub fn new(rate: f64, noise: f64) -> Self {
        Self {
            rate,
            noise,
            floor: None,
            ceiling: None,
        }
    }

    pub fn with_floor(mut self, floor: f64) -> Self {
        self.floor = Some(floor);
        self
    }

    pub fn with_ceiling(mut self, ceiling: f64) -> Self {
        self.ceiling = Some(ceiling);
        self
    }

    pub fn with_bounds(mut self, floor: f64, ceiling: f64) -> Self {
        self.floor = Some(floor);
        self.ceiling = Some(ceiling);
        self
    }

    /// Project a distribution forward by `dt` ticks.
    ///
    /// Mean shifts linearly: `mean' = mean + rate * dt`
    /// Uncertainty grows as sqrt(t): `σ' = sqrt(σ² + noise² * dt)`
    ///
    /// This is O(1) regardless of dt. 20 years = same cost as 1 tick.
    pub fn project(&self, dist: &Distribution, dt: f64) -> Distribution {
        if dt <= 0.0 {
            return dist.clone();
        }

        let new_mean = dist.mean() + self.rate * dt;
        let old_variance = dist.variance();
        let added_variance = self.noise * self.noise * dt;
        let new_std_dev = (old_variance + added_variance).sqrt();

        // Clamp mean to bounds
        let clamped_mean = self.clamp(new_mean);

        if new_std_dev < 1e-12 {
            Distribution::constant(clamped_mean)
        } else {
            Distribution::normal(clamped_mean, new_std_dev)
        }
    }

    /// Project a PropertyValue forward, preserving observation history
    pub fn project_property(&self, prop: &PropertyValue, dt: f64) -> PropertyValue {
        let new_dist = self.project(&prop.distribution, dt);
        PropertyValue {
            distribution: new_dist,
            observation_count: prop.observation_count,
        }
    }

    fn clamp(&self, value: f64) -> f64 {
        let mut v = value;
        if let Some(floor) = self.floor {
            v = v.max(floor);
        }
        if let Some(ceiling) = self.ceiling {
            v = v.min(ceiling);
        }
        v
    }
}

/// An observation zone represents the "bubble of resolution" around an observer.
///
/// When someone is present, they collapse distributions within their radius.
/// Things close to them are fully resolved (particle). Things at the edge
/// have reduced uncertainty. Things beyond the radius stay probabilistic (wave).
///
/// A resident creates a permanent observation zone.
/// A visitor creates a temporary one.
/// Nobody = no zone = pure wave.
#[derive(Debug, Clone)]
pub struct ObservationZone {
    /// Center of the zone (observer's position)
    pub x: f64,
    pub y: f64,
    /// Maximum radius of observation effect
    pub radius: f64,
    /// How many ticks this observer has been present
    pub duration: u64,
    /// Observation intensity: 1.0 = full collapse at center, less = partial
    pub intensity: f64,
}

impl ObservationZone {
    pub fn new(x: f64, y: f64, radius: f64) -> Self {
        Self {
            x,
            y,
            radius,
            intensity: 1.0,
            duration: 0,
        }
    }

    pub fn with_duration(mut self, ticks: u64) -> Self {
        self.duration = ticks;
        self
    }

    pub fn with_intensity(mut self, intensity: f64) -> Self {
        self.intensity = intensity.clamp(0.0, 1.0);
        self
    }

    /// Calculate observation strength at a given point.
    ///
    /// Returns a value from 0.0 (no observation) to 1.0 (full collapse).
    /// Falls off with distance² (inverse square law, like light/gravity).
    pub fn strength_at(&self, px: f64, py: f64) -> f64 {
        let dx = px - self.x;
        let dy = py - self.y;
        let dist = (dx * dx + dy * dy).sqrt();

        if dist >= self.radius {
            return 0.0;
        }

        // Linear falloff from center to edge, scaled by intensity
        let falloff = 1.0 - (dist / self.radius);
        falloff * self.intensity
    }

    /// Apply observation to a property at a given distance.
    ///
    /// Strength 1.0 = full collapse (Constant).
    /// Strength 0.5 = tighten by 50%.
    /// Strength 0.0 = no effect.
    pub fn apply_to_property(
        &self,
        prop: &PropertyValue,
        px: f64,
        py: f64,
        rng: &mut impl FnMut() -> f64,
    ) -> PropertyValue {
        let strength = self.strength_at(px, py);

        if strength <= 0.0 {
            return prop.clone();
        }

        let mut result = prop.clone();
        if strength >= 0.99 {
            // Full collapse — like the observer is right here
            result.observe(rng);
        } else {
            // Partial observation — reduce uncertainty proportional to strength
            // tighten(0.5) means uncertainty reduced to 50% of original
            let tighten_factor = 1.0 - strength;
            result.refine(tighten_factor);
        }
        result
    }
}

/// Project an entire ecosystem forward in time.
///
/// This is the "catch-up" operation. When someone enters an unobserved region,
/// we project all properties forward using their drift rules, then apply
/// the observation zone to resolve what the observer can see.
#[derive(Debug, Clone)]
pub struct Projection {
    pub drifts: Vec<(String, Drift)>,
}

impl Projection {
    pub fn new() -> Self {
        Self { drifts: Vec::new() }
    }

    /// Register a drift rule for a named property.
    /// If a drift already exists for this property, it is REPLACED.
    pub fn add_drift(&mut self, property: &str, drift: Drift) {
        // Remove existing drift for this property (override pattern)
        self.drifts.retain(|(n, _)| n != property);
        self.drifts.push((property.to_string(), drift));
    }

    /// Project all registered properties forward by dt ticks
    pub fn project_all(
        &self,
        properties: &mut Vec<(String, PropertyValue)>,
        dt: f64,
    ) {
        for (name, prop) in properties.iter_mut() {
            if let Some((_, drift)) = self.drifts.iter().find(|(n, _)| n == name) {
                *prop = drift.project_property(prop, dt);
            } else {
                // Properties without drift rules still accumulate uncertainty
                // over time (we know less about them, not more)
                let passive_drift = Drift::new(0.0, 0.01); // tiny noise growth
                *prop = passive_drift.project_property(prop, dt);
            }
        }
    }

    /// Project forward, then apply an observation zone
    pub fn project_and_observe(
        &self,
        properties: &mut Vec<(String, PropertyValue)>,
        dt: f64,
        zone: &ObservationZone,
        prop_x: f64,
        prop_y: f64,
        rng: &mut impl FnMut() -> f64,
    ) {
        // First project forward
        self.project_all(properties, dt);
        // Then apply observation
        for (_name, prop) in properties.iter_mut() {
            *prop = zone.apply_to_property(prop, prop_x, prop_y, rng);
        }
    }
}

impl Default for Projection {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn deterministic_rng() -> impl FnMut() -> f64 {
        let mut counter = 0u64;
        move || {
            counter += 1;
            ((counter as f64 * 2654435761.0) % (1u64 << 32) as f64)
                / (1u64 << 32) as f64
        }
    }

    // ─── Drift Tests ───

    #[test]
    fn drift_shifts_mean_linearly() {
        let drift = Drift::new(0.1, 0.0); // pure drift, no noise
        let d = Distribution::constant(10.0);
        let projected = drift.project(&d, 100.0);
        assert_eq!(projected.mean(), 20.0); // 10 + 0.1 * 100
    }

    #[test]
    fn drift_grows_uncertainty_as_sqrt_t() {
        let drift = Drift::new(0.0, 1.0); // pure noise, no drift
        let d = Distribution::constant(10.0);

        let p10 = drift.project(&d, 10.0);
        let p100 = drift.project(&d, 100.0);

        // σ = noise * sqrt(t), so σ(100) / σ(10) ≈ sqrt(10) ≈ 3.16
        let ratio = p100.std_dev() / p10.std_dev();
        assert!((ratio - 10.0_f64.sqrt()).abs() < 0.01);
    }

    #[test]
    fn drift_respects_floor() {
        let drift = Drift::new(-1.0, 0.0).with_floor(0.0);
        let d = Distribution::constant(5.0);
        let projected = drift.project(&d, 100.0);
        // Would be 5 - 100 = -95, but floor clamps to 0
        assert_eq!(projected.mean(), 0.0);
    }

    #[test]
    fn drift_respects_ceiling() {
        let drift = Drift::new(1.0, 0.0).with_ceiling(100.0);
        let d = Distribution::constant(90.0);
        let projected = drift.project(&d, 50.0);
        assert_eq!(projected.mean(), 100.0);
    }

    #[test]
    fn zero_dt_returns_unchanged() {
        let drift = Drift::new(5.0, 5.0);
        let d = Distribution::normal(10.0, 2.0);
        let projected = drift.project(&d, 0.0);
        assert_eq!(projected.mean(), 10.0);
        assert_eq!(projected.std_dev(), 2.0);
    }

    // ─── Observation Zone Tests ───

    #[test]
    fn observation_strength_at_center() {
        let zone = ObservationZone::new(5.0, 5.0, 10.0);
        assert!((zone.strength_at(5.0, 5.0) - 1.0).abs() < 1e-10);
    }

    #[test]
    fn observation_strength_at_edge() {
        let zone = ObservationZone::new(5.0, 5.0, 10.0);
        assert_eq!(zone.strength_at(15.0, 5.0), 0.0); // exactly at radius
    }

    #[test]
    fn observation_strength_beyond_radius() {
        let zone = ObservationZone::new(0.0, 0.0, 5.0);
        assert_eq!(zone.strength_at(10.0, 0.0), 0.0);
    }

    #[test]
    fn observation_strength_falls_off_with_distance() {
        let zone = ObservationZone::new(0.0, 0.0, 10.0);
        let near = zone.strength_at(2.0, 0.0);
        let far = zone.strength_at(8.0, 0.0);
        assert!(near > far);
    }

    #[test]
    fn full_collapse_at_center() {
        let zone = ObservationZone::new(0.0, 0.0, 10.0);
        let prop = PropertyValue::probabilistic(50.0, 10.0);
        let mut rng = deterministic_rng();

        let observed = zone.apply_to_property(&prop, 0.0, 0.0, &mut rng);
        assert!(observed.is_resolved());
    }

    #[test]
    fn partial_observation_reduces_uncertainty() {
        let zone = ObservationZone::new(0.0, 0.0, 10.0);
        let prop = PropertyValue::probabilistic(50.0, 10.0);
        let mut rng = deterministic_rng();

        // At distance 5 (halfway), strength = 0.5, tighten factor = 0.5
        let observed = zone.apply_to_property(&prop, 5.0, 0.0, &mut rng);
        assert!(!observed.is_resolved()); // not fully collapsed
        assert!(observed.distribution.std_dev() < prop.distribution.std_dev());
    }

    #[test]
    fn no_effect_beyond_radius() {
        let zone = ObservationZone::new(0.0, 0.0, 5.0);
        let prop = PropertyValue::probabilistic(50.0, 10.0);
        let mut rng = deterministic_rng();

        let observed = zone.apply_to_property(&prop, 20.0, 0.0, &mut rng);
        assert_eq!(observed.distribution.std_dev(), 10.0); // unchanged
    }

    // ─── Projection Tests ───

    #[test]
    fn projection_applies_registered_drifts() {
        let mut proj = Projection::new();
        proj.add_drift("population", Drift::new(0.5, 0.1).with_floor(0.0));
        proj.add_drift("tree_coverage", Drift::new(0.01, 0.005));

        let mut props = vec![
            ("population".to_string(), PropertyValue::constant(30.0)),
            ("tree_coverage".to_string(), PropertyValue::probabilistic(0.6, 0.05)),
        ];

        proj.project_all(&mut props, 100.0);

        // population: 30 + 0.5 * 100 = 80
        assert!((props[0].1.mean() - 80.0).abs() < 1e-10);
        // tree_coverage: 0.6 + 0.01 * 100 = 1.6
        assert!((props[1].1.mean() - 1.6).abs() < 0.01);
        // Both should have increased uncertainty
        assert!(!props[0].1.is_resolved());
        assert!(props[1].1.distribution.std_dev() > 0.05);
    }

    #[test]
    fn unregistered_properties_get_passive_noise() {
        let proj = Projection::new(); // no drifts registered

        let mut props = vec![
            ("mystery".to_string(), PropertyValue::constant(42.0)),
        ];

        proj.project_all(&mut props, 1000.0);

        // Mean unchanged (no drift rate)
        assert_eq!(props[0].1.mean(), 42.0);
        // But uncertainty grew (passive noise)
        assert!(!props[0].1.is_resolved());
    }
}
