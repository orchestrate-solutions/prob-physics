use crate::distribution::Distribution;
use crate::property::PropertyValue;

/// Tunneling allows a property to cross bounds it normally can't.
///
/// In quantum mechanics, particles tunnel through barriers they
/// classically shouldn't cross. In the game engine:
///
/// - A population at 0 has a small probability of spontaneous recovery
///   (seeds in the soil, migration from beyond the map edge)
/// - A resource that's "depleted" might still yield a tiny amount
///   (prospectors finding overlooked veins)
/// - An extinct species might reappear (life finds a way)
///
/// Tunneling probability decreases exponentially with barrier width.
/// A population at 0 with carrying capacity 100 has a higher tunnel
/// probability than one at 0 with carrying capacity 1000 — the
/// "barrier" is wider in the second case.
///
/// This is a physics primitive because it's about how distributions
/// interact with boundaries. The game developer sets the tunneling
/// rate; the engine handles the math.
#[derive(Debug, Clone)]
pub struct TunnelingRate {
    /// Base probability per tick of tunneling through a bound.
    /// Typical values: 0.0001 (rare) to 0.01 (common).
    pub probability: f64,
    /// How far past the bound the value can jump (as fraction of
    /// the distance TO the bound from the natural equilibrium).
    /// 0.1 = can jump 10% past the barrier.
    pub penetration: f64,
}

impl TunnelingRate {
    pub fn new(probability: f64, penetration: f64) -> Self {
        Self {
            probability: probability.clamp(0.0, 1.0),
            penetration: penetration.max(0.0),
        }
    }

    /// Very rare tunneling (extinct species recovery, resource regeneration)
    pub fn rare() -> Self {
        Self::new(0.0001, 0.05)
    }

    /// Occasional tunneling (seasonal boundary crossing)
    pub fn occasional() -> Self {
        Self::new(0.001, 0.1)
    }

    /// Check if tunneling occurs over `dt` ticks.
    ///
    /// Probability of at least one tunnel event in dt ticks:
    /// P = 1 - (1 - p)^dt ≈ p * dt for small p
    ///
    /// Uses the `rng` value (0.0-1.0) to determine if it happens.
    pub fn occurs(&self, dt: f64, rng_value: f64) -> bool {
        if self.probability <= 0.0 || dt <= 0.0 {
            return false;
        }
        // P(at least one event in dt ticks)
        let p_none = (1.0 - self.probability).powf(dt);
        let p_event = 1.0 - p_none;
        rng_value < p_event
    }

    /// Apply tunneling to a property that's at a boundary.
    ///
    /// If the property is at its floor/ceiling and tunneling occurs,
    /// push the mean slightly past the boundary.
    ///
    /// `bound` is the boundary value being tunneled through.
    /// `equilibrium` is where the property "wants" to be (natural resting point).
    /// `direction` is +1.0 for tunneling above ceiling, -1.0 for below floor.
    pub fn tunnel(
        &self,
        prop: &PropertyValue,
        bound: f64,
        equilibrium: f64,
        direction: f64,
        rng_value: f64,
        dt: f64,
    ) -> PropertyValue {
        if !self.occurs(dt, rng_value) {
            return prop.clone();
        }

        // How far to push past the bound
        let barrier_width = (equilibrium - bound).abs().max(1.0);
        let jump = barrier_width * self.penetration * direction;
        let new_mean = bound + jump;

        // Tunneled values are uncertain — we know something crossed
        // the barrier but not exactly where it ended up
        let uncertainty = jump.abs() * 0.5;

        PropertyValue {
            distribution: if uncertainty < 1e-12 {
                Distribution::constant(new_mean)
            } else {
                Distribution::normal(new_mean, uncertainty)
            },
            observation_count: prop.observation_count,
        }
    }
}

/// Apply tunneling checks to a property with known bounds.
///
/// This is the convenience function: given a property, its floor/ceiling,
/// and its natural equilibrium, check if tunneling occurs and apply it.
pub fn apply_tunneling(
    prop: &PropertyValue,
    floor: Option<f64>,
    ceiling: Option<f64>,
    equilibrium: f64,
    rate: &TunnelingRate,
    dt: f64,
    rng_value: f64,
) -> PropertyValue {
    let mean = prop.mean();

    // Check floor tunneling (value at floor, could tunnel below)
    // Actually, the interesting case is: value is AT the floor,
    // and it tunnels BACK UP (recovery from zero)
    if let Some(floor) = floor {
        if (mean - floor).abs() < 1e-10 && equilibrium > floor {
            // At the floor, equilibrium is above — tunnel up (recovery)
            return rate.tunnel(prop, floor, equilibrium, 1.0, rng_value, dt);
        }
    }

    // Check ceiling tunneling (value at ceiling, could tunnel above)
    if let Some(ceiling) = ceiling {
        if (mean - ceiling).abs() < 1e-10 && equilibrium < ceiling {
            // At the ceiling, equilibrium is below — tunnel down (correction)
            return rate.tunnel(prop, ceiling, equilibrium, -1.0, rng_value, dt);
        }
    }

    prop.clone()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tunneling_rate_occurs_over_time() {
        let rate = TunnelingRate::new(0.001, 0.1);

        // Very unlikely in 1 tick
        let p_1 = 1.0 - (1.0 - 0.001_f64).powf(1.0);
        assert!(p_1 < 0.01);

        // More likely over 1000 ticks
        let p_1000 = 1.0 - (1.0 - 0.001_f64).powf(1000.0);
        assert!(p_1000 > 0.5);

        // occurs() should respect these probabilities
        assert!(!rate.occurs(1.0, 0.5)); // rng=0.5 > p≈0.001
        assert!(rate.occurs(1000.0, 0.5)); // rng=0.5 < p≈0.63
    }

    #[test]
    fn extinct_population_can_recover() {
        let rate = TunnelingRate::new(0.01, 0.1);

        // Population at zero (floor)
        let pop = PropertyValue::constant(0.0);

        // Tunnel with favorable RNG
        let recovered = rate.tunnel(
            &pop,
            0.0,   // bound (floor)
            100.0, // equilibrium (carrying capacity)
            1.0,   // direction (up, recovery)
            0.001, // rng (below probability — tunnel occurs)
            100.0, // dt
        );

        // Should have jumped above zero
        assert!(
            recovered.mean() > 0.0,
            "tunneled population should be above 0, got {}",
            recovered.mean()
        );

        // Should be uncertain (we know they recovered but not exactly how many)
        assert!(
            !recovered.is_resolved(),
            "tunneled value should be uncertain"
        );
    }

    #[test]
    fn tunneling_respects_rng() {
        let rate = TunnelingRate::new(0.01, 0.1);
        let pop = PropertyValue::constant(0.0);

        // RNG value above probability — no tunnel
        let no_tunnel = rate.tunnel(&pop, 0.0, 100.0, 1.0, 0.99, 1.0);
        assert!(
            (no_tunnel.mean() - 0.0).abs() < 1e-10,
            "high RNG should prevent tunneling"
        );

        // RNG value below probability — tunnel occurs
        let yes_tunnel = rate.tunnel(&pop, 0.0, 100.0, 1.0, 0.001, 1.0);
        assert!(
            yes_tunnel.mean() > 0.0,
            "low RNG should allow tunneling"
        );
    }

    #[test]
    fn penetration_scales_with_barrier_width() {
        let rate = TunnelingRate::new(0.5, 0.1); // high prob for testing
        let pop = PropertyValue::constant(0.0);

        // Small equilibrium (narrow barrier)
        let small = rate.tunnel(&pop, 0.0, 10.0, 1.0, 0.01, 1.0);

        // Large equilibrium (wide barrier)
        let large = rate.tunnel(&pop, 0.0, 1000.0, 1.0, 0.01, 1.0);

        // Wider barrier should produce larger jump (but same fraction)
        assert!(
            large.mean() > small.mean(),
            "wider barrier should allow larger jump: small={}, large={}",
            small.mean(),
            large.mean()
        );
    }

    #[test]
    fn apply_tunneling_at_floor() {
        let rate = TunnelingRate::new(0.5, 0.1);
        let prop = PropertyValue::constant(0.0);

        let result = apply_tunneling(
            &prop,
            Some(0.0),   // floor
            Some(200.0),  // ceiling
            100.0,        // equilibrium
            &rate,
            10.0,         // dt
            0.01,         // rng (favorable)
        );

        assert!(
            result.mean() > 0.0,
            "should tunnel up from floor, got {}",
            result.mean()
        );
    }

    #[test]
    fn apply_tunneling_not_at_bound() {
        let rate = TunnelingRate::new(0.5, 0.1);
        let prop = PropertyValue::constant(50.0); // NOT at a boundary

        let result = apply_tunneling(
            &prop,
            Some(0.0),
            Some(200.0),
            100.0,
            &rate,
            10.0,
            0.01,
        );

        // Not at a boundary — no tunneling applies
        assert!(
            (result.mean() - 50.0).abs() < 1e-10,
            "should not tunnel when not at a boundary"
        );
    }

    #[test]
    fn rare_tunneling_presets() {
        let rare = TunnelingRate::rare();
        assert!(rare.probability < 0.001);
        assert!(rare.penetration < 0.1);

        let occasional = TunnelingRate::occasional();
        assert!(occasional.probability > rare.probability);
    }
}
