use crate::region::Region;

/// Tick rate configuration for the spacetime model.
///
/// The closer you are to "a lot of stuff" (entities, interactions, density),
/// the quicker your tick rate. Empty regions tick slowly. Dense regions tick
/// rapidly. This emerges naturally from physics — more interactions need
/// more frequent evaluation — and mirrors actual spacetime: clocks near
/// massive objects run differently than clocks in deep space.
#[derive(Debug, Clone)]
pub struct TickRate {
    /// Base tick rate for empty space (minimum updates per global tick)
    pub base_rate: f64,
    /// Maximum tick rate (cap to prevent runaway computation)
    pub max_rate: f64,
    /// How strongly density affects tick rate (sensitivity)
    pub density_factor: f64,
    /// How strongly interaction count affects tick rate
    pub interaction_factor: f64,
}

impl Default for TickRate {
    fn default() -> Self {
        Self {
            base_rate: 0.1,       // empty regions: update once every 10 global ticks
            max_rate: 20.0,       // densest regions: 20 sub-ticks per global tick
            density_factor: 2.0,  // moderate density sensitivity
            interaction_factor: 0.5, // interactions contribute but less than density
        }
    }
}

impl TickRate {
    /// Calculate how many sub-ticks a region should run per global tick.
    ///
    /// Returns a float — the engine rounds as needed. A value of 0.1 means
    /// "run this region once every 10 global ticks." A value of 5.0 means
    /// "run this region 5 times per global tick."
    pub fn compute(&self, region: &Region) -> f64 {
        let density_contrib = region.density * self.density_factor;
        let interaction_contrib = region.interaction_count as f64 * self.interaction_factor;

        let raw_rate = self.base_rate + density_contrib + interaction_contrib;
        raw_rate.min(self.max_rate).max(self.base_rate)
    }

    /// Should this region be simulated on this global tick?
    ///
    /// For rates < 1.0, we use the tick number to determine if this is
    /// an "update tick" for this region. Rate of 0.1 means update on
    /// every 10th tick. Rate of 0.5 means every other tick.
    pub fn should_tick(&self, region: &Region, global_tick: u64) -> bool {
        let rate = self.compute(region);
        if rate >= 1.0 {
            true // always tick
        } else {
            // Tick every (1/rate) global ticks
            let interval = (1.0 / rate).ceil() as u64;
            if interval == 0 {
                return true;
            }
            global_tick % interval == 0
        }
    }

    /// How many sub-ticks should this region run on this global tick?
    ///
    /// Returns 0 if the region should skip this tick.
    pub fn sub_ticks(&self, region: &Region, global_tick: u64) -> u32 {
        if !self.should_tick(region, global_tick) {
            return 0;
        }
        let rate = self.compute(region);
        if rate <= 1.0 {
            1 // when it does tick, it runs once
        } else {
            rate.round() as u32
        }
    }

    /// When a region hasn't been simulated in a while and someone queries it,
    /// calculate how many catch-up ticks it needs.
    ///
    /// This is the "lazy evaluation" / "observation forces resolution" pattern.
    /// The region was in superposition (probabilistic) and now must resolve.
    pub fn catch_up_ticks(&self, region: &Region, global_tick: u64) -> u64 {
        let behind = region.ticks_behind(global_tick);
        if behind == 0 {
            return 0;
        }
        // For low-density regions, we can catch up probabilistically (fast)
        // For high-density regions, we need more precise catch-up
        let rate = self.compute(region);
        if rate < 1.0 {
            // Low density: catch up in bulk (probabilistic fast-forward)
            // Just run the number of ticks we would have run
            let interval = (1.0 / rate).ceil() as u64;
            behind / interval.max(1)
        } else {
            // High density: catch up precisely
            behind * rate.round() as u64
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn empty_region() -> Region {
        let mut r = Region::new_2d(0, 0.0, 0.0, 100.0, 100.0);
        r.update_density(0, 0);
        r
    }

    fn dense_region() -> Region {
        let mut r = Region::new_2d(1, 0.0, 0.0, 10.0, 10.0);
        r.update_density(50, 200);
        r
    }

    fn medium_region() -> Region {
        let mut r = Region::new_2d(2, 0.0, 0.0, 20.0, 20.0);
        r.update_density(10, 5);
        r
    }

    #[test]
    fn empty_region_ticks_slowly() {
        let config = TickRate::default();
        let region = empty_region();
        let rate = config.compute(&region);
        assert_eq!(rate, config.base_rate);
    }

    #[test]
    fn dense_region_ticks_faster() {
        let config = TickRate::default();
        let empty = empty_region();
        let dense = dense_region();

        let empty_rate = config.compute(&empty);
        let dense_rate = config.compute(&dense);
        assert!(dense_rate > empty_rate);
    }

    #[test]
    fn rate_is_capped() {
        let config = TickRate::default();
        let dense = dense_region();
        let rate = config.compute(&dense);
        assert!(rate <= config.max_rate);
    }

    #[test]
    fn slow_region_skips_ticks() {
        let config = TickRate::default();
        let region = empty_region();
        // base_rate = 0.1, so should tick every 10th tick
        let ticks_with_sim: Vec<u64> = (0..20)
            .filter(|t| config.should_tick(&region, *t))
            .collect();
        // Should tick roughly every 10 ticks
        assert!(ticks_with_sim.len() <= 3); // 0, 10, 20 → but 20 not included
    }

    #[test]
    fn dense_region_always_ticks() {
        let config = TickRate::default();
        let region = dense_region();
        for t in 0..10 {
            assert!(config.should_tick(&region, t));
        }
    }

    #[test]
    fn sub_ticks_for_dense_region() {
        let config = TickRate::default();
        let region = dense_region();
        let subs = config.sub_ticks(&region, 0);
        assert!(subs > 1, "dense region should have multiple sub-ticks");
    }

    #[test]
    fn catch_up_when_behind() {
        let config = TickRate::default();
        let mut region = medium_region();
        region.last_simulated_tick = 0;

        let catch_up = config.catch_up_ticks(&region, 100);
        assert!(catch_up > 0, "should need catch-up ticks");
    }

    #[test]
    fn no_catch_up_when_current() {
        let config = TickRate::default();
        let mut region = medium_region();
        region.last_simulated_tick = 100;
        assert_eq!(config.catch_up_ticks(&region, 100), 0);
    }
}
