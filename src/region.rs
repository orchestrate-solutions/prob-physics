/// Unique region identifier
#[derive(Debug, Clone, Copy, Hash, Eq, PartialEq)]
pub struct RegionId(pub u64);

/// A spatial region in the world. Regions partition space for tick rate
/// calculations. The density of entities and interactions in a region
/// determines how frequently it updates.
///
/// This is the spacetime model: denser regions tick faster, just like
/// time runs differently near massive objects in general relativity.
#[derive(Debug, Clone)]
pub struct Region {
    pub id: RegionId,
    /// Number of entities currently in this region
    pub entity_count: u32,
    /// Number of active rule interactions this tick
    pub interaction_count: u32,
    /// Accumulated "mass" — sum of entity complexity/density
    pub density: f64,
    /// Bounds (min_x, min_y, min_z, max_x, max_y, max_z)
    /// For 2D games, z values are 0.
    pub bounds: (f64, f64, f64, f64, f64, f64),
    /// The last global tick at which this region was fully simulated
    pub last_simulated_tick: u64,
    /// Label for debugging
    pub label: Option<String>,
}

impl Region {
    pub fn new(id: u64, bounds: (f64, f64, f64, f64, f64, f64)) -> Self {
        Self {
            id: RegionId(id),
            entity_count: 0,
            interaction_count: 0,
            density: 0.0,
            bounds,
            last_simulated_tick: 0,
            label: None,
        }
    }

    /// Create a 2D region (z is unused)
    pub fn new_2d(id: u64, min_x: f64, min_y: f64, max_x: f64, max_y: f64) -> Self {
        Self::new(id, (min_x, min_y, 0.0, max_x, max_y, 0.0))
    }

    /// Is a point inside this region?
    pub fn contains(&self, x: f64, y: f64, z: f64) -> bool {
        let (min_x, min_y, min_z, max_x, max_y, max_z) = self.bounds;
        x >= min_x && x <= max_x && y >= min_y && y <= max_y && z >= min_z && z <= max_z
    }

    /// 2D containment check
    pub fn contains_2d(&self, x: f64, y: f64) -> bool {
        self.contains(x, y, 0.0)
    }

    /// Volume of this region
    pub fn volume(&self) -> f64 {
        let (min_x, min_y, min_z, max_x, max_y, max_z) = self.bounds;
        let dx = (max_x - min_x).max(1.0); // 2D regions have z extent of 1
        let dy = (max_y - min_y).max(1.0);
        let dz = if max_z == min_z { 1.0 } else { max_z - min_z };
        dx * dy * dz
    }

    /// How many ticks behind is this region?
    pub fn ticks_behind(&self, global_tick: u64) -> u64 {
        global_tick.saturating_sub(self.last_simulated_tick)
    }

    /// Update entity/interaction counts for this tick
    pub fn update_density(&mut self, entities: u32, interactions: u32) {
        self.entity_count = entities;
        self.interaction_count = interactions;
        // Density is entities per unit volume
        let vol = self.volume();
        self.density = entities as f64 / vol;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn region_2d_containment() {
        let r = Region::new_2d(0, 0.0, 0.0, 10.0, 10.0);
        assert!(r.contains_2d(5.0, 5.0));
        assert!(r.contains_2d(0.0, 0.0));
        assert!(r.contains_2d(10.0, 10.0));
        assert!(!r.contains_2d(-1.0, 5.0));
        assert!(!r.contains_2d(5.0, 11.0));
    }

    #[test]
    fn ticks_behind_calculation() {
        let mut r = Region::new_2d(0, 0.0, 0.0, 10.0, 10.0);
        r.last_simulated_tick = 95;
        assert_eq!(r.ticks_behind(100), 5);
        assert_eq!(r.ticks_behind(95), 0);
    }

    #[test]
    fn density_calculation() {
        let mut r = Region::new_2d(0, 0.0, 0.0, 10.0, 10.0);
        // Volume = 10 * 10 * 1 = 100
        r.update_density(50, 200);
        assert_eq!(r.entity_count, 50);
        assert_eq!(r.interaction_count, 200);
        assert!((r.density - 0.5).abs() < 1e-10); // 50/100
    }
}
