use crate::Distribution;

/// Unique identifier for a property type (e.g., "hardness", "temperature", "radioactivity").
/// Game developers register these; the engine matches rules to properties.
#[derive(Debug, Clone, Hash, Eq, PartialEq, Ord, PartialOrd)]
pub struct PropertyId(pub String);

impl PropertyId {
    pub fn new(name: &str) -> Self {
        PropertyId(name.to_string())
    }
}

impl From<&str> for PropertyId {
    fn from(s: &str) -> Self {
        PropertyId::new(s)
    }
}

/// A property value — either probabilistic (wave) or collapsed (particle).
#[derive(Debug, Clone)]
pub struct PropertyValue {
    /// The distribution describing this property
    pub distribution: Distribution,
    /// How many times this value has been observed/sampled
    pub observation_count: u32,
}

impl PropertyValue {
    pub fn new(distribution: Distribution) -> Self {
        Self {
            distribution,
            observation_count: 0,
        }
    }

    pub fn constant(value: f64) -> Self {
        Self::new(Distribution::constant(value))
    }

    pub fn probabilistic(mean: f64, std_dev: f64) -> Self {
        Self::new(Distribution::normal(mean, std_dev))
    }

    /// Get the expected value without collapsing
    pub fn mean(&self) -> f64 {
        self.distribution.mean()
    }

    /// Is this value fully known?
    pub fn is_resolved(&self) -> bool {
        self.distribution.is_collapsed()
    }

    /// How uncertain is this value? 0 = certain, higher = more uncertain
    pub fn uncertainty(&self) -> f64 {
        self.distribution.entropy()
    }

    /// Observe: collapse the distribution to a specific value.
    /// This is measurement — irreversible, like looking at the electron.
    pub fn observe(&mut self, rng: &mut impl FnMut() -> f64) -> f64 {
        let value = self.distribution.sample(rng);
        self.distribution = Distribution::constant(value);
        self.observation_count += 1;
        value
    }

    /// Tighten uncertainty without fully collapsing.
    /// Like a partial inspection — you learn something but not everything.
    pub fn refine(&mut self, factor: f64) {
        self.distribution = self.distribution.tighten(factor);
        self.observation_count += 1;
    }

    /// Apply a delta (e.g., damage reduces hardness).
    /// Works on distributions directly — no collapse needed.
    pub fn apply_delta(&mut self, delta: &Distribution) {
        self.distribution = self.distribution.add(delta);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constant_property_is_resolved() {
        let p = PropertyValue::constant(7.5);
        assert!(p.is_resolved());
        assert_eq!(p.mean(), 7.5);
        assert_eq!(p.uncertainty(), 0.0);
    }

    #[test]
    fn probabilistic_property_not_resolved() {
        let p = PropertyValue::probabilistic(7.5, 1.0);
        assert!(!p.is_resolved());
        assert_eq!(p.mean(), 7.5);
        assert!(p.uncertainty() > 0.0);
    }

    #[test]
    fn observe_collapses_to_constant() {
        let mut p = PropertyValue::probabilistic(10.0, 2.0);
        let mut rng = || 0.5;
        let value = p.observe(&mut rng);
        assert!(p.is_resolved());
        assert_eq!(p.mean(), value);
        assert_eq!(p.observation_count, 1);
    }

    #[test]
    fn refine_reduces_uncertainty() {
        let mut p = PropertyValue::probabilistic(10.0, 4.0);
        let before = p.uncertainty();
        p.refine(0.5);
        assert!(p.uncertainty() < before);
        assert!(!p.is_resolved()); // still probabilistic
    }

    #[test]
    fn apply_delta_combines_distributions() {
        let mut p = PropertyValue::constant(10.0);
        p.apply_delta(&Distribution::constant(-2.0));
        assert_eq!(p.mean(), 8.0);
    }
}
