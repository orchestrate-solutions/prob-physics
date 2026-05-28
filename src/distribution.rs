/// A probability distribution as a first-class value.
///
/// Instead of `hardness: f64 = 7.5`, store `hardness: Distribution`.
/// Operations on distributions are O(1). Sampling (collapsing to a value)
/// is the expensive, irreversible step — like quantum measurement.
#[derive(Debug, Clone, PartialEq)]
pub enum Distribution {
    /// Known exactly — post-collapse or designer-specified
    Constant(f64),

    /// Bell curve — most physical properties
    Normal { mean: f64, std_dev: f64 },

    /// Equally likely in range — uniform heating, random placement
    Uniform { min: f64, max: f64 },
}

impl Distribution {
    // ── Constructors ──

    pub fn constant(value: f64) -> Self {
        Distribution::Constant(value)
    }

    pub fn normal(mean: f64, std_dev: f64) -> Self {
        Distribution::Normal { mean, std_dev }
    }

    pub fn uniform(min: f64, max: f64) -> Self {
        Distribution::Uniform { min, max }
    }

    // ── Cheap queries (no collapse) ──

    /// Expected value — always O(1)
    pub fn mean(&self) -> f64 {
        match self {
            Distribution::Constant(v) => *v,
            Distribution::Normal { mean, .. } => *mean,
            Distribution::Uniform { min, max } => (min + max) / 2.0,
        }
    }

    /// Variance — how uncertain is this value?
    pub fn variance(&self) -> f64 {
        match self {
            Distribution::Constant(_) => 0.0,
            Distribution::Normal { std_dev, .. } => std_dev * std_dev,
            Distribution::Uniform { min, max } => {
                let range = max - min;
                (range * range) / 12.0
            }
        }
    }

    /// Standard deviation
    pub fn std_dev(&self) -> f64 {
        self.variance().sqrt()
    }

    /// Shannon entropy in bits — higher = more uncertain
    pub fn entropy(&self) -> f64 {
        match self {
            Distribution::Constant(_) => 0.0,
            Distribution::Normal { std_dev, .. } => {
                // H = 0.5 * ln(2πe * σ²)
                0.5 * (2.0 * std::f64::consts::PI * std::f64::consts::E * std_dev * std_dev).ln()
            }
            Distribution::Uniform { min, max } => {
                let range = max - min;
                if range <= 0.0 {
                    0.0
                } else {
                    range.ln()
                }
            }
        }
    }

    /// Is this value fully resolved (no uncertainty)?
    pub fn is_collapsed(&self) -> bool {
        matches!(self, Distribution::Constant(_))
    }

    // ── Cheap combination (no collapse) ──

    /// Add two independent distributions: Z = X + Y
    pub fn add(&self, other: &Distribution) -> Distribution {
        match (self, other) {
            (Distribution::Constant(a), Distribution::Constant(b)) => {
                Distribution::Constant(a + b)
            }
            // Normal + Normal = Normal (if independent)
            (
                Distribution::Normal { mean: m1, std_dev: s1 },
                Distribution::Normal { mean: m2, std_dev: s2 },
            ) => Distribution::Normal {
                mean: m1 + m2,
                std_dev: (s1 * s1 + s2 * s2).sqrt(),
            },
            // Fallback: approximate as normal using CLT
            _ => {
                let mean = self.mean() + other.mean();
                let var = self.variance() + other.variance();
                if var == 0.0 {
                    Distribution::Constant(mean)
                } else {
                    Distribution::Normal {
                        mean,
                        std_dev: var.sqrt(),
                    }
                }
            }
        }
    }

    /// Scale distribution: Z = k * X
    pub fn scale(&self, factor: f64) -> Distribution {
        match self {
            Distribution::Constant(v) => Distribution::Constant(v * factor),
            Distribution::Normal { mean, std_dev } => Distribution::Normal {
                mean: mean * factor,
                std_dev: std_dev * factor.abs(),
            },
            Distribution::Uniform { min, max } => {
                let a = min * factor;
                let b = max * factor;
                Distribution::Uniform {
                    min: a.min(b),
                    max: a.max(b),
                }
            }
        }
    }

    /// Shift distribution: Z = X + k
    pub fn shift(&self, delta: f64) -> Distribution {
        match self {
            Distribution::Constant(v) => Distribution::Constant(v + delta),
            Distribution::Normal { mean, std_dev } => Distribution::Normal {
                mean: mean + delta,
                std_dev: *std_dev,
            },
            Distribution::Uniform { min, max } => Distribution::Uniform {
                min: min + delta,
                max: max + delta,
            },
        }
    }

    // ── Expensive: collapse (observation / measurement) ──

    /// Sample a specific value from the distribution.
    /// This is the "measurement" — after this, the distribution is gone
    /// and you have a concrete number. Use sparingly.
    pub fn sample(&self, rng: &mut impl FnMut() -> f64) -> f64 {
        match self {
            Distribution::Constant(v) => *v,
            Distribution::Normal { mean, std_dev } => {
                // Box-Muller transform using the provided RNG
                let u1 = rng();
                let u2 = rng();
                let z = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos();
                mean + std_dev * z
            }
            Distribution::Uniform { min, max } => {
                let u = rng();
                min + u * (max - min)
            }
        }
    }

    /// Collapse: sample and return a Constant distribution.
    /// The uncertainty is destroyed — this is irreversible.
    pub fn collapse(&self, rng: &mut impl FnMut() -> f64) -> Distribution {
        Distribution::Constant(self.sample(rng))
    }

    /// Tighten: reduce uncertainty by a factor (0..1).
    /// Like a partial measurement — you learned something but not everything.
    pub fn tighten(&self, factor: f64) -> Distribution {
        let factor = factor.clamp(0.0, 1.0);
        match self {
            Distribution::Constant(v) => Distribution::Constant(*v),
            Distribution::Normal { mean, std_dev } => Distribution::Normal {
                mean: *mean,
                std_dev: std_dev * factor,
            },
            Distribution::Uniform { min, max } => {
                let mid = (min + max) / 2.0;
                let half = (max - min) / 2.0 * factor;
                Distribution::Uniform {
                    min: mid - half,
                    max: mid + half,
                }
            }
        }
    }
}

impl Default for Distribution {
    fn default() -> Self {
        Distribution::Constant(0.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constant_has_zero_variance() {
        let d = Distribution::constant(5.0);
        assert_eq!(d.mean(), 5.0);
        assert_eq!(d.variance(), 0.0);
        assert!(d.is_collapsed());
    }

    #[test]
    fn normal_mean_and_variance() {
        let d = Distribution::normal(10.0, 2.0);
        assert_eq!(d.mean(), 10.0);
        assert_eq!(d.variance(), 4.0);
        assert!(!d.is_collapsed());
    }

    #[test]
    fn uniform_mean_and_variance() {
        let d = Distribution::uniform(0.0, 12.0);
        assert_eq!(d.mean(), 6.0);
        assert_eq!(d.variance(), 12.0); // (12²)/12 = 12
        assert!(!d.is_collapsed());
    }

    #[test]
    fn add_constants() {
        let a = Distribution::constant(3.0);
        let b = Distribution::constant(4.0);
        let c = a.add(&b);
        assert_eq!(c.mean(), 7.0);
        assert!(c.is_collapsed());
    }

    #[test]
    fn add_normals() {
        let a = Distribution::normal(10.0, 2.0);
        let b = Distribution::normal(5.0, 1.0);
        let c = a.add(&b);
        assert_eq!(c.mean(), 15.0);
        // variance adds: 4 + 1 = 5, std_dev = sqrt(5)
        let expected_sd = 5.0_f64.sqrt();
        match c {
            Distribution::Normal { std_dev, .. } => {
                assert!((std_dev - expected_sd).abs() < 1e-10);
            }
            _ => panic!("expected Normal"),
        }
    }

    #[test]
    fn scale_distribution() {
        let d = Distribution::normal(10.0, 2.0);
        let scaled = d.scale(3.0);
        assert_eq!(scaled.mean(), 30.0);
        match scaled {
            Distribution::Normal { std_dev, .. } => assert_eq!(std_dev, 6.0),
            _ => panic!("expected Normal"),
        }
    }

    #[test]
    fn shift_distribution() {
        let d = Distribution::uniform(0.0, 10.0);
        let shifted = d.shift(5.0);
        assert_eq!(shifted.mean(), 10.0);
        match shifted {
            Distribution::Uniform { min, max } => {
                assert_eq!(min, 5.0);
                assert_eq!(max, 15.0);
            }
            _ => panic!("expected Uniform"),
        }
    }

    #[test]
    fn collapse_produces_constant() {
        let d = Distribution::normal(10.0, 2.0);
        let mut counter = 0u64;
        let mut rng = || {
            counter += 1;
            // Deterministic "random" for testing
            (counter as f64 * 0.3) % 1.0
        };
        let collapsed = d.collapse(&mut rng);
        assert!(collapsed.is_collapsed());
        assert_eq!(collapsed.variance(), 0.0);
    }

    #[test]
    fn tighten_reduces_uncertainty() {
        let d = Distribution::normal(10.0, 4.0);
        let tightened = d.tighten(0.5);
        assert_eq!(tightened.mean(), 10.0);
        match tightened {
            Distribution::Normal { std_dev, .. } => assert_eq!(std_dev, 2.0),
            _ => panic!("expected Normal"),
        }
    }

    #[test]
    fn constant_entropy_is_zero() {
        assert_eq!(Distribution::constant(5.0).entropy(), 0.0);
    }

    #[test]
    fn normal_entropy_increases_with_stddev() {
        let narrow = Distribution::normal(0.0, 1.0);
        let wide = Distribution::normal(0.0, 10.0);
        assert!(wide.entropy() > narrow.entropy());
    }

    #[test]
    fn sample_uniform_in_range() {
        let d = Distribution::uniform(2.0, 8.0);
        let mut rng = || 0.5; // midpoint
        let v = d.sample(&mut rng);
        assert_eq!(v, 5.0); // 2 + 0.5 * 6 = 5
    }
}
