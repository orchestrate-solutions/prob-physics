use crate::property::PropertyValue;

/// Two properties are entangled when observing one affects the
/// distribution of the other.
///
/// This is correlation, not causation. If snipe_population and
/// fern_density are entangled with correlation 0.8, then observing
/// a high fern count TELLS YOU snipes are likely thriving — it
/// narrows the snipe distribution without directly observing snipes.
///
/// Correlation values:
/// -  1.0 = perfectly correlated (one goes up, other goes up)
/// - -1.0 = anti-correlated (one goes up, other goes down)
/// -  0.0 = independent (observing one tells you nothing)
///
/// This is a physics primitive because it's about INFORMATION,
/// not about causation. Rules handle causation (snipes eat ferns).
/// Entanglement handles inference (seeing ferns tells me about snipes).
#[derive(Debug, Clone)]
pub struct Entanglement {
    pub property_a: String,
    pub property_b: String,
    /// Correlation coefficient: -1.0 to 1.0
    pub correlation: f64,
}

impl Entanglement {
    pub fn new(a: &str, b: &str, correlation: f64) -> Self {
        Self {
            property_a: a.to_string(),
            property_b: b.to_string(),
            correlation: correlation.clamp(-1.0, 1.0),
        }
    }

    /// When property_a is observed (collapsed to a value), how much
    /// does that reduce uncertainty in property_b?
    ///
    /// The reduction factor is |correlation|². This is the coefficient
    /// of determination (R²) — the fraction of variance in B explained
    /// by knowing A.
    pub fn uncertainty_reduction(&self) -> f64 {
        self.correlation * self.correlation
    }

    /// Apply the entanglement effect: property_a was observed, so
    /// property_b's distribution narrows.
    ///
    /// If A was observed at value `x`, and correlation is positive,
    /// B's mean shifts toward x (scaled by correlation and B's uncertainty).
    /// B's std_dev shrinks by factor sqrt(1 - r²).
    pub fn collapse_partner(
        &self,
        observed_value: f64,
        observed_mean: f64,
        partner: &PropertyValue,
    ) -> PropertyValue {
        let r = self.correlation;
        if r.abs() < 1e-10 {
            return partner.clone(); // independent, no effect
        }

        let partner_mean = partner.mean();
        let partner_std = partner.distribution.std_dev();

        if partner_std < 1e-12 {
            return partner.clone(); // already collapsed
        }

        // How far was the observed value from its expected mean?
        // (in units of its own std dev — we don't know that here,
        //  so we use the raw deviation)
        let deviation = observed_value - observed_mean;

        // Shift partner mean proportional to correlation and deviation
        // This is the regression formula: E[B|A=x] = μ_B + r * σ_B/σ_A * (x - μ_A)
        // We approximate σ_A as the magnitude of deviation (since A just collapsed)
        let mean_shift = if deviation.abs() > 1e-10 {
            r * partner_std * (deviation / deviation.abs().max(partner_std))
        } else {
            0.0
        };
        let new_mean = partner_mean + mean_shift;

        // Shrink partner uncertainty: σ_B|A = σ_B * sqrt(1 - r²)
        let shrink_factor = (1.0 - r * r).sqrt();
        let new_std = partner_std * shrink_factor;

        PropertyValue {
            distribution: if new_std < 1e-12 {
                crate::distribution::Distribution::constant(new_mean)
            } else {
                crate::distribution::Distribution::normal(new_mean, new_std)
            },
            observation_count: partner.observation_count,
        }
    }
}

/// A set of entangled property pairs. When any property in the set
/// is observed, all entangled partners are updated.
#[derive(Debug, Clone)]
pub struct EntanglementSet {
    pairs: Vec<Entanglement>,
}

impl EntanglementSet {
    pub fn new() -> Self {
        Self { pairs: Vec::new() }
    }

    /// Register an entanglement between two properties
    pub fn add(&mut self, entanglement: Entanglement) {
        self.pairs.push(entanglement);
    }

    /// Find all entanglements involving a given property
    pub fn partners_of(&self, property: &str) -> Vec<(&Entanglement, bool)> {
        self.pairs
            .iter()
            .filter_map(|e| {
                if e.property_a == property {
                    Some((e, false)) // property is A, partner is B
                } else if e.property_b == property {
                    Some((e, true)) // property is B, partner is A (reverse)
                } else {
                    None
                }
            })
            .collect()
    }

    /// Apply entanglement collapse: a property was observed at `value`.
    /// Update all entangled partners in the property list.
    pub fn on_observe(
        &self,
        observed_property: &str,
        observed_value: f64,
        observed_mean: f64,
        properties: &mut Vec<(String, PropertyValue)>,
    ) {
        let partners = self.partners_of(observed_property);

        for (entanglement, is_reversed) in partners {
            let partner_name = if is_reversed {
                &entanglement.property_a
            } else {
                &entanglement.property_b
            };

            if let Some((_name, prop)) = properties.iter_mut().find(|(n, _)| n == partner_name) {
                *prop = entanglement.collapse_partner(observed_value, observed_mean, prop);
            }
        }
    }
}

impl Default for EntanglementSet {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::distribution::Distribution;

    #[test]
    fn strong_positive_correlation_narrows_partner() {
        let e = Entanglement::new("fern_density", "snipe_population", 0.9);

        let fern_observed = 0.8; // high fern density observed
        let fern_mean = 0.5; // was expecting 0.5
        let snipes = PropertyValue {
            distribution: Distribution::normal(100.0, 20.0),
            observation_count: 0,
        };

        let updated_snipes = e.collapse_partner(fern_observed, fern_mean, &snipes);

        // Snipe mean should shift UP (positive correlation, ferns above expected)
        assert!(
            updated_snipes.mean() > 100.0,
            "snipe mean should increase when ferns are above expected, got {}",
            updated_snipes.mean()
        );

        // Snipe uncertainty should DECREASE (we learned something)
        let shrink = (1.0 - 0.9 * 0.9_f64).sqrt(); // sqrt(1 - 0.81) ≈ 0.436
        let expected_std = 20.0 * shrink;
        let actual_std = updated_snipes.distribution.std_dev();
        assert!(
            (actual_std - expected_std).abs() < 0.01,
            "expected σ ≈ {:.2}, got {:.2}",
            expected_std,
            actual_std
        );
    }

    #[test]
    fn negative_correlation_shifts_mean_down() {
        let e = Entanglement::new("wolf_population", "rabbit_population", -0.7);

        let wolf_observed = 15.0; // more wolves than expected
        let wolf_mean = 8.0;
        let rabbits = PropertyValue {
            distribution: Distribution::normal(200.0, 30.0),
            observation_count: 0,
        };

        let updated_rabbits = e.collapse_partner(wolf_observed, wolf_mean, &rabbits);

        // More wolves → fewer rabbits (anti-correlated)
        assert!(
            updated_rabbits.mean() < 200.0,
            "rabbit mean should decrease with more wolves, got {}",
            updated_rabbits.mean()
        );
    }

    #[test]
    fn zero_correlation_has_no_effect() {
        let e = Entanglement::new("rock_color", "wind_speed", 0.0);

        let rock_observed = 42.0;
        let rock_mean = 40.0;
        let wind = PropertyValue {
            distribution: Distribution::normal(10.0, 3.0),
            observation_count: 0,
        };

        let updated_wind = e.collapse_partner(rock_observed, rock_mean, &wind);

        assert!(
            (updated_wind.mean() - 10.0).abs() < 1e-10,
            "wind should be unchanged, got {}",
            updated_wind.mean()
        );
        assert!(
            (updated_wind.distribution.std_dev() - 3.0).abs() < 1e-10,
            "wind σ should be unchanged"
        );
    }

    #[test]
    fn perfect_correlation_nearly_collapses_partner() {
        let e = Entanglement::new("a", "b", 1.0);

        let a_value = 50.0;
        let a_mean = 50.0;
        let b = PropertyValue {
            distribution: Distribution::normal(50.0, 10.0),
            observation_count: 0,
        };

        let updated_b = e.collapse_partner(a_value, a_mean, &b);

        // r² = 1.0, so shrink_factor = sqrt(1-1) = 0 → fully collapsed
        assert!(
            updated_b.is_resolved(),
            "perfectly correlated partner should fully collapse"
        );
    }

    #[test]
    fn entanglement_set_cascades() {
        let mut set = EntanglementSet::new();
        set.add(Entanglement::new("fern_density", "snipe_population", 0.8));
        set.add(Entanglement::new("fern_density", "soil_moisture", 0.6));

        let mut properties = vec![
            ("fern_density".to_string(), PropertyValue::constant(0.8)),
            (
                "snipe_population".to_string(),
                PropertyValue {
                    distribution: Distribution::normal(100.0, 20.0),
                    observation_count: 0,
                },
            ),
            (
                "soil_moisture".to_string(),
                PropertyValue {
                    distribution: Distribution::normal(0.5, 0.1),
                    observation_count: 0,
                },
            ),
        ];

        let original_snipe_std = 20.0;
        let original_soil_std = 0.1;

        // Observe ferns at 0.8 (mean was 0.5 before it was set constant)
        set.on_observe("fern_density", 0.8, 0.5, &mut properties);

        let snipe_std = properties[1].1.distribution.std_dev();
        let soil_std = properties[2].1.distribution.std_dev();

        // Both partners should have reduced uncertainty
        assert!(
            snipe_std < original_snipe_std,
            "snipe σ should decrease: was {}, now {}",
            original_snipe_std,
            snipe_std
        );
        assert!(
            soil_std < original_soil_std,
            "soil σ should decrease: was {}, now {}",
            original_soil_std,
            soil_std
        );

        // Snipe reduction should be stronger (r=0.8) than soil (r=0.6)
        let snipe_reduction = 1.0 - snipe_std / original_snipe_std;
        let soil_reduction = 1.0 - soil_std / original_soil_std;
        assert!(
            snipe_reduction > soil_reduction,
            "snipe (r=0.8) should reduce more than soil (r=0.6): {:.3} vs {:.3}",
            snipe_reduction,
            soil_reduction
        );
    }

    #[test]
    fn already_collapsed_partner_unchanged() {
        let e = Entanglement::new("a", "b", 0.9);

        let b = PropertyValue::constant(42.0); // already collapsed
        let updated = e.collapse_partner(10.0, 5.0, &b);

        assert!(updated.is_resolved());
        assert!((updated.mean() - 42.0).abs() < 1e-10);
    }
}
