use crate::property::PropertyId;
use crate::Distribution;

/// Unique rule identifier
#[derive(Debug, Clone, Hash, Eq, PartialEq)]
pub struct RuleId(pub String);

impl RuleId {
    pub fn new(name: &str) -> Self {
        RuleId(name.to_string())
    }
}

/// When does a rule activate?
#[derive(Debug, Clone)]
pub enum Trigger {
    /// Always runs if observed properties exist on an entity
    Always,
    /// Runs when source is within radius of target (proximity check)
    Proximity { radius: f64 },
    /// Runs when a property crosses a threshold
    Threshold {
        property: PropertyId,
        above: Option<f64>,
        below: Option<f64>,
    },
    /// Runs when two entities share a region
    SameRegion,
}

/// What does a rule produce?
#[derive(Debug, Clone)]
pub enum Effect {
    /// Modify a property by a distribution delta
    ModifyProperty {
        property: PropertyId,
        delta: Distribution,
    },
    /// Set a property to a specific distribution
    SetProperty {
        property: PropertyId,
        value: Distribution,
    },
    /// Trigger an observation (collapse) on a property
    Observe {
        property: PropertyId,
    },
    /// Emit a game event (named, with data)
    EmitEvent {
        name: String,
    },
    /// Split a chunk at a position
    SplitChunk {
        ratio: f64,
    },
}

/// A physics rule declares what it observes, what it affects, and how.
///
/// Rules self-wire: the engine inspects the world state and connects rules
/// to entities that match their observation requirements. Rules that can't
/// trigger don't consume computation.
///
/// This is the "Path of Exile skill tree" pattern: nodes exist in a graph,
/// connections are implicit based on what properties exist in the world.
#[derive(Debug, Clone)]
pub struct Rule {
    pub id: RuleId,
    /// Properties that must exist on the SOURCE entity for this rule to consider it
    pub observes: Vec<PropertyId>,
    /// Properties that must exist on the TARGET entity (for interaction rules)
    /// If empty, this is a self-rule (source == target)
    pub target_requires: Vec<PropertyId>,
    /// When does this rule trigger?
    pub trigger: Trigger,
    /// What effects does this rule produce?
    pub effects: Vec<Effect>,
    /// Priority (lower runs first). Rules at same priority run in registration order.
    pub priority: i32,
    /// Human-readable description
    pub description: String,
}

impl Rule {
    pub fn new(id: &str) -> RuleBuilder {
        RuleBuilder {
            id: RuleId::new(id),
            observes: Vec::new(),
            target_requires: Vec::new(),
            trigger: Trigger::Always,
            effects: Vec::new(),
            priority: 0,
            description: String::new(),
        }
    }

    /// Is this a self-rule (affects the entity itself, no target needed)?
    pub fn is_self_rule(&self) -> bool {
        self.target_requires.is_empty()
    }

    /// Does the given set of property ids satisfy this rule's observation requirements?
    pub fn matches_source(&self, available: &[&PropertyId]) -> bool {
        self.observes.iter().all(|req| available.contains(&req))
    }

    /// Does the given set of property ids satisfy this rule's target requirements?
    pub fn matches_target(&self, available: &[&PropertyId]) -> bool {
        if self.target_requires.is_empty() {
            return true; // self-rule, no target needed
        }
        self.target_requires.iter().all(|req| available.contains(&req))
    }
}

/// Builder pattern for constructing rules fluently
pub struct RuleBuilder {
    id: RuleId,
    observes: Vec<PropertyId>,
    target_requires: Vec<PropertyId>,
    trigger: Trigger,
    effects: Vec<Effect>,
    priority: i32,
    description: String,
}

impl RuleBuilder {
    pub fn observes(mut self, property: &str) -> Self {
        self.observes.push(PropertyId::new(property));
        self
    }

    pub fn target_requires(mut self, property: &str) -> Self {
        self.target_requires.push(PropertyId::new(property));
        self
    }

    pub fn trigger(mut self, trigger: Trigger) -> Self {
        self.trigger = trigger;
        self
    }

    pub fn effect(mut self, effect: Effect) -> Self {
        self.effects.push(effect);
        self
    }

    pub fn priority(mut self, p: i32) -> Self {
        self.priority = p;
        self
    }

    pub fn description(mut self, desc: &str) -> Self {
        self.description = desc.to_string();
        self
    }

    pub fn build(self) -> Rule {
        Rule {
            id: self.id,
            observes: self.observes,
            target_requires: self.target_requires,
            trigger: self.trigger,
            effects: self.effects,
            priority: self.priority,
            description: self.description,
        }
    }
}

/// The rule registry holds all registered rules and provides matching.
///
/// When the world ticks, the engine asks: "which rules apply to which entities?"
/// The registry answers by matching entity properties against rule requirements.
#[derive(Debug, Default)]
pub struct RuleRegistry {
    rules: Vec<Rule>,
}

impl RuleRegistry {
    pub fn new() -> Self {
        Self { rules: Vec::new() }
    }

    pub fn register(&mut self, rule: Rule) {
        // Insert sorted by priority
        let pos = self.rules.partition_point(|r| r.priority <= rule.priority);
        self.rules.insert(pos, rule);
    }

    /// Find all rules that could activate given a source entity's properties
    pub fn match_source(&self, source_props: &[&PropertyId]) -> Vec<&Rule> {
        self.rules
            .iter()
            .filter(|r| r.matches_source(source_props))
            .collect()
    }

    /// Find all self-rules that match a set of properties
    pub fn match_self_rules(&self, props: &[&PropertyId]) -> Vec<&Rule> {
        self.rules
            .iter()
            .filter(|r| r.is_self_rule() && r.matches_source(props))
            .collect()
    }

    /// Find all interaction rules where source and target both match
    pub fn match_interaction(
        &self,
        source_props: &[&PropertyId],
        target_props: &[&PropertyId],
    ) -> Vec<&Rule> {
        self.rules
            .iter()
            .filter(|r| {
                !r.is_self_rule()
                    && r.matches_source(source_props)
                    && r.matches_target(target_props)
            })
            .collect()
    }

    pub fn rule_count(&self) -> usize {
        self.rules.len()
    }

    pub fn rules(&self) -> &[Rule] {
        &self.rules
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_radioactivity_rule() -> Rule {
        Rule::new("radioactive_decay")
            .observes("radioactive_decay_rate")
            .target_requires("health")
            .trigger(Trigger::Proximity { radius: 5.0 })
            .effect(Effect::ModifyProperty {
                property: PropertyId::new("radiation_exposure"),
                delta: Distribution::constant(1.0),
            })
            .description("Radioactive sources damage nearby living entities")
            .build()
    }

    fn make_heat_transfer_rule() -> Rule {
        Rule::new("heat_transfer")
            .observes("temperature")
            .target_requires("temperature")
            .trigger(Trigger::Proximity { radius: 1.0 })
            .effect(Effect::ModifyProperty {
                property: PropertyId::new("temperature"),
                delta: Distribution::normal(0.0, 1.0),
            })
            .description("Heat flows between adjacent objects")
            .priority(10) // lower priority than radioactivity
            .build()
    }

    fn make_rust_rule() -> Rule {
        Rule::new("oxidation")
            .observes("iron_content")
            .observes("moisture_exposure")
            .effect(Effect::ModifyProperty {
                property: PropertyId::new("integrity"),
                delta: Distribution::constant(-0.01),
            })
            .description("Iron exposed to moisture rusts over time")
            .build()
    }

    #[test]
    fn rule_builder_works() {
        let rule = make_radioactivity_rule();
        assert_eq!(rule.id, RuleId::new("radioactive_decay"));
        assert_eq!(rule.observes.len(), 1);
        assert_eq!(rule.target_requires.len(), 1);
        assert!(!rule.is_self_rule());
    }

    #[test]
    fn self_rule_has_no_target() {
        let rule = make_rust_rule();
        assert!(rule.is_self_rule());
    }

    #[test]
    fn matches_source_requires_all_properties() {
        let rule = make_rust_rule();

        let iron = PropertyId::new("iron_content");
        let moisture = PropertyId::new("moisture_exposure");
        let health = PropertyId::new("health");

        // Has both → match
        assert!(rule.matches_source(&[&iron, &moisture]));
        // Has one → no match
        assert!(!rule.matches_source(&[&iron]));
        // Has unrelated → no match
        assert!(!rule.matches_source(&[&health]));
        // Has both + extra → match
        assert!(rule.matches_source(&[&iron, &moisture, &health]));
    }

    #[test]
    fn registry_auto_sorts_by_priority() {
        let mut reg = RuleRegistry::new();
        reg.register(make_heat_transfer_rule()); // priority 10
        reg.register(make_radioactivity_rule()); // priority 0

        assert_eq!(reg.rules()[0].id, RuleId::new("radioactive_decay"));
        assert_eq!(reg.rules()[1].id, RuleId::new("heat_transfer"));
    }

    #[test]
    fn registry_matches_interaction_rules() {
        let mut reg = RuleRegistry::new();
        reg.register(make_radioactivity_rule());
        reg.register(make_heat_transfer_rule());
        reg.register(make_rust_rule());

        let decay_rate = PropertyId::new("radioactive_decay_rate");
        let health = PropertyId::new("health");
        let temp = PropertyId::new("temperature");

        // Radioactive source near living entity
        let matched = reg.match_interaction(&[&decay_rate], &[&health]);
        assert_eq!(matched.len(), 1);
        assert_eq!(matched[0].id, RuleId::new("radioactive_decay"));

        // Two objects with temperature → heat transfer
        let matched = reg.match_interaction(&[&temp], &[&temp]);
        assert_eq!(matched.len(), 1);
        assert_eq!(matched[0].id, RuleId::new("heat_transfer"));
    }

    #[test]
    fn registry_matches_self_rules() {
        let mut reg = RuleRegistry::new();
        reg.register(make_rust_rule());
        reg.register(make_radioactivity_rule()); // not a self rule

        let iron = PropertyId::new("iron_content");
        let moisture = PropertyId::new("moisture_exposure");

        let matched = reg.match_self_rules(&[&iron, &moisture]);
        assert_eq!(matched.len(), 1);
        assert_eq!(matched[0].id, RuleId::new("oxidation"));
    }

    #[test]
    fn no_match_when_properties_missing() {
        let mut reg = RuleRegistry::new();
        reg.register(make_radioactivity_rule());

        let health = PropertyId::new("health");
        // Source doesn't have radioactive_decay_rate
        let matched = reg.match_source(&[&health]);
        assert!(matched.is_empty());
    }
}
