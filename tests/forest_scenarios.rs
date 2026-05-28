/// Integration tests for the three forest scenarios:
///
/// 1. Abandoned forest — 20 years, no observer
/// 2. Radioactive contamination — 5 years of waste dripping into river
/// 3. Resident observer — someone living there for 2 years
///
/// These test the fundamental question: how does observation frequency
/// affect what you find when you arrive?
use prob_physics::distribution::Distribution;
use prob_physics::property::PropertyValue;
use prob_physics::projection::{Drift, ObservationZone, Projection};

const TICKS_PER_YEAR: f64 = 365.0 * 24.0; // hourly ticks

fn deterministic_rng() -> impl FnMut() -> f64 {
    let mut counter = 0u64;
    move || {
        counter += 1;
        ((counter as f64 * 2654435761.0) % (1u64 << 32) as f64)
            / (1u64 << 32) as f64
    }
}

/// Build the forest as it was 20 years ago (the last known state)
fn forest_baseline() -> Vec<(String, PropertyValue)> {
    vec![
        // Wildlife populations (known counts from 20 years ago)
        ("deer_population".into(), PropertyValue::constant(30.0)),
        ("wolf_population".into(), PropertyValue::constant(8.0)),
        ("bird_species_count".into(), PropertyValue::constant(45.0)),
        ("fish_population".into(), PropertyValue::constant(200.0)),

        // Vegetation
        ("tree_coverage_pct".into(), PropertyValue::constant(65.0)),
        ("undergrowth_density".into(), PropertyValue::constant(0.4)),

        // Water
        ("river_water_quality".into(), PropertyValue::constant(0.95)), // 0-1 scale
        ("river_flow_rate".into(), PropertyValue::probabilistic(50.0, 5.0)),

        // Soil
        ("soil_fertility".into(), PropertyValue::constant(0.7)),
        ("radiation_level".into(), PropertyValue::constant(0.001)), // background
    ]
}

/// Drift rules for a natural forest ecosystem
fn natural_drifts() -> Projection {
    let mut proj = Projection::new();

    // Deer: slow growth (logistic-ish), moderate noise (predation, disease)
    // noise 0.015/tick → σ ≈ 0.015 * √175200 ≈ 6.3 after 20 years
    proj.add_drift("deer_population",
        Drift::new(0.0005, 0.015).with_bounds(0.0, 200.0));

    // Wolves: very slow growth, tied to prey availability
    proj.add_drift("wolf_population",
        Drift::new(0.0001, 0.01).with_bounds(0.0, 50.0));

    // Birds: moderate fluctuation
    proj.add_drift("bird_species_count",
        Drift::new(0.0001, 0.008).with_bounds(0.0, 100.0));

    // Fish: stable with noise
    proj.add_drift("fish_population",
        Drift::new(0.0, 0.02).with_bounds(0.0, 500.0));

    // Trees: very slow growth toward climax forest
    proj.add_drift("tree_coverage_pct",
        Drift::new(0.0001, 0.003).with_bounds(0.0, 95.0));

    // Undergrowth: fills in as forest matures
    proj.add_drift("undergrowth_density",
        Drift::new(0.00005, 0.002).with_bounds(0.0, 1.0));

    // Water quality: stable in natural state
    proj.add_drift("river_water_quality",
        Drift::new(0.0, 0.0005).with_bounds(0.0, 1.0));

    // Soil: slowly improves with forest maturation
    proj.add_drift("soil_fertility",
        Drift::new(0.00002, 0.001).with_bounds(0.0, 1.0));

    // Background radiation: stable
    proj.add_drift("radiation_level",
        Drift::new(0.0, 0.00005).with_bounds(0.0, 1000.0));

    proj
}

/// Additional drift rules when radioactive waste is present
fn contamination_drifts() -> Projection {
    let mut proj = natural_drifts();

    // Radiation: increasing steadily from waste drip
    // 0.005/tick * 5*8760 = 219 → very elevated
    proj.add_drift("radiation_level",
        Drift::new(0.005, 0.002).with_floor(0.0));

    // Water quality: degrading from contamination
    // -0.001/tick * 43800 = -43.8, clamped to 0
    proj.add_drift("river_water_quality",
        Drift::new(-0.001, 0.001).with_bounds(0.0, 1.0));

    // Fish: dying from contaminated water
    // -0.02/tick * 43800 = -876, clamped to 0
    proj.add_drift("fish_population",
        Drift::new(-0.02, 0.01).with_floor(0.0));

    // Deer: affected by contaminated water (primary water source)
    // -0.002/tick * 43800 = -87.6, from ~200 after 15yr growth → ~112
    proj.add_drift("deer_population",
        Drift::new(-0.002, 0.008).with_floor(0.0));

    // Birds: less affected (can fly to other water sources)
    // -0.001/tick * 43800 = -43.8
    proj.add_drift("bird_species_count",
        Drift::new(-0.001, 0.005).with_floor(0.0));

    proj
}

// ═══════════════════════════════════════════════════════════════════
// SCENARIO 1: Abandoned forest, 20 years, no observer
// ═══════════════════════════════════════════════════════════════════

#[test]
fn scenario_1_abandoned_forest_high_uncertainty() {
    let mut forest = forest_baseline();
    let proj = natural_drifts();
    let dt = 20.0 * TICKS_PER_YEAR;

    proj.project_all(&mut forest, dt);

    // After 20 years with no observation, EVERYTHING should be uncertain
    for (name, prop) in &forest {
        assert!(
            !prop.is_resolved(),
            "{} should be probabilistic after 20 years, but is resolved",
            name
        );
    }
}

#[test]
fn scenario_1_deer_population_drifted_up() {
    let mut forest = forest_baseline();
    let proj = natural_drifts();
    let dt = 20.0 * TICKS_PER_YEAR;

    proj.project_all(&mut forest, dt);

    let deer = &forest.iter().find(|(n, _)| n == "deer_population").unwrap().1;

    // Mean should have increased (natural growth with no hunting)
    assert!(
        deer.mean() > 30.0,
        "deer population mean should have grown from 30, got {}",
        deer.mean()
    );

    // But uncertainty is HIGH — we don't know the actual count
    assert!(
        deer.distribution.std_dev() > 5.0,
        "deer uncertainty should be high after 20 years, got σ={}",
        deer.distribution.std_dev()
    );
}

#[test]
fn scenario_1_tree_coverage_increased() {
    let mut forest = forest_baseline();
    let proj = natural_drifts();
    let dt = 20.0 * TICKS_PER_YEAR;

    proj.project_all(&mut forest, dt);

    let trees = &forest.iter().find(|(n, _)| n == "tree_coverage_pct").unwrap().1;

    // Forest has been growing undisturbed
    assert!(
        trees.mean() > 65.0,
        "tree coverage should have increased from 65%, got {}",
        trees.mean()
    );
}

#[test]
fn scenario_1_what_visitor_experiences() {
    let mut forest = forest_baseline();
    let proj = natural_drifts();
    let dt = 20.0 * TICKS_PER_YEAR;

    // Project the forest forward (pure wave, no observer)
    proj.project_all(&mut forest, dt);

    // A visitor arrives at position (5, 5) — the forest center
    let visitor = ObservationZone::new(5.0, 5.0, 3.0); // can see 3 units around
    let mut rng = deterministic_rng();

    // Things AT the visitor's location: fully collapsed
    let deer = &forest.iter().find(|(n, _)| n == "deer_population").unwrap().1;
    let observed_deer = visitor.apply_to_property(deer, 5.0, 5.0, &mut rng);
    assert!(
        observed_deer.is_resolved(),
        "deer population should collapse when visitor looks directly"
    );
    // The actual number is now a specific integer (from sampling the distribution)
    let deer_count = observed_deer.mean();
    assert!(
        deer_count >= 0.0,
        "collapsed deer count should be non-negative, got {}",
        deer_count
    );

    // Things NEAR the visitor (2 units away): partially resolved
    let trees = &forest.iter().find(|(n, _)| n == "tree_coverage_pct").unwrap().1;
    let observed_trees = visitor.apply_to_property(trees, 7.0, 5.0, &mut rng);
    assert!(
        !observed_trees.is_resolved(),
        "trees at edge should still be somewhat uncertain"
    );
    assert!(
        observed_trees.distribution.std_dev() < trees.distribution.std_dev(),
        "but less uncertain than unobserved"
    );

    // Things FAR from visitor (10 units away): unchanged wave
    let wolves = &forest.iter().find(|(n, _)| n == "wolf_population").unwrap().1;
    let unobserved_wolves = visitor.apply_to_property(wolves, 15.0, 5.0, &mut rng);
    assert_eq!(
        unobserved_wolves.distribution.std_dev(),
        wolves.distribution.std_dev(),
        "wolves far away should be completely unaffected by visitor"
    );
}

// ═══════════════════════════════════════════════════════════════════
// SCENARIO 2: Radioactive contamination, 5 years
// ═══════════════════════════════════════════════════════════════════

#[test]
fn scenario_2_radiation_increased_dramatically() {
    // First 15 years: natural forest
    let mut forest = forest_baseline();
    let natural = natural_drifts();
    natural.project_all(&mut forest, 15.0 * TICKS_PER_YEAR);

    // Then 5 years of contamination
    let contaminated = contamination_drifts();
    contaminated.project_all(&mut forest, 5.0 * TICKS_PER_YEAR);

    let radiation = &forest.iter().find(|(n, _)| n == "radiation_level").unwrap().1;

    // Radiation should be much higher than background
    assert!(
        radiation.mean() > 100.0,
        "radiation should be very elevated after 5 years of drip, got {}",
        radiation.mean()
    );
}

#[test]
fn scenario_2_water_quality_degraded() {
    let mut forest = forest_baseline();
    let natural = natural_drifts();
    natural.project_all(&mut forest, 15.0 * TICKS_PER_YEAR);

    let contaminated = contamination_drifts();
    contaminated.project_all(&mut forest, 5.0 * TICKS_PER_YEAR);

    let water = &forest.iter().find(|(n, _)| n == "river_water_quality").unwrap().1;

    assert!(
        water.mean() < 0.5,
        "water quality should be badly degraded, got {}",
        water.mean()
    );
}

#[test]
fn scenario_2_fish_population_crashed() {
    let mut forest = forest_baseline();
    let natural = natural_drifts();
    natural.project_all(&mut forest, 15.0 * TICKS_PER_YEAR);

    let contaminated = contamination_drifts();
    contaminated.project_all(&mut forest, 5.0 * TICKS_PER_YEAR);

    let fish = &forest.iter().find(|(n, _)| n == "fish_population").unwrap().1;

    // Fish rely on river — should be devastated
    assert!(
        fish.mean() < 50.0,
        "fish population should have crashed from 200, got {}",
        fish.mean()
    );
}

#[test]
fn scenario_2_deer_declined_but_not_extinct() {
    let mut forest = forest_baseline();
    let natural = natural_drifts();
    natural.project_all(&mut forest, 15.0 * TICKS_PER_YEAR);

    let contaminated = contamination_drifts();
    contaminated.project_all(&mut forest, 5.0 * TICKS_PER_YEAR);

    let deer = &forest.iter().find(|(n, _)| n == "deer_population").unwrap().1;

    // Deer drink from the river but not exclusively — decline, not extinction
    // They grew for 15 years first, then declined for 5
    assert!(
        deer.mean() > 0.0,
        "deer should still exist, got {}",
        deer.mean()
    );
    // Uncertainty should be high (we don't know how many survived)
    assert!(
        !deer.is_resolved(),
        "deer population should be uncertain"
    );
}

#[test]
fn scenario_2_birds_least_affected() {
    let mut forest = forest_baseline();
    let natural = natural_drifts();
    natural.project_all(&mut forest, 15.0 * TICKS_PER_YEAR);

    let contaminated = contamination_drifts();
    contaminated.project_all(&mut forest, 5.0 * TICKS_PER_YEAR);

    let birds = &forest.iter().find(|(n, _)| n == "bird_species_count").unwrap().1;
    let fish = &forest.iter().find(|(n, _)| n == "fish_population").unwrap().1;

    // Birds can fly to other water sources — less impacted than fish
    assert!(
        birds.mean() > fish.mean(),
        "birds should be less affected than fish: birds={}, fish={}",
        birds.mean(),
        fish.mean()
    );
}

// ═══════════════════════════════════════════════════════════════════
// SCENARIO 3: Resident observer, 2 years of constant observation
// ═══════════════════════════════════════════════════════════════════

#[test]
fn scenario_3_resident_collapses_nearby_properties() {
    // 18 years natural, 5 years contamination starts at year 15
    let mut forest = forest_baseline();
    let natural = natural_drifts();
    natural.project_all(&mut forest, 15.0 * TICKS_PER_YEAR);

    let contaminated = contamination_drifts();
    contaminated.project_all(&mut forest, 3.0 * TICKS_PER_YEAR);

    // Resident arrives at year 18, lives there for 2 years
    // During those 2 years, they observe constantly
    // Simulate: project 2 more years of contamination, then observe
    contaminated.project_all(&mut forest, 2.0 * TICKS_PER_YEAR);

    // Now the resident observes — they've been here 2 years, they know
    // what's around their home very well
    let resident = ObservationZone::new(5.0, 5.0, 4.0)
        .with_duration(2 * 365 * 24)
        .with_intensity(1.0);
    let mut rng = deterministic_rng();

    // At the resident's location: fully collapsed
    let water = &forest.iter().find(|(n, _)| n == "river_water_quality").unwrap().1;
    let observed_water = resident.apply_to_property(water, 5.0, 5.0, &mut rng);
    assert!(
        observed_water.is_resolved(),
        "resident knows the water quality — they drink it daily"
    );

    // They know they're sick — health observation is personal
    // (In a real game, the resident entity would have its own health property
    //  that's been collapsing each time they feel ill)
}

#[test]
fn scenario_3_resident_knows_local_but_not_distant() {
    let mut forest = forest_baseline();
    let proj = natural_drifts();
    proj.project_all(&mut forest, 20.0 * TICKS_PER_YEAR);

    let resident = ObservationZone::new(5.0, 5.0, 4.0);
    let mut rng = deterministic_rng();

    // Local deer (within observation radius): collapsed
    let deer = &forest.iter().find(|(n, _)| n == "deer_population").unwrap().1;
    let local_deer = resident.apply_to_property(deer, 5.0, 5.0, &mut rng);
    assert!(local_deer.is_resolved(), "resident knows local deer population");

    // Distant wolves (beyond observation radius): still probabilistic
    let wolves = &forest.iter().find(|(n, _)| n == "wolf_population").unwrap().1;
    let distant_wolves = resident.apply_to_property(wolves, 20.0, 20.0, &mut rng);
    assert!(
        !distant_wolves.is_resolved(),
        "resident doesn't know about distant wolves"
    );
    assert_eq!(
        distant_wolves.distribution.std_dev(),
        wolves.distribution.std_dev(),
        "distant wolves uncertainty should be unchanged"
    );
}

// ═══════════════════════════════════════════════════════════════════
// COMPARISON: How do the three projections differ?
// ═══════════════════════════════════════════════════════════════════

#[test]
fn comparison_observation_reduces_uncertainty() {
    // All three start from the same baseline
    let baseline = forest_baseline();
    let natural = natural_drifts();

    // ── Scenario A: No observer (pure wave) ──
    let mut forest_a = baseline.clone();
    natural.project_all(&mut forest_a, 20.0 * TICKS_PER_YEAR);

    // ── Scenario B: Visitor arrives NOW (wave → partial observation) ──
    let mut forest_b = baseline.clone();
    natural.project_all(&mut forest_b, 20.0 * TICKS_PER_YEAR);
    let visitor = ObservationZone::new(5.0, 5.0, 3.0);
    let mut rng = deterministic_rng();
    // Observer at (5,5) partially resolves properties at (7,5) — 2 units away
    // NOT full collapse, just reduced uncertainty
    for (_name, prop) in forest_b.iter_mut() {
        *prop = visitor.apply_to_property(prop, 7.0, 5.0, &mut rng);
    }

    // ── Scenario C: Resident (2 years of repeated observation) ──
    let mut forest_c = baseline.clone();
    // Simulate 2 years of intermittent observation
    // Each "day", the resident observes, collapsing properties near them
    // Then properties drift slightly until next observation
    // Net effect: uncertainty stays LOW because it's constantly being reset
    let resident = ObservationZone::new(5.0, 5.0, 4.0);
    let daily_drift = Drift::new(0.0005, 0.002).with_floor(0.0);

    // First: project 18 years unobserved
    natural.project_all(&mut forest_c, 18.0 * TICKS_PER_YEAR);

    // Then: simulate 2 years with daily observation (730 days)
    for _day in 0..730 {
        // One day of drift
        for (name, prop) in forest_c.iter_mut() {
            if name == "deer_population" {
                let drifted = daily_drift.project(&prop.distribution, 24.0);
                prop.distribution = drifted;
            }
        }
        // Observation collapses at end of day
        let mut rng_c = deterministic_rng();
        for (_name, prop) in forest_c.iter_mut() {
            *prop = resident.apply_to_property(prop, 5.0, 5.0, &mut rng_c);
        }
    }

    // ── Compare uncertainties ──

    let uncertainty_a: f64 = forest_a.iter()
        .map(|(_, p)| p.distribution.std_dev())
        .sum();
    let uncertainty_b: f64 = forest_b.iter()
        .map(|(_, p)| p.distribution.std_dev())
        .sum();
    let uncertainty_c: f64 = forest_c.iter()
        .map(|(_, p)| p.distribution.std_dev())
        .sum();

    // Ordering: A (pure wave) > B (just collapsed) > C (repeatedly collapsed)
    assert!(
        uncertainty_a > uncertainty_b,
        "unobserved (A={}) should be more uncertain than just-visited (B={})",
        uncertainty_a, uncertainty_b
    );
    assert!(
        uncertainty_b > uncertainty_c,
        "just-visited (B={}) should be more uncertain than resident (C={})",
        uncertainty_b, uncertainty_c
    );

    // The resident's world should be nearly deterministic
    assert!(
        uncertainty_c < 1.0,
        "resident's local world should be nearly resolved, total σ = {}",
        uncertainty_c
    );
}

#[test]
fn comparison_contamination_changes_trajectory() {
    let baseline = forest_baseline();

    // ── Clean forest, 20 years ──
    let mut clean = baseline.clone();
    let natural = natural_drifts();
    natural.project_all(&mut clean, 20.0 * TICKS_PER_YEAR);

    // ── Contaminated forest: 15 clean + 5 contaminated ──
    let mut dirty = baseline.clone();
    natural.project_all(&mut dirty, 15.0 * TICKS_PER_YEAR);
    let contaminated = contamination_drifts();
    contaminated.project_all(&mut dirty, 5.0 * TICKS_PER_YEAR);

    // Fish: clean forest has healthy population, contaminated is crashed
    let clean_fish = clean.iter().find(|(n, _)| n == "fish_population").unwrap().1.mean();
    let dirty_fish = dirty.iter().find(|(n, _)| n == "fish_population").unwrap().1.mean();
    assert!(
        clean_fish > dirty_fish * 2.0,
        "clean fish ({}) should be much more than contaminated ({})",
        clean_fish, dirty_fish
    );

    // Water quality: clean is fine, contaminated is terrible
    let clean_water = clean.iter().find(|(n, _)| n == "river_water_quality").unwrap().1.mean();
    let dirty_water = dirty.iter().find(|(n, _)| n == "river_water_quality").unwrap().1.mean();
    assert!(
        clean_water > dirty_water,
        "clean water ({}) should be better than contaminated ({})",
        clean_water, dirty_water
    );

    // Radiation: clean is background, contaminated is elevated
    let clean_rad = clean.iter().find(|(n, _)| n == "radiation_level").unwrap().1.mean();
    let dirty_rad = dirty.iter().find(|(n, _)| n == "radiation_level").unwrap().1.mean();
    assert!(
        dirty_rad > clean_rad * 100.0,
        "contaminated radiation ({}) should be orders of magnitude above clean ({})",
        dirty_rad, clean_rad
    );
}

#[test]
fn comparison_resident_sickness_from_contamination() {
    let baseline = forest_baseline();

    // The resident scenario: arrives at year 18 (3 years into contamination),
    // lives for 2 years drinking contaminated water
    let mut forest = baseline.clone();
    let natural = natural_drifts();
    natural.project_all(&mut forest, 15.0 * TICKS_PER_YEAR);

    let contaminated = contamination_drifts();
    contaminated.project_all(&mut forest, 5.0 * TICKS_PER_YEAR);

    // Resident's personal health: starts at 100, degrades daily from radiation
    let health = PropertyValue::constant(100.0);
    let health_drift = Drift::new(-0.003, 0.001) // slow decline over 2 years
        .with_bounds(0.0, 100.0);

    // 2 years of living there (730 days * 24 hours)
    let projected_health = health_drift.project_property(&health, 730.0 * 24.0);

    // They're sickly but alive
    assert!(
        projected_health.mean() > 0.0,
        "resident should still be alive, health = {}",
        projected_health.mean()
    );
    assert!(
        projected_health.mean() < 50.0,
        "resident should be sickly, health = {}",
        projected_health.mean()
    );
    // Health is uncertain (they have good days and bad days)
    assert!(
        !projected_health.is_resolved(),
        "health should be uncertain — good days and bad days"
    );

    // Compare: what's the radiation they've been exposed to?
    let radiation = &forest.iter().find(|(n, _)| n == "radiation_level").unwrap().1;
    assert!(
        radiation.mean() > 10.0,
        "radiation level should be dangerously high, got {}",
        radiation.mean()
    );

    // But because they've been OBSERVING, they might know the radiation level
    let resident = ObservationZone::new(5.0, 5.0, 4.0);
    let mut rng = deterministic_rng();
    let observed_radiation = resident.apply_to_property(radiation, 5.0, 5.0, &mut rng);
    assert!(
        observed_radiation.is_resolved(),
        "resident has been near the river — they'd notice the contamination"
    );
}

// ═══════════════════════════════════════════════════════════════════
// Edge case: observation frequency vs uncertainty accumulation
// ═══════════════════════════════════════════════════════════════════

#[test]
fn frequent_observation_prevents_uncertainty_growth() {
    // Same property, same drift, different observation frequencies
    let drift = Drift::new(0.01, 0.5);
    let zone = ObservationZone::new(0.0, 0.0, 10.0);

    // ── Never observed: 1000 ticks of drift ──
    let prop_never = PropertyValue::constant(50.0);
    let projected_never = drift.project_property(&prop_never, 1000.0);

    // ── Observed every 100 ticks ──
    let mut prop_sometimes = PropertyValue::constant(50.0);
    for _ in 0..10 {
        let projected = drift.project_property(&prop_sometimes, 100.0);
        let mut rng = deterministic_rng();
        prop_sometimes = zone.apply_to_property(&projected, 0.0, 0.0, &mut rng);
    }

    // ── Observed every tick ──
    let mut prop_always = PropertyValue::constant(50.0);
    for _ in 0..1000 {
        let projected = drift.project_property(&prop_always, 1.0);
        let mut rng = deterministic_rng();
        prop_always = zone.apply_to_property(&projected, 0.0, 0.0, &mut rng);
    }

    // Never observed should have the highest uncertainty
    assert!(
        projected_never.distribution.std_dev() > 1.0,
        "never-observed should have high σ, got {}",
        projected_never.distribution.std_dev()
    );

    // Always observed should be collapsed (zero uncertainty)
    assert!(
        prop_always.is_resolved(),
        "always-observed should be fully collapsed"
    );

    // Sometimes observed: somewhere in between
    // (Actually it keeps getting collapsed, so it should be resolved too)
    assert!(
        prop_sometimes.is_resolved(),
        "periodically observed should collapse on each observation"
    );

    // Key insight: the MEANS can differ because each collapse samples
    // from the distribution at that moment. More observations = the
    // mean has had less time to drift between collapses.
    // The never-observed value has drifted continuously for 1000 ticks.
    let never_mean = projected_never.mean();
    let expected_drift = 50.0 + 0.01 * 1000.0; // 60.0
    assert!(
        (never_mean - expected_drift).abs() < 0.01,
        "never-observed mean should be ~60.0, got {}",
        never_mean
    );
}
