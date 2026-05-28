use std::collections::HashMap;
use crate::region::RegionId;

/// A pointer from one region to another.
///
/// This is how the world works — you can't teleport, you traverse
/// the pointer chain. One location points to the next. Mountains,
/// rivers, roads all affect the traversal cost between pointers.
#[derive(Debug, Clone)]
pub struct Edge {
    /// Where this edge leads
    pub target: RegionId,
    /// Physical distance between region centers
    pub distance: f64,
    /// Cost to traverse (1.0 = easy road, 5.0 = mountain pass, f64::INFINITY = impassable)
    pub cost: f64,
    /// Can you go both ways? Rivers flow one direction. Roads go both.
    pub bidirectional: bool,
    /// Optional label for debugging ("north road", "river crossing")
    pub label: Option<String>,
}

impl Edge {
    pub fn new(target: RegionId, distance: f64) -> Self {
        Self {
            target,
            distance,
            cost: distance, // default: cost = distance
            bidirectional: true,
            label: None,
        }
    }

    pub fn with_cost(mut self, cost: f64) -> Self {
        self.cost = cost;
        self
    }

    pub fn one_way(mut self) -> Self {
        self.bidirectional = false;
        self
    }

    pub fn with_label(mut self, label: &str) -> Self {
        self.label = Some(label.to_string());
        self
    }
}

/// A node in the world graph. Each node is a region with pointers
/// to its neighbors.
#[derive(Debug, Clone)]
struct Node {
    edges: Vec<Edge>,
}

/// The world as a pointer graph. Regions are nodes, edges are paths
/// between them. This is the topology — hex, flat, spherical, whatever.
/// The engine doesn't care about the shape, only the connections.
///
/// An NPC's position is a probability distribution over nodes.
/// When you last saw the caravan at node A heading toward D,
/// and 3 days have passed, they're probabilistically somewhere
/// on the A→B→C→D path.
#[derive(Debug, Clone)]
pub struct Topology {
    nodes: HashMap<RegionId, Node>,
}

impl Topology {
    pub fn new() -> Self {
        Self {
            nodes: HashMap::new(),
        }
    }

    /// Add a region to the topology (creates a node with no edges)
    pub fn add_region(&mut self, id: RegionId) {
        self.nodes.entry(id).or_insert_with(|| Node {
            edges: Vec::new(),
        });
    }

    /// Connect two regions with a pointer. If bidirectional, creates
    /// the reverse pointer automatically.
    pub fn connect(&mut self, from: RegionId, edge: Edge) {
        let target = edge.target;
        let is_bidi = edge.bidirectional;
        let distance = edge.distance;
        let cost = edge.cost;
        let label = edge.label.clone();

        // Ensure both nodes exist
        self.add_region(from);
        self.add_region(target);

        // Add forward edge
        self.nodes.get_mut(&from).unwrap().edges.push(edge);

        // Add reverse edge if bidirectional
        if is_bidi {
            let reverse = Edge {
                target: from,
                distance,
                cost,
                bidirectional: true,
                label: label.map(|l| format!("{} (reverse)", l)),
            };
            self.nodes.get_mut(&target).unwrap().edges.push(reverse);
        }
    }

    /// Get all regions this region points to
    pub fn neighbors(&self, id: RegionId) -> Vec<&Edge> {
        match self.nodes.get(&id) {
            Some(node) => node.edges.iter().collect(),
            None => Vec::new(),
        }
    }

    /// Get all region IDs in the topology
    pub fn regions(&self) -> Vec<RegionId> {
        self.nodes.keys().copied().collect()
    }

    /// How many regions?
    pub fn region_count(&self) -> usize {
        self.nodes.len()
    }

    /// Is there a direct pointer from A to B?
    pub fn has_edge(&self, from: RegionId, to: RegionId) -> bool {
        self.neighbors(from).iter().any(|e| e.target == to)
    }

    /// Find shortest path (by cost) from source to destination.
    /// Returns the ordered list of region IDs to traverse, including
    /// source and destination. Returns None if no path exists.
    ///
    /// This is Dijkstra's algorithm on the pointer graph.
    pub fn shortest_path(&self, from: RegionId, to: RegionId) -> Option<Vec<RegionId>> {
        if from == to {
            return Some(vec![from]);
        }
        if !self.nodes.contains_key(&from) || !self.nodes.contains_key(&to) {
            return None;
        }

        let mut dist: HashMap<RegionId, f64> = HashMap::new();
        let mut prev: HashMap<RegionId, RegionId> = HashMap::new();
        let mut visited: HashMap<RegionId, bool> = HashMap::new();

        dist.insert(from, 0.0);

        loop {
            // Find unvisited node with smallest distance
            let current = dist
                .iter()
                .filter(|(id, _)| !visited.get(id).copied().unwrap_or(false))
                .min_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
                .map(|(id, cost)| (*id, *cost));

            let (current_id, current_cost) = match current {
                Some(c) => c,
                None => return None, // no path
            };

            if current_id == to {
                // Reconstruct path
                let mut path = vec![to];
                let mut step = to;
                while let Some(&p) = prev.get(&step) {
                    path.push(p);
                    step = p;
                }
                path.reverse();
                return Some(path);
            }

            visited.insert(current_id, true);

            for edge in self.neighbors(current_id) {
                if visited.get(&edge.target).copied().unwrap_or(false) {
                    continue;
                }
                let new_cost = current_cost + edge.cost;
                let best = dist.get(&edge.target).copied().unwrap_or(f64::INFINITY);
                if new_cost < best {
                    dist.insert(edge.target, new_cost);
                    prev.insert(edge.target, current_id);
                }
            }
        }
    }

    /// Total cost of traversing a path
    pub fn path_cost(&self, path: &[RegionId]) -> f64 {
        let mut total = 0.0;
        for window in path.windows(2) {
            let from = window[0];
            let to = window[1];
            if let Some(edge) = self.neighbors(from).iter().find(|e| e.target == to) {
                total += edge.cost;
            } else {
                return f64::INFINITY; // broken path
            }
        }
        total
    }
}

impl Default for Topology {
    fn default() -> Self {
        Self::new()
    }
}

/// A probability distribution over locations in the topology.
///
/// This is how you track something you're not watching.
/// A caravan left town A heading for town D three days ago.
/// Where are they now? They're a probability cloud over the path.
///
/// When you observe them (meet them on the road), the cloud
/// collapses to a single location.
#[derive(Debug, Clone)]
pub struct PositionCloud {
    /// Probability of the entity being at each region.
    /// Probabilities sum to 1.0.
    probabilities: Vec<(RegionId, f64)>,
}

impl PositionCloud {
    /// Entity is definitely here (observed / just spawned)
    pub fn at(region: RegionId) -> Self {
        Self {
            probabilities: vec![(region, 1.0)],
        }
    }

    /// Entity could be at several places with given weights.
    /// Weights are normalized to sum to 1.0.
    pub fn spread(weights: Vec<(RegionId, f64)>) -> Self {
        let total: f64 = weights.iter().map(|(_, w)| w).sum();
        if total <= 0.0 {
            return Self {
                probabilities: Vec::new(),
            };
        }
        let normalized = weights
            .into_iter()
            .filter(|(_, w)| *w > 0.0)
            .map(|(id, w)| (id, w / total))
            .collect();
        Self {
            probabilities: normalized,
        }
    }

    /// Is the entity's position known (collapsed to one location)?
    pub fn is_collapsed(&self) -> bool {
        self.probabilities.len() == 1
            && (self.probabilities[0].1 - 1.0).abs() < 1e-10
    }

    /// Most likely location
    pub fn most_likely(&self) -> Option<RegionId> {
        self.probabilities
            .iter()
            .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
            .map(|(id, _)| *id)
    }

    /// Probability of being at a specific region
    pub fn probability_at(&self, region: RegionId) -> f64 {
        self.probabilities
            .iter()
            .find(|(id, _)| *id == region)
            .map(|(_, p)| *p)
            .unwrap_or(0.0)
    }

    /// All locations with nonzero probability
    pub fn possible_locations(&self) -> &[(RegionId, f64)] {
        &self.probabilities
    }

    /// Collapse: the entity is observed at a specific location.
    /// All probability concentrates at that point.
    pub fn observe(&mut self, region: RegionId) {
        self.probabilities = vec![(region, 1.0)];
    }

    /// Diffuse the position cloud along edges over time.
    ///
    /// Each tick, probability "leaks" from each node to its neighbors
    /// proportional to the edge weights. This models movement along
    /// the pointer chain without tracking exact position.
    ///
    /// `speed` is how fast the entity moves (probability leak rate per tick).
    /// `dt` is how many ticks have passed.
    /// `preferred_target` optionally biases movement toward a destination
    /// (like a caravan with a known route).
    pub fn diffuse(
        &mut self,
        topology: &Topology,
        speed: f64,
        dt: f64,
        preferred_target: Option<RegionId>,
    ) {
        if self.probabilities.is_empty() || dt <= 0.0 {
            return;
        }

        // How much probability leaks out per step
        let leak_rate = (speed * dt).min(0.95); // cap at 95% to keep some local prob

        let mut new_probs: HashMap<RegionId, f64> = HashMap::new();

        for &(region, prob) in &self.probabilities {
            let edges = topology.neighbors(region);
            if edges.is_empty() {
                // Dead end — all probability stays here
                *new_probs.entry(region).or_insert(0.0) += prob;
                continue;
            }

            // Probability that stays at current node
            let staying = prob * (1.0 - leak_rate);
            *new_probs.entry(region).or_insert(0.0) += staying;

            // Distribute leaked probability among neighbors
            let leaking = prob * leak_rate;

            // Weight neighbors: prefer low-cost edges, bias toward target
            let mut weights: Vec<(RegionId, f64)> = edges
                .iter()
                .map(|e| {
                    let mut w = 1.0 / e.cost.max(0.01); // inverse cost
                    // Bias toward preferred target
                    if let Some(target) = preferred_target {
                        if e.target == target {
                            w *= 3.0; // strong bias
                        } else if let Some(path) = topology.shortest_path(e.target, target) {
                            // Closer to target = higher weight
                            let path_cost = topology.path_cost(&path);
                            if path_cost > 0.0 {
                                w *= 1.0 + (1.0 / path_cost);
                            }
                        }
                    }
                    (e.target, w)
                })
                .collect();

            let total_weight: f64 = weights.iter().map(|(_, w)| w).sum();
            if total_weight > 0.0 {
                for (target, weight) in &mut weights {
                    let share = leaking * (*weight / total_weight);
                    *new_probs.entry(*target).or_insert(0.0) += share;
                }
            }
        }

        // Normalize and filter tiny probabilities
        let total: f64 = new_probs.values().sum();
        self.probabilities = new_probs
            .into_iter()
            .filter(|(_, p)| *p > 1e-6)
            .map(|(id, p)| (id, p / total))
            .collect();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_topology() -> Topology {
        // A simple world: Town → Forest → River → Mountain → Town (loop)
        //                              ↘ Cave (dead end)
        let mut t = Topology::new();
        let town = RegionId(0);
        let forest = RegionId(1);
        let river = RegionId(2);
        let mountain = RegionId(3);
        let cave = RegionId(4);

        t.connect(town, Edge::new(forest, 5.0).with_label("north road"));
        t.connect(forest, Edge::new(river, 3.0).with_label("forest trail"));
        t.connect(river, Edge::new(mountain, 8.0).with_label("river crossing"));
        t.connect(mountain, Edge::new(town, 10.0).with_label("mountain pass"));
        t.connect(forest, Edge::new(cave, 2.0).one_way().with_label("hidden entrance"));

        t
    }

    #[test]
    fn topology_neighbors() {
        let t = test_topology();
        let town = RegionId(0);
        let forest = RegionId(1);

        let town_neighbors = t.neighbors(town);
        // Town has: forest (direct) + mountain (reverse of mountain→town)
        assert_eq!(town_neighbors.len(), 2);

        let forest_neighbors = t.neighbors(forest);
        // Forest has: river, cave, town (reverse)
        assert_eq!(forest_neighbors.len(), 3);
    }

    #[test]
    fn topology_has_edge() {
        let t = test_topology();
        assert!(t.has_edge(RegionId(0), RegionId(1))); // town → forest
        assert!(t.has_edge(RegionId(1), RegionId(0))); // forest → town (bidi)
        assert!(t.has_edge(RegionId(1), RegionId(4))); // forest → cave (one-way)
        assert!(!t.has_edge(RegionId(4), RegionId(1))); // cave → forest (blocked)
    }

    #[test]
    fn shortest_path_simple() {
        let t = test_topology();
        let path = t.shortest_path(RegionId(0), RegionId(2)).unwrap();
        // Town → Forest → River (cost 5 + 3 = 8)
        assert_eq!(path, vec![RegionId(0), RegionId(1), RegionId(2)]);
    }

    #[test]
    fn shortest_path_around_loop() {
        let t = test_topology();
        let path = t.shortest_path(RegionId(0), RegionId(3)).unwrap();
        // Town → Forest → River → Mountain (5+3+8=16)
        // vs Town ← Mountain reverse (10) — cheaper!
        // Mountain → Town is bidirectional, so Town → Mountain exists at cost 10
        assert_eq!(path.len(), 2); // direct: Town → Mountain
        assert_eq!(path[0], RegionId(0));
        assert_eq!(path[1], RegionId(3));
    }

    #[test]
    fn shortest_path_no_path() {
        let t = test_topology();
        // Cave is one-way in only — you can't get FROM cave TO anywhere
        let path = t.shortest_path(RegionId(4), RegionId(0));
        assert!(path.is_none());
    }

    #[test]
    fn path_cost() {
        let t = test_topology();
        let path = vec![RegionId(0), RegionId(1), RegionId(2)];
        let cost = t.path_cost(&path);
        assert!((cost - 8.0).abs() < 0.01); // 5 + 3
    }

    #[test]
    fn position_cloud_starts_collapsed() {
        let cloud = PositionCloud::at(RegionId(0));
        assert!(cloud.is_collapsed());
        assert_eq!(cloud.most_likely(), Some(RegionId(0)));
        assert!((cloud.probability_at(RegionId(0)) - 1.0).abs() < 1e-10);
    }

    #[test]
    fn position_cloud_diffuses_along_edges() {
        let t = test_topology();
        let mut cloud = PositionCloud::at(RegionId(0)); // starts at town

        // After some time, probability leaks to neighbors
        cloud.diffuse(&t, 0.1, 5.0, None);

        assert!(!cloud.is_collapsed());
        // Still most likely at town (didn't move far)
        let town_prob = cloud.probability_at(RegionId(0));
        assert!(town_prob > 0.0, "some probability should remain at town");

        // Some probability leaked to forest and mountain (neighbors)
        let forest_prob = cloud.probability_at(RegionId(1));
        let mountain_prob = cloud.probability_at(RegionId(3));
        assert!(
            forest_prob > 0.0,
            "probability should leak to forest"
        );
        assert!(
            mountain_prob > 0.0,
            "probability should leak to mountain"
        );
    }

    #[test]
    fn position_cloud_biased_toward_target() {
        let t = test_topology();
        let mut biased = PositionCloud::at(RegionId(0));
        let mut unbiased = PositionCloud::at(RegionId(0));

        // Both diffuse, but biased has a preferred target (river)
        biased.diffuse(&t, 0.1, 5.0, Some(RegionId(2)));
        unbiased.diffuse(&t, 0.1, 5.0, None);

        // Biased caravan should have more probability toward forest
        // (which is on the path to river) than unbiased
        let biased_forest = biased.probability_at(RegionId(1));
        let unbiased_forest = unbiased.probability_at(RegionId(1));
        assert!(
            biased_forest > unbiased_forest,
            "biased should prefer forest (toward river): biased={}, unbiased={}",
            biased_forest,
            unbiased_forest
        );
    }

    #[test]
    fn position_cloud_collapses_on_observation() {
        let t = test_topology();
        let mut cloud = PositionCloud::at(RegionId(0));
        cloud.diffuse(&t, 0.2, 10.0, None);
        assert!(!cloud.is_collapsed());

        // Observer spots the entity at the forest!
        cloud.observe(RegionId(1));
        assert!(cloud.is_collapsed());
        assert_eq!(cloud.most_likely(), Some(RegionId(1)));
        assert!((cloud.probability_at(RegionId(1)) - 1.0).abs() < 1e-10);
    }

    #[test]
    fn dead_end_keeps_probability() {
        let t = test_topology();
        // Start in the cave (dead end, no outgoing edges)
        let mut cloud = PositionCloud::at(RegionId(4));
        cloud.diffuse(&t, 0.5, 10.0, None);

        // All probability stays at cave (nowhere to go)
        assert!(cloud.is_collapsed());
        assert_eq!(cloud.most_likely(), Some(RegionId(4)));
    }

    #[test]
    fn spread_normalizes_weights() {
        let cloud = PositionCloud::spread(vec![
            (RegionId(0), 3.0),
            (RegionId(1), 1.0),
            (RegionId(2), 1.0),
        ]);
        assert!((cloud.probability_at(RegionId(0)) - 0.6).abs() < 0.01);
        assert!((cloud.probability_at(RegionId(1)) - 0.2).abs() < 0.01);
    }
}
