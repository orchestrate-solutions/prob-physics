use std::collections::HashMap;
use crate::property::{PropertyId, PropertyValue};

/// Unique chunk identifier within an object
#[derive(Debug, Clone, Copy, Hash, Eq, PartialEq)]
pub struct ChunkId(pub u64);

/// A chunk is a region of an object with its own properties.
///
/// Objects start as ONE chunk. When something notable happens to a region
/// (dent, heat, damage), that region splits into a sub-chunk with modified
/// properties. The rest inherits parent properties.
///
/// This is copy-on-write for physical objects.
#[derive(Debug, Clone)]
pub struct Chunk {
    pub id: ChunkId,
    /// Properties specific to this chunk (overrides parent)
    properties: HashMap<PropertyId, PropertyValue>,
    /// Sub-chunks (progressive detail)
    children: Vec<Chunk>,
    /// Fraction of parent this chunk represents (0.0 - 1.0)
    pub volume_fraction: f64,
    /// Label for debugging ("tip", "handle", "leg_3_bottom")
    pub label: Option<String>,
}

impl Chunk {
    /// Create a root chunk (the whole object)
    pub fn root() -> Self {
        Self {
            id: ChunkId(0),
            properties: HashMap::new(),
            children: Vec::new(),
            volume_fraction: 1.0,
            label: None,
        }
    }

    /// Create a root chunk with an id
    pub fn with_id(id: u64) -> Self {
        Self {
            id: ChunkId(id),
            properties: HashMap::new(),
            children: Vec::new(),
            volume_fraction: 1.0,
            label: None,
        }
    }

    // ── Properties ──

    /// Set a property on this chunk
    pub fn set_property(&mut self, id: impl Into<PropertyId>, value: PropertyValue) {
        self.properties.insert(id.into(), value);
    }

    /// Set a constant property (shorthand)
    pub fn set_constant(&mut self, id: impl Into<PropertyId>, value: f64) {
        self.properties.insert(id.into(), PropertyValue::constant(value));
    }

    /// Set a probabilistic property (shorthand)
    pub fn set_probabilistic(&mut self, id: impl Into<PropertyId>, mean: f64, std_dev: f64) {
        self.properties.insert(id.into(), PropertyValue::probabilistic(mean, std_dev));
    }

    /// Get a property value. Checks this chunk first, does NOT inherit from parent.
    /// Parent inheritance is handled by the object that owns the chunks.
    pub fn get_property(&self, id: &PropertyId) -> Option<&PropertyValue> {
        self.properties.get(id)
    }

    /// Get a mutable property value
    pub fn get_property_mut(&mut self, id: &PropertyId) -> Option<&mut PropertyValue> {
        self.properties.get_mut(id)
    }

    /// Does this chunk have any properties that differ from default?
    pub fn has_annotations(&self) -> bool {
        !self.properties.is_empty()
    }

    /// How many properties are explicitly set?
    pub fn annotation_count(&self) -> usize {
        self.properties.len()
    }

    /// All property ids on this chunk
    pub fn property_ids(&self) -> Vec<&PropertyId> {
        self.properties.keys().collect()
    }

    // ── Chunking (progressive detail) ──

    /// Split this chunk into two sub-chunks at a given ratio.
    /// Returns the ids of the two new chunks.
    /// The first chunk gets `ratio` of the volume, second gets `1 - ratio`.
    pub fn split(&mut self, ratio: f64, next_id: &mut u64) -> (ChunkId, ChunkId) {
        let ratio = ratio.clamp(0.01, 0.99);

        let id_a = *next_id;
        *next_id += 1;
        let id_b = *next_id;
        *next_id += 1;

        let mut chunk_a = Chunk::with_id(id_a);
        chunk_a.volume_fraction = self.volume_fraction * ratio;

        let mut chunk_b = Chunk::with_id(id_b);
        chunk_b.volume_fraction = self.volume_fraction * (1.0 - ratio);

        // Children inherit parent properties
        for (prop_id, prop_val) in &self.properties {
            chunk_a.properties.insert(prop_id.clone(), prop_val.clone());
            chunk_b.properties.insert(prop_id.clone(), prop_val.clone());
        }

        self.children.push(chunk_a);
        self.children.push(chunk_b);

        (ChunkId(id_a), ChunkId(id_b))
    }

    /// Get a child chunk by id (recursive search)
    pub fn get_child(&self, id: ChunkId) -> Option<&Chunk> {
        for child in &self.children {
            if child.id == id {
                return Some(child);
            }
            if let Some(found) = child.get_child(id) {
                return Some(found);
            }
        }
        None
    }

    /// Get a mutable child chunk by id (recursive search)
    pub fn get_child_mut(&mut self, id: ChunkId) -> Option<&mut Chunk> {
        for child in &mut self.children {
            if child.id == id {
                return Some(child);
            }
            if let Some(found) = child.get_child_mut(id) {
                return Some(found);
            }
        }
        None
    }

    /// Number of direct children
    pub fn child_count(&self) -> usize {
        self.children.len()
    }

    /// Total chunk count (recursive, including self)
    pub fn total_chunks(&self) -> usize {
        1 + self.children.iter().map(|c| c.total_chunks()).sum::<usize>()
    }

    /// Check if two sibling chunks can merge (properties converged).
    /// Returns true if all shared properties have distributions within `threshold`
    /// of each other.
    pub fn can_merge_with(&self, other: &Chunk, threshold: f64) -> bool {
        // Collect all property ids from both chunks
        let all_props: std::collections::HashSet<&PropertyId> = self
            .properties
            .keys()
            .chain(other.properties.keys())
            .collect();

        for prop_id in all_props {
            let a = self.properties.get(prop_id);
            let b = other.properties.get(prop_id);

            match (a, b) {
                (Some(va), Some(vb)) => {
                    // Both have the property — check if means are close enough
                    if (va.mean() - vb.mean()).abs() > threshold {
                        return false;
                    }
                }
                (Some(_), None) | (None, Some(_)) => {
                    // One has it, other doesn't — can't merge
                    return false;
                }
                (None, None) => {} // neither — fine
            }
        }
        true
    }

    /// Merge children back into parent (remove children, average properties)
    pub fn merge_children(&mut self) {
        if self.children.is_empty() {
            return;
        }

        // Collect all properties from children, weighted by volume fraction
        let mut merged: HashMap<PropertyId, (f64, f64)> = HashMap::new(); // (weighted_sum, total_weight)

        for child in &self.children {
            for (prop_id, prop_val) in &child.properties {
                let entry = merged.entry(prop_id.clone()).or_insert((0.0, 0.0));
                entry.0 += prop_val.mean() * child.volume_fraction;
                entry.1 += child.volume_fraction;
            }
        }

        // Set merged properties on self
        for (prop_id, (weighted_sum, total_weight)) in merged {
            if total_weight > 0.0 {
                let mean = weighted_sum / total_weight;
                self.set_constant(prop_id.0.as_str(), mean);
            }
        }

        self.children.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn root_chunk_starts_empty() {
        let chunk = Chunk::root();
        assert!(!chunk.has_annotations());
        assert_eq!(chunk.total_chunks(), 1);
        assert_eq!(chunk.volume_fraction, 1.0);
    }

    #[test]
    fn set_and_get_property() {
        let mut chunk = Chunk::root();
        chunk.set_constant("hardness", 7.5);

        let prop = chunk.get_property(&PropertyId::new("hardness")).unwrap();
        assert_eq!(prop.mean(), 7.5);
        assert!(prop.is_resolved());
        assert!(chunk.has_annotations());
    }

    #[test]
    fn split_creates_two_children() {
        let mut chunk = Chunk::root();
        chunk.set_constant("hardness", 7.5);

        let mut next_id = 1u64;
        let (a, b) = chunk.split(0.3, &mut next_id);

        assert_eq!(chunk.child_count(), 2);
        assert_eq!(chunk.total_chunks(), 3);

        // Children inherit properties
        let child_a = chunk.get_child(a).unwrap();
        assert!((child_a.volume_fraction - 0.3).abs() < 1e-10);
        assert_eq!(
            child_a.get_property(&PropertyId::new("hardness")).unwrap().mean(),
            7.5
        );

        let child_b = chunk.get_child(b).unwrap();
        assert!((child_b.volume_fraction - 0.7).abs() < 1e-10);
    }

    #[test]
    fn modify_child_without_affecting_sibling() {
        let mut chunk = Chunk::root();
        chunk.set_constant("temperature", 20.0);

        let mut next_id = 1u64;
        let (a, _b) = chunk.split(0.5, &mut next_id);

        // Heat one half
        let child_a = chunk.get_child_mut(a).unwrap();
        child_a.set_constant("temperature", 800.0);

        // Other half unchanged
        let child_a = chunk.get_child(a).unwrap();
        let child_b = chunk.get_child(ChunkId(2)).unwrap();
        assert_eq!(
            child_a.get_property(&PropertyId::new("temperature")).unwrap().mean(),
            800.0
        );
        assert_eq!(
            child_b.get_property(&PropertyId::new("temperature")).unwrap().mean(),
            20.0
        );
    }

    #[test]
    fn can_merge_when_converged() {
        let mut a = Chunk::with_id(1);
        a.set_constant("temperature", 20.0);

        let mut b = Chunk::with_id(2);
        b.set_constant("temperature", 20.5);

        assert!(a.can_merge_with(&b, 1.0)); // within threshold
        assert!(!a.can_merge_with(&b, 0.1)); // outside threshold
    }

    #[test]
    fn merge_children_averages_properties() {
        let mut chunk = Chunk::root();
        chunk.set_constant("temperature", 100.0);

        let mut next_id = 1u64;
        let (a, b) = chunk.split(0.5, &mut next_id);

        // Heat one half to 200, other stays 100
        chunk.get_child_mut(a).unwrap().set_constant("temperature", 200.0);
        chunk.get_child_mut(b).unwrap().set_constant("temperature", 100.0);

        chunk.merge_children();

        assert_eq!(chunk.child_count(), 0);
        // Average: (200*0.5 + 100*0.5) / 1.0 = 150
        assert_eq!(
            chunk.get_property(&PropertyId::new("temperature")).unwrap().mean(),
            150.0
        );
    }

    #[test]
    fn only_annotate_differences() {
        // A blade starts as one chunk
        let mut blade = Chunk::root();
        blade.set_probabilistic("hardness", 7.5, 0.3);
        blade.set_probabilistic("sharpness", 0.9, 0.05);

        // Total memory: 1 chunk, 2 properties
        assert_eq!(blade.total_chunks(), 1);
        assert_eq!(blade.annotation_count(), 2);

        // A dent happens at the tip — split, annotate only the dent
        let mut next_id = 1u64;
        let (tip, _rest) = blade.split(0.1, &mut next_id); // tip is 10% of blade

        let tip_chunk = blade.get_child_mut(tip).unwrap();
        tip_chunk.set_constant("has_dent", 1.0);
        tip_chunk.set_probabilistic("sharpness", 0.3, 0.1); // dented = less sharp

        // Total memory: 3 chunks, but only the tip has extra annotation
        assert_eq!(blade.total_chunks(), 3);
        // Tip has: hardness (inherited) + sharpness (overridden) + has_dent (new) = 3
        assert_eq!(blade.get_child(tip).unwrap().annotation_count(), 3);
    }
}
