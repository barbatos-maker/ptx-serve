use super::*;
use std::collections::{BTreeSet, HashMap};

type Edge = (usize, Arc<[TokenId]>);
struct Node {
    edge: Edge,
    block: Block,
    children: usize,
    last_used: u64,
}

/// Block-radix cache scoped to one model and page pool. Flat storage avoids
/// recursion when dropping very long contexts. Partial pages remain private.
pub struct RadixCache {
    pool: BlockPool,
    nodes: HashMap<usize, Node>,
    edges: HashMap<usize, HashMap<Arc<[TokenId]>, usize>>,
    leaves: BTreeSet<(u64, usize)>,
    clock: u64,
    next_id: usize,
}

impl RadixCache {
    pub fn new(pool: BlockPool) -> Self {
        Self {
            pool,
            nodes: HashMap::new(),
            edges: HashMap::new(),
            leaves: BTreeSet::new(),
            clock: 0,
            next_id: 1,
        }
    }
    pub fn blocks(&self) -> usize {
        self.nodes.len()
    }
    fn touch(&mut self, id: usize) {
        self.clock += 1;
        let node = self.nodes.get_mut(&id).unwrap();
        if node.children == 0 {
            self.leaves.remove(&(node.last_used, id));
            self.leaves.insert((self.clock, id));
        }
        node.last_used = self.clock;
    }
    /// Return the longest complete matching prefix. Each returned block is
    /// pinned until this sequence releases it. Restore recurrent state separately.
    pub fn lookup(&mut self, tokens: &[TokenId]) -> PagedKv {
        let mut seq = PagedKv::new(self.pool.clone());
        let mut parent = 0;
        for part in tokens.chunks_exact(self.pool.block_tokens()) {
            let Some(&id) = self
                .edges
                .get(&parent)
                .and_then(|children| children.get(part))
            else {
                break;
            };
            self.touch(id);
            seq.pages.push_back(self.nodes[&id].block.clone());
            seq.len += self.pool.block_tokens();
            parent = id;
        }
        seq
    }
    /// Publish the complete blocks of a matching token sequence.
    pub fn insert(&mut self, tokens: &[TokenId], seq: &PagedKv) -> Result<usize> {
        if !Arc::ptr_eq(&self.pool.0, &seq.pool.0)
            || seq.window.is_some()
            || seq.len != tokens.len()
            || !seq.drafts.is_empty()
        {
            return Err(KvError::InvalidPrefix);
        }
        let parts = tokens.chunks_exact(self.pool.block_tokens());
        // A page can only be published under one token path. A second edge
        // would return incorrect KV and keep both leaves pinned forever.
        // Validate the whole path before changing tree or LRU state.
        let mut existing = Some(0);
        for (part, block) in parts.clone().zip(&seq.pages) {
            existing = existing.and_then(|id| self.edges.get(&id)?.get(part).copied());
            if block.ref_count() > 1
                && existing.is_none_or(|id| self.nodes[&id].block.id() != block.id())
            {
                return Err(KvError::InvalidPrefix);
            }
        }
        let before = self.blocks();
        let mut parent = 0;
        for (part, block) in parts.zip(&seq.pages) {
            if let Some(&id) = self
                .edges
                .get(&parent)
                .and_then(|children| children.get(part))
            {
                self.touch(id);
                parent = id;
                continue;
            }
            if let Some(p) = self.nodes.get_mut(&parent) {
                self.leaves.remove(&(p.last_used, parent));
                p.children += 1;
            }
            let id = self.next_id;
            self.next_id += 1;
            let edge = (parent, Arc::<[TokenId]>::from(part));
            self.edges
                .entry(parent)
                .or_default()
                .insert(edge.1.clone(), id);
            self.nodes.insert(
                id,
                Node {
                    edge,
                    block: block.clone(),
                    children: 0,
                    last_used: 0,
                },
            );
            self.touch(id);
            parent = id;
        }
        Ok(self.blocks() - before)
    }

    /// Evict up to count unpinned leaves, promoting newly childless parents.
    pub fn evict_lru(&mut self, count: usize) -> usize {
        let mut removed = 0;
        while removed < count {
            let Some(&(age, id)) = self
                .leaves
                .iter()
                .find(|(_, id)| self.nodes[id].block.ref_count() == 1)
            else {
                break;
            };
            self.leaves.remove(&(age, id));
            let node = self.nodes.remove(&id).unwrap();
            let parent = node.edge.0;
            let children = self.edges.get_mut(&parent).unwrap();
            children.remove(&node.edge.1);
            if children.is_empty() {
                self.edges.remove(&parent);
            }
            if let Some(p) = self.nodes.get_mut(&parent) {
                p.children -= 1;
                if p.children == 0 {
                    self.leaves.insert((p.last_used, parent));
                }
            }
            removed += 1;
        }
        removed
    }
}

/// A reference into the backend's host arena. The backend owns the payloads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct L2Entry {
    pub offset: usize,
    pub bytes: usize,
}

/// Metadata for one model revision. Clear on reload and before VMM sleep.
#[derive(Default)]
pub struct HostL2Cache {
    entries: HashMap<Option<KvLayout>, HashMap<Vec<TokenId>, L2Entry>>,
    bytes: usize,
    capacity: usize,
}
impl HostL2Cache {
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity,
            ..Self::default()
        }
    }
    pub fn bytes(&self) -> usize {
        self.bytes
    }
    pub fn get(&self, prefix: &[TokenId]) -> Option<L2Entry> {
        self.entries.get(&None)?.get(prefix).copied()
    }
    /// Compressed blocks are in a separate namespace from legacy native pages.
    pub fn get_block(&self, prefix: &[TokenId], layout: KvLayout) -> Option<L2Entry> {
        self.entries.get(&Some(layout))?.get(prefix).copied()
    }
    /// The arena span contains exactly one block (all K bytes, then all V)
    /// ending at this prefix. Reject overlapping live regions across layouts.
    pub fn insert_block(
        &mut self,
        prefix: Vec<TokenId>,
        layout: KvLayout,
        entry: L2Entry,
    ) -> Result<Option<L2Entry>> {
        if entry.bytes != layout.bytes_per_block() {
            return Err(KvError::InvalidL2);
        }
        self.store(prefix, Some(layout), entry)
    }
    pub fn insert(&mut self, prefix: Vec<TokenId>, entry: L2Entry) -> Result<Option<L2Entry>> {
        self.store(prefix, None, entry)
    }
    fn store(
        &mut self,
        prefix: Vec<TokenId>,
        layout: Option<KvLayout>,
        entry: L2Entry,
    ) -> Result<Option<L2Entry>> {
        let block_tokens = layout.map_or(BLOCK_TOKENS, |l| l.config.block_tokens);
        let previous = self
            .entries
            .get(&layout)
            .and_then(|map| map.get(&prefix))
            .map_or(0, |v| v.bytes);
        let remaining = self.bytes - previous;
        if prefix.is_empty()
            || !prefix.len().is_multiple_of(block_tokens)
            || entry.bytes == 0
            || entry
                .offset
                .checked_add(entry.bytes)
                .is_none_or(|end| end > self.capacity)
            || entry.bytes > self.capacity - remaining
        {
            return Err(KvError::InvalidL2);
        }
        for (key, entries) in &self.entries {
            if (layout.is_some() || key.is_some())
                && entries.iter().any(|(tokens, old)| {
                    (key != &layout || tokens != &prefix)
                        && old.offset < entry.offset + entry.bytes
                        && entry.offset < old.offset + old.bytes
                })
            {
                return Err(KvError::InvalidL2);
            }
        }
        self.bytes = remaining + entry.bytes;
        Ok(self
            .entries
            .entry(layout)
            .or_default()
            .insert(prefix, entry))
    }
    pub fn evict_all_l2_for_sleep(&mut self) -> usize {
        self.entries = HashMap::new();
        std::mem::take(&mut self.bytes)
    }
}
