//! Host-side page tables. A block is returned only after the last sequence
//! and the prefix cache have both released it. No device pointers live here.
mod compression;
pub use compression::*;
mod prefix;
pub use prefix::{HostL2Cache, L2Entry, RadixCache};

use std::{
    collections::{BTreeMap, VecDeque},
    sync::{Arc, Mutex},
};
use thiserror::Error;

pub const BLOCK_TOKENS: usize = 16;
pub type BlockId = u32;
pub type TokenId = u32;

#[derive(Debug, Error, PartialEq, Eq)]
pub enum KvError {
    #[error("invalid KV layout, data or size overflow")]
    InvalidLayout,
    #[error("need {needed} free KV blocks, have {available}")]
    Exhausted { needed: usize, available: usize },
    #[error("invalid length or sliding window")]
    InvalidLength,
    #[error("rollback needs an evicted block or unavailable state")]
    HistoryUnavailable,
    #[error("cannot write a shared prefix block")]
    SharedTail,
    #[error("resolve outstanding draft tokens first")]
    DraftPending,
    #[error("prefix requires committed full-history pages from this pool")]
    InvalidPrefix,
    #[error("invalid or over-budget host cache entry")]
    InvalidL2,
}
type Result<T> = std::result::Result<T, KvError>;

#[derive(Clone)]
pub struct BlockPool(Arc<Mutex<Vec<BlockId>>>, usize);

struct Lease {
    id: BlockId,
    pool: BlockPool,
}
impl Drop for Lease {
    fn drop(&mut self) {
        self.pool.0.lock().unwrap().push(self.id);
    }
}
#[derive(Clone)]
pub struct Block(Arc<Lease>);
impl Block {
    pub fn id(&self) -> BlockId {
        self.0.id
    }
    pub fn ref_count(&self) -> usize {
        Arc::strong_count(&self.0)
    }
}

impl BlockPool {
    pub fn new(blocks: u32) -> Self {
        Self(
            Arc::new(Mutex::new((0..blocks).rev().collect())),
            BLOCK_TOKENS,
        )
    }
    /// Construct page metadata from the same validated layout as the arena.
    pub fn for_layout(layout: KvLayout, vram_bytes: usize) -> Result<Self> {
        let count = u32::try_from(layout.max_blocks_for_vram_bytes(vram_bytes))
            .map_err(|_| KvError::InvalidLayout)?;
        Ok(Self(Self::new(count).0, layout.config.block_tokens))
    }
    pub fn block_tokens(&self) -> usize {
        self.1
    }
    pub fn available(&self) -> usize {
        self.0.lock().unwrap().len()
    }
    /// All or nothing, including when another sequence allocates concurrently.
    pub fn allocate(&self, count: usize) -> Result<Vec<Block>> {
        let mut free = self.0.lock().unwrap();
        let available = free.len();
        if count > available {
            return Err(KvError::Exhausted {
                needed: count,
                available,
            });
        }
        let ids = free.split_off(available - count);
        drop(free);
        Ok(ids
            .into_iter()
            .rev()
            .map(|id| {
                Block(Arc::new(Lease {
                    id,
                    pool: self.clone(),
                }))
            })
            .collect())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum RecurrentKind {
    Gdn,
    Ssm,
    Sconv,
}

/// One independently replaceable state per logical layer and recurrence.
/// Cloning a checkpoint shares unchanged slot payloads.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HybridState {
    slots: BTreeMap<(u32, RecurrentKind), Arc<[u8]>>,
}
impl HybridState {
    pub fn set(&mut self, layer: u32, kind: RecurrentKind, bytes: impl Into<Arc<[u8]>>) {
        self.slots.insert((layer, kind), bytes.into());
    }
    pub fn get(&self, layer: u32, kind: RecurrentKind) -> Option<&[u8]> {
        self.slots.get(&(layer, kind)).map(AsRef::as_ref)
    }
}

pub struct PagedKv {
    pool: BlockPool,
    pages: VecDeque<Block>,
    first_page: usize,
    len: usize,
    window: Option<usize>,
    state: HybridState,
    // State immediately before each tentative token, in absolute token order.
    drafts: Vec<HybridState>,
}

impl PagedKv {
    pub fn new(pool: BlockPool) -> Self {
        Self {
            pool,
            pages: VecDeque::new(),
            first_page: 0,
            len: 0,
            window: None,
            state: HybridState::default(),
            drafts: Vec::new(),
        }
    }
    pub fn sliding(pool: BlockPool, window: usize) -> Result<Self> {
        if window == 0 {
            return Err(KvError::InvalidLength);
        }
        Ok(Self {
            window: Some(window),
            ..Self::new(pool)
        })
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn first_token(&self) -> usize {
        self.first_page * self.pool.block_tokens()
    }
    pub fn block_ids(&self) -> impl ExactSizeIterator<Item = BlockId> + '_ {
        self.pages.iter().map(Block::id)
    }
    pub fn state(&self) -> &HybridState {
        &self.state
    }
    pub fn committed_len(&self) -> usize {
        self.len - self.drafts.len()
    }
    fn first_needed(&self, len: usize) -> usize {
        len.saturating_sub(self.window.unwrap_or(len)) / self.pool.block_tokens()
    }

    /// Advance a committed sequence, recycling pages wholly outside its window.
    /// The first partial page is retained until its final token leaves the window.
    pub fn append(&mut self, count: usize) -> Result<()> {
        if !self.drafts.is_empty() {
            return Err(KvError::DraftPending);
        }
        let len = self.len.checked_add(count).ok_or(KvError::InvalidLength)?;
        self.grow(len, self.first_needed(len))
    }
    pub fn set_state(&mut self, state: HybridState) -> Result<()> {
        if !self.drafts.is_empty() {
            return Err(KvError::DraftPending);
        }
        self.state = state;
        Ok(())
    }
    /// Pin the current window until verification resolves the speculative suffix.
    pub fn append_draft(&mut self, next: HybridState) -> Result<()> {
        let len = self.len.checked_add(1).ok_or(KvError::InvalidLength)?;
        self.grow(len, self.first_page)?;
        self.drafts.push(std::mem::replace(&mut self.state, next));
        Ok(())
    }
    fn grow(&mut self, len: usize, first: usize) -> Result<()> {
        let needed = len.div_ceil(self.pool.block_tokens()) - first;
        let extra = needed.saturating_sub(self.pages.len());
        // Only sliding sequences recycle. Their pages never enter the shared tree.
        let fresh = if extra > 0 {
            self.pool.allocate(extra)?
        } else {
            Vec::new()
        };
        let expired = (first - self.first_page).min(self.pages.len());
        self.pages.rotate_left(expired);
        self.pages.truncate(needed);
        self.pages.extend(fresh);
        self.first_page = first;
        self.len = len;
        Ok(())
    }

    /// Accept tokens through the absolute length and discard the rest. The
    /// caller must supply state snapshots for speculative recurrent updates.
    pub fn truncate_to(&mut self, len: usize) -> Result<()> {
        if len > self.len {
            return Err(KvError::InvalidLength);
        }
        let first = self.first_needed(len);
        let end = len.div_ceil(self.pool.block_tokens());
        let committed = self.committed_len();
        if len != 0
            && (first < self.first_page
                || (len < committed
                    && !self.drafts.first().unwrap_or(&self.state).slots.is_empty()))
        {
            return Err(KvError::HistoryUnavailable);
        }
        if !len.is_multiple_of(self.pool.block_tokens())
            && self.pages[end - 1 - self.first_page].ref_count() > 1
        {
            return Err(KvError::SharedTail);
        }
        if len == 0 {
            self.pages.clear();
            self.state = HybridState::default();
        } else {
            self.pages.truncate(end - self.first_page);
            self.pages.drain(..first - self.first_page);
            if len < committed {
                self.state = HybridState::default();
            } else if len < self.len {
                self.state = self.drafts[len - committed].clone();
            }
        }
        self.drafts.clear();
        self.len = len;
        self.first_page = first;
        Ok(())
    }
}
