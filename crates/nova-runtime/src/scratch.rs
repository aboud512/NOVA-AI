//! The scratch allocator (`MEMORY_ENGINE_SPEC.md` §3.6).
//!
//! Per-region working memory: a region reserves **one** scratch block up
//! front, sized by the region's declared working set, and releases it at
//! region exit. The release records the bytes it returned, so the region's
//! exit is observable in the accounting.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use nova_budget::{BudgetPath, Ledger, ReservationId};

/// One scratch block.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScratchBlock {
    /// The block's bytes.
    pub bytes: Vec<u8>,
    /// The reservation that paid for it.
    pub reservation: ReservationId,
    /// The path the block was charged against.
    pub path: BudgetPath,
}

/// The per-region scratch blocks.
#[derive(Debug, Default)]
pub struct Scratch {
    blocks: BTreeMap<String, ScratchBlock>,
}

impl Scratch {
    /// An empty scratch allocator.
    pub fn new() -> Scratch {
        Scratch::default()
    }

    /// The number of live blocks.
    pub fn blocks(&self) -> usize {
        self.blocks.len()
    }

    /// The block filed under a key.
    pub fn block(&self, key: &str) -> Option<&ScratchBlock> {
        self.blocks.get(key)
    }

    /// The key a path's scratch block is filed under.
    pub fn key_for(path: &BudgetPath) -> String {
        path.levels()
            .iter()
            .map(|level| level.as_str())
            .collect::<Vec<_>>()
            .join("/")
    }

    /// Reserves the region's scratch block.
    ///
    /// A region that already holds a block keeps it; the request is not
    /// charged twice.
    pub fn reserve(
        &mut self,
        ledger: &mut Ledger,
        bytes: u64,
        path: &BudgetPath,
    ) -> Result<String, nova_budget::OutOfBudgetError> {
        let key = Scratch::key_for(path);
        if self.blocks.contains_key(&key) {
            return Ok(key);
        }
        let reservation = ledger.try_reserve(path, bytes)?;
        self.blocks.insert(
            key.clone(),
            ScratchBlock {
                bytes: vec![0u8; bytes as usize],
                reservation,
                path: path.clone(),
            },
        );
        Ok(key)
    }

    /// Releases a region's block at region exit.
    ///
    /// Returns the bytes released.
    pub fn release(&mut self, ledger: &mut Ledger, key: &str) -> u64 {
        let Some(block) = self.blocks.remove(key) else {
            return 0;
        };
        ledger.release(block.reservation).unwrap_or(0)
    }
}
