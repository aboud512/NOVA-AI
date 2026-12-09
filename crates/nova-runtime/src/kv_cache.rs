//! The paged KV cache (`MEMORY_ENGINE_SPEC.md` §6).
//!
//! The KV cache is a paged region: fixed-size pages, allocated on demand,
//! released by eviction. The page size is expressed in **tokens** and the
//! physical byte size of a page is derived from the layer count, head count,
//! head dimension, element size and KV quantisation scheme.
//!
//! Two sequences sharing a token prefix share the corresponding physical
//! pages. Sharing is keyed by a content hash over the token prefix together
//! with the model identity, the KV quantisation scheme and the page-token
//! count, so pages are shared only when their contents are provably
//! identical. A page whose contents are about to diverge is copied before
//! mutation (copy-on-write); a shared page is never mutated in place.
//!
//! Every loaded page is charged to the hierarchical ledger of `nova-budget`;
//! shared pages are charged once, to their physical owner. Eviction is LRU
//! and is counted. On `Drop`, every outstanding page reservation is released.

#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::collections::hash_map::DefaultHasher;

use nova_budget::{BudgetPath, Ledger, ReservationId};
use nova_errors::Diagnostic;

/// The registered code of an excessive-eviction warning (`NOVA4014`
/// `memory_pressure`).
pub const EXCESSIVE_EVICTION: &str = "NOVA4014";

/// The KV quantisation scheme. Only storage accounting differs; no
/// dequantisation math is performed in this unit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum KVQuant {
    /// No quantisation: elements keep their dtype size.
    None,
    /// INT8 symmetric, one byte per element plus a per-head scale.
    Int8Sym,
    /// INT4, four bits per element (packed, rounded up).
    Int4,
}

/// The element storage type for KV pages.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum KVDtype {
    F32,
    F16,
    BF16,
    I8,
}

impl KVDtype {
    pub fn bytes_per_element(self) -> u64 {
        match self {
            KVDtype::F32 => 4,
            KVDtype::F16 => 2,
            KVDtype::BF16 => 2,
            KVDtype::I8 => 1,
        }
    }
}

/// Configuration of the KV cache.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KvCacheConfig {
    /// Page size in tokens. Default 32; must be > 0.
    pub page_tokens: u32,
    /// Number of transformer layers.
    pub layers: u32,
    /// Number of query/key heads.
    pub heads: u32,
    /// Head dimension.
    pub head_dim: u32,
    /// Element storage dtype.
    pub dtype: KVDtype,
    /// KV quantisation scheme.
    pub kv_quant: KVQuant,
}

impl Default for KvCacheConfig {
    fn default() -> Self {
        KvCacheConfig {
            page_tokens: 32,
            layers: 1,
            heads: 1,
            head_dim: 1,
            dtype: KVDtype::F16,
            kv_quant: KVQuant::None,
        }
    }
}

impl KvCacheConfig {
    /// Physical byte size of one page.
    ///
    /// A page holds `page_tokens` tokens. Each token stores K and V for
    /// every layer, head and head dimension: `2 * layers * heads * head_dim`
    /// elements per token. Quantisation reduces the per-element size;
    /// `int8_sym` additionally stores one f32 scale per head per K/V.
    pub fn page_bytes(&self) -> u64 {
        if self.page_tokens == 0 || self.layers == 0 || self.heads == 0 || self.head_dim == 0 {
            return 0;
        }
        let elem_bytes = match self.kv_quant {
            KVQuant::None => self.dtype.bytes_per_element(),
            KVQuant::Int8Sym => 1,
            KVQuant::Int4 => 1,
        };
        let elems_per_token: u64 =
            2 * self.layers as u64 * self.heads as u64 * self.head_dim as u64;
        let mut bytes = elems_per_token * elem_bytes * self.page_tokens as u64;
        if self.kv_quant == KVQuant::Int4 {
            // 4 bits per element: round up to whole bytes.
            bytes = (bytes + 1) / 2;
        }
        if self.kv_quant == KVQuant::Int8Sym {
            // One f32 scale per head, per K and per V.
            bytes += 2 * self.heads as u64 * 4;
        }
        bytes
    }
}

/// Identifier of a physical page.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PageId(pub u64);

/// The reference state of a physical page.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PageState {
    /// Shared by one or more sequences (never mutated in place).
    Shared,
    /// Privately owned by one sequence (may be mutated in place).
    Private,
    /// Evicted; its bytes have been released.
    Evicted,
}

/// The identity of a prefix, for sharing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PrefixKey(pub u64);

/// A physical page. Each page carries its own budget reservation.
#[derive(Debug, Clone)]
struct Page {
    state: PageState,
    /// Number of live references (sequences + owning prefix).
    ref_count: u32,
    /// The reservation that paid for this page's bytes.
    reservation: ReservationId,
}

/// A reference from a sequence to a physical page.
#[derive(Debug, Clone)]
pub struct PageRef {
    pub page: PageId,
    /// First token index covered by this page.
    pub start_token: u64,
}

/// The paged KV cache.
#[derive(Debug)]
pub struct KvCache<'a> {
    config: KvCacheConfig,
    page_bytes: u64,
    /// The shared accountant.
    ledger: &'a mut Ledger,
    /// The budget path every page charge uses.
    usage: BudgetPath,
    /// Physical pages, indexed by PageId.
    pages: Vec<Page>,
    /// Free page ids (from evicted pages).
    free_pages: Vec<PageId>,
    /// Per-sequence page table: sequence id -> ordered page refs.
    sequences: HashMap<u64, Vec<PageRef>>,
    /// Prefix sharing: prefix key -> shared physical page ids (in order).
    prefixes: HashMap<PrefixKey, Vec<PageId>>,
    /// LRU order: least recently used at the front.
    lru: Vec<PageId>,
    /// Number of evictions performed.
    evictions: u64,
}

impl<'a> KvCache<'a> {
    /// Creates a KV cache with the given configuration, charging pages
    /// against `usage` through the shared `ledger`.
    ///
    /// Returns an error when `page_tokens` is zero (a cache with no pages is
    /// meaningless; the default is 32).
    pub fn new(
        config: KvCacheConfig,
        usage: &BudgetPath,
        ledger: &'a mut Ledger,
    ) -> Result<KvCache<'a>, Diagnostic> {
        if config.page_tokens == 0 {
            return Err(Diagnostic::new(
                "NOVA4001",
                "KV cache page_tokens must be greater than zero",
            )
            .with_path("kv_cache.config.page_tokens".to_owned())
            .with_hint("Use the default of 32 or declare a positive page size.".to_owned()));
        }
        let page_bytes = config.page_bytes();
        if page_bytes == 0 {
            return Err(Diagnostic::new(
                "NOVA4001",
                "KV cache page size computes to zero bytes",
            )
            .with_path("kv_cache.config".to_owned())
            .with_hint("Check layers, heads, head_dim and page_tokens.".to_owned()));
        }

        Ok(KvCache {
            config,
            page_bytes,
            ledger,
            usage: usage.clone(),
            pages: Vec::new(),
            free_pages: Vec::new(),
            sequences: HashMap::new(),
            prefixes: HashMap::new(),
            lru: Vec::new(),
            evictions: 0,
        })
    }

    /// The physical byte size of one page.
    pub fn page_bytes(&self) -> u64 {
        self.page_bytes
    }

    /// The number of evictions performed so far.
    pub fn evictions(&self) -> u64 {
        self.evictions
    }

    /// The total resident bytes charged to the ledger.
    pub fn resident_bytes(&self) -> u64 {
        self.pages.iter().filter(|p| p.state != PageState::Evicted).count() as u64 * self.page_bytes
    }

    /// Builds a content hash for a prefix: `hash(prefix_tokens +
    /// model_id + kv_quant + page_tokens)`.
    pub fn prefix_key(
        model_id: &str,
        prefix_tokens: &[u64],
        kv_quant: KVQuant,
        page_tokens: u32,
    ) -> PrefixKey {
        let mut hasher = DefaultHasher::new();
        model_id.hash(&mut hasher);
        for &t in prefix_tokens {
            t.hash(&mut hasher);
        }
        kv_quant.hash(&mut hasher);
        page_tokens.hash(&mut hasher);
        PrefixKey(hasher.finish())
    }

    /// Allocates and attaches `num_pages` private pages to `seq_id`,
    /// charging their bytes to the budget before they are handed out.
    ///
    /// Refused with `NOVA4001`/`NOVA4021` when the budget cannot
    /// accommodate the pages, **before** any page is allocated.
    pub fn attach_sequence(
        &mut self,
        seq_id: u64,
        num_pages: u64,
    ) -> Result<(), Diagnostic> {
        if num_pages == 0 {
            return Ok(());
        }
        let bytes = num_pages * self.page_bytes;
        // Pre-flight check: refuse before allocating any page.
        let check = self
            .ledger
            .try_reserve(&self.usage, bytes)
            .map_err(|error| Diagnostic::new(error.code, error.message))?;
        self.ledger.release(check);

        let mut refs = Vec::with_capacity(num_pages as usize);
        for _ in 0..num_pages {
            let page = self.alloc_private_page()?;
            refs.push(PageRef { page, start_token: 0 });
        }
        self.sequences.insert(seq_id, refs);
        Ok(())
    }

    /// Allocates one private physical page, reserving its bytes first.
    fn alloc_private_page(&mut self) -> Result<PageId, Diagnostic> {
        // Reserve the page's bytes first, whether we reuse an evicted slot
        // or create a new one.
        let reservation = self
            .ledger
            .try_reserve(&self.usage, self.page_bytes)
            .map_err(|error| Diagnostic::new(error.code, error.message))?;
        let id = if let Some(id) = self.free_pages.pop() {
            let page = &mut self.pages[id.0 as usize];
            debug_assert_eq!(page.state, PageState::Evicted);
            page.state = PageState::Private;
            page.ref_count = 1;
            page.reservation = reservation;
            id
        } else {
            let id = PageId(self.pages.len() as u64);
            self.pages.push(Page {
                state: PageState::Private,
                ref_count: 1,
                reservation,
            });
            id
        };
        self.lru_push(id);
        Ok(id)
    }

    fn lru_push(&mut self, id: PageId) {
        self.lru.retain(|x| *x != id);
        self.lru.push(id);
    }

    fn touch(&mut self, id: PageId) {
        self.lru_push(id);
    }

    /// Returns the page refs for `seq_id`, if the sequence exists.
    pub fn sequence_pages(&self, seq_id: u64) -> Option<&[PageRef]> {
        self.sequences.get(&seq_id).map(|v| v.as_slice())
    }

    /// Returns the shared physical pages for `prefix_key`, if the prefix is
    /// known.
    pub fn prefix_pages(&self, key: PrefixKey) -> Option<&[PageId]> {
        self.prefixes.get(&key).map(|v| v.as_slice())
    }

    /// Makes `seq_id` share the shared pages under `prefix_key`, referencing
    /// them without allocating new physical pages. Shared pages are charged
    /// once (already accounted when the prefix was established).
    ///
    /// A miss (unknown prefix) allocates fresh private pages for the
    /// sequence and establishes the prefix under `prefix_key`.
    pub fn use_prefix(
        &mut self,
        seq_id: u64,
        prefix_key: PrefixKey,
        num_pages: u64,
    ) -> Result<(), Diagnostic> {
        if num_pages == 0 {
            return Ok(());
        }
        let bytes = num_pages * self.page_bytes;

        // Hit: share the existing physical pages. No new bytes charged
        // (shared pages are accounted once by their owner). Clone the page
        // ids out of the prefix map before mutating any page state.
        if let Some(shared) = self.prefixes.get(&prefix_key).cloned() {
            let mut refs = Vec::with_capacity(shared.len());
            for (i, &page) in shared.iter().enumerate() {
                let p = &mut self.pages[page.0 as usize];
                p.ref_count += 1;
                if p.state == PageState::Private {
                    p.state = PageState::Shared;
                }
                self.touch(page);
                refs.push(PageRef {
                    page,
                    start_token: i as u64 * self.config.page_tokens as u64,
                });
            }
            self.sequences.insert(seq_id, refs);
            return Ok(());
        }

        // Miss: pre-flight check, then allocate fresh private pages and
        // establish the prefix.
        let check = self
            .ledger
            .try_reserve(&self.usage, bytes)
            .map_err(|error| Diagnostic::new(error.code, error.message))?;
        self.ledger.release(check);
        let mut shared = Vec::with_capacity(num_pages as usize);
        let mut refs = Vec::with_capacity(num_pages as usize);
        for i in 0..num_pages {
            let page = self.alloc_private_page()?;
            let p = &mut self.pages[page.0 as usize];
            p.state = PageState::Shared;
            // The prefix itself holds one reference to each shared page.
            p.ref_count = 2;
            shared.push(page);
            refs.push(PageRef {
                page,
                start_token: i as u64 * self.config.page_tokens as u64,
            });
        }
        self.prefixes.insert(prefix_key, shared);
        self.sequences.insert(seq_id, refs);
        Ok(())
    }

    /// Copy-on-write: before `seq_id` mutates `page_index` within its own
    /// page range, if the referenced page is shared it is copied into a new
    /// private page for `seq_id`. Returns the (possibly new) page id.
    pub fn copy_on_write(
        &mut self,
        seq_id: u64,
        page_index: usize,
    ) -> Result<PageId, Diagnostic> {
        // Extract the referenced page id without holding a borrow across the
        // allocation that follows.
        let page = {
            let seq_refs = self
                .sequences
                .get(&seq_id)
                .ok_or_else(|| {
                    Diagnostic::new("NOVA4001", format!("sequence {seq_id} has no page table"))
                        .with_path("kv_cache.sequence".to_owned())
                })?;
            if page_index >= seq_refs.len() {
                return Err(Diagnostic::new(
                    "NOVA4001",
                    format!("page index {page_index} out of range for sequence {seq_id}"),
                )
                .with_path("kv_cache.page_index".to_owned()));
            }
            seq_refs[page_index].page
        };
        let p = &self.pages[page.0 as usize];
        if p.ref_count <= 1 {
            // Uniquely owned: mutate in place, no copy needed.
            self.touch(page);
            return Ok(page);
        }
        // Shared: allocate a private copy and charge its bytes.
        let new_id = self.alloc_private_page()?;
        // Decrement the shared page's reference count.
        {
            let shared_page = &mut self.pages[page.0 as usize];
            shared_page.ref_count -= 1;
            if shared_page.ref_count == 0 {
                shared_page.state = PageState::Evicted;
                self.evict_page_by_id(page)?;
            }
        }
        let seq_refs = self.sequences.get_mut(&seq_id).expect("sequence exists");
        seq_refs[page_index].page = new_id;
        self.lru_push(new_id);
        Ok(new_id)
    }

    /// Evicts the least-recently-used page that is not referenced.
    pub fn evict_lru(&mut self) -> Result<(), Diagnostic> {
        let victim = self
            .lru
            .iter()
            .find(|id| {
                let p = &self.pages[(*id).0 as usize];
                p.ref_count == 0 && p.state != PageState::Evicted
            })
            .copied();
        match victim {
            Some(id) => self.evict_page_by_id(id),
            None => Ok(()),
        }
    }

    fn evict_page_by_id(&mut self, id: PageId) -> Result<(), Diagnostic> {
        let page = &mut self.pages[id.0 as usize];
        if page.state == PageState::Evicted {
            return Ok(());
        }
        self.ledger.release(page.reservation);
        page.state = PageState::Evicted;
        page.ref_count = 0;
        self.free_pages.push(id);
        self.evictions += 1;
        Ok(())
    }

    /// Releases every page belonging to `seq_id` and removes its page table.
    /// The pages' reference counts are dropped; unreferenced pages become
    /// eligible for LRU eviction but are not evicted immediately.
    pub fn release_sequence(&mut self, seq_id: u64) -> Result<(), Diagnostic> {
        let Some(refs) = self.sequences.remove(&seq_id) else {
            return Ok(());
        };
        for r in &refs {
            let p = &mut self.pages[r.page.0 as usize];
            p.ref_count = p.ref_count.saturating_sub(1);
            self.touch(r.page);
        }
        Ok(())
    }
}

impl Drop for KvCache<'_> {
    fn drop(&mut self) {
        // Release every resident page's reservation so the ledger is
        // balanced when the cache is dropped.
        for page in &mut self.pages {
            if page.state != PageState::Evicted {
                let _ = self.ledger.release(page.reservation);
                page.state = PageState::Evicted;
                page.ref_count = 0;
            }
        }
    }
}
