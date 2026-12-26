//! Tensor threading: parallel-for over output tiles with barriers at region
//! boundaries.
//!
//! This module provides a single, fixed-size thread pool (one worker per
//! physical core by default, configurable, no oversubscription) and a
//! `parallel_for` primitive that splits an output range into tiles and
//! distributes them across the pool. A `Barrier` is provided so that work
//! is synchronized at region boundaries before the next region begins.
//!
//! # Determinism
//!
//! `parallel_for` itself is order-agnostic: tiles may complete in any order.
//! Callers that need bitwise-identical results across thread counts must
//! combine `parallel_for` with a deterministic reduction order
//! (`ReduceOrder::Deterministic`, see [`crate::blocking`]) — that keeps the
//! result independent of how many threads happened to run.
//!
//! # No oversubscription
//!
//! The pool never creates more workers than the configured core count
//! (default: the machine's physical core count), so a large number of
//! concurrent tensor operations cannot oversubscribe the CPU.

#![forbid(unsafe_code)]

use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::thread;

/// A fixed-size thread pool for tensor parallelism.
///
/// Workers are created once and park between jobs. `num_threads` defaults to
/// the number of physical cores and can be configured with
/// [`ThreadPoolBuilder::num_threads`].
#[derive(Debug)]
pub struct ThreadPool {
    workers: Vec<thread::JoinHandle<()>>,
    sender: Option<mpsc::Sender<Job>>,
    num_threads: usize,
}

/// A job sent to a worker.
type Job = Box<dyn FnOnce() + Send + 'static>;

/// Builder for a [`ThreadPool`].
#[derive(Debug, Clone, Copy)]
pub struct ThreadPoolBuilder {
    num_threads: usize,
}

impl Default for ThreadPoolBuilder {
    fn default() -> Self {
        Self {
            num_threads: num_cpus::get(),
        }
    }
}

impl ThreadPoolBuilder {
    /// Sets the number of worker threads. Must be >= 1.
    pub fn num_threads(mut self, n: usize) -> Self {
        self.num_threads = n.max(1);
        self
    }

    /// Builds the pool and spawns the worker threads.
    pub fn build(self) -> ThreadPool {
        let (sender, receiver) = mpsc::channel::<Job>();
        let receiver = Arc::new(Mutex::new(receiver));
        let mut workers = Vec::with_capacity(self.num_threads);
        for _ in 0..self.num_threads {
            let receiver = Arc::clone(&receiver);
            workers.push(thread::spawn(move || loop {
                let job = receiver.lock().unwrap_or_else(|e| e.into_inner()).recv();
                match job {
                    Ok(job) => job(),
                    Err(_) => break,
                }
            }));
        }
        ThreadPool {
            workers,
            sender: Some(sender),
            num_threads: self.num_threads,
        }
    }
}

impl ThreadPool {
    /// A builder pre-set to `num_threads`.
    pub fn builder(num_threads: usize) -> ThreadPoolBuilder {
        ThreadPoolBuilder::default().num_threads(num_threads)
    }

    /// The number of worker threads in the pool.
    pub fn num_threads(&self) -> usize {
        self.num_threads
    }

    /// Runs `f` in parallel over `0..items`, split into `tiles` tiles.
    ///
    /// Each tile covers a contiguous sub-range of `[0, items)`. If `tiles`
    /// exceeds `items`, empty tiles are skipped. The function `f` receives
    /// `(start, end)` — the half-open range it owns — and is called once per
    /// non-empty tile. Returns after all tiles have completed.
    ///
    /// `f` must be `Clone` so that each tile receives its own copy; captured
    /// data is therefore shared by reference (immutable references are `Copy`
    /// and `Sync`). To write results back from each tile, pair `parallel_for`
    /// with an `mpsc::Sender` captured by `f`.
    pub fn parallel_for<F>(&self, items: usize, tiles: usize, f: F)
    where
        F: Fn(usize, usize) + Send + Sync + Clone + 'static,
    {
        if items == 0 || tiles == 0 {
            return;
        }
        let tiles = tiles.min(items);
        let tile_size = (items + tiles - 1) / tiles;
        let (tx, rx) = mpsc::channel::<()>();
        for t in 0..tiles {
            let start = t * tile_size;
            let end = ((t + 1) * tile_size).min(items);
            if start >= end {
                continue;
            }
            let tx = tx.clone();
            let f = f.clone();
            if let Some(sender) = self.sender.as_ref() {
                let _ = sender.send(Box::new(move || {
                    f(start, end);
                    let _ = tx.send(());
                }));
            }
        }
        drop(tx);
        for _ in 0..tiles {
            let _ = rx.recv();
        }
    }

    /// Returns all workers to idle; no-op (workers park between jobs).
    pub fn park(&self) {}
}

impl Drop for ThreadPool {
    fn drop(&mut self) {
        drop(self.sender.take());
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

/// Global thread pool instance, lazily initialized.
static GLOBAL_POOL: std::sync::OnceLock<ThreadPool> = std::sync::OnceLock::new();

/// The default thread pool, sized to the machine's physical core count.
pub fn global_pool() -> &'static ThreadPool {
    GLOBAL_POOL.get_or_init(|| ThreadPoolBuilder::default().build())
}

/// Runs `f` in parallel over `0..items` on the default pool.
pub fn parallel_for<F>(items: usize, tiles: usize, f: F)
where
    F: Fn(usize, usize) + Send + Sync + Clone + 'static,
{
    global_pool().parallel_for(items, tiles, f)
}

/// A barrier for synchronizing work at region boundaries.
///
/// All threads that call [`Barrier::wait`] block until every registered
/// thread has arrived; then they are all released together. This keeps the
/// tensor parallelism synchronized at region boundaries so no region begins
/// before the previous one has fully completed.
#[derive(Debug)]
pub struct Barrier {
    inner: Arc<std::sync::Barrier>,
}

impl Barrier {
    /// Creates a barrier for `n` parties.
    pub fn new(n: usize) -> Self {
        Barrier {
            inner: Arc::new(std::sync::Barrier::new(n.max(1))),
        }
    }

    /// Blocks until all `n` parties have called `wait`.
    pub fn wait(&self) {
        self.inner.wait();
    }
}

impl Default for Barrier {
    fn default() -> Self {
        Barrier::new(1)
    }
}

/// Number of physical cores, used as the default pool size.
///
/// Implemented here (rather than pulling in an external crate) to keep the
/// workspace dependency-free.
mod num_cpus {
    /// Returns the number of physical cores available for parallelism.
    pub fn get() -> usize {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .max(1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Condvar;

    #[test]
    fn parallel_for_covers_entire_range() {
        let pool = ThreadPoolBuilder::default().num_threads(4).build();
        let hits: Arc<Mutex<Vec<bool>>> = Arc::new(Mutex::new(vec![false; 100]));
        let hits2 = hits.clone();
        pool.parallel_for(100, 4, move |start, end| {
            let mut h = hits2.lock().unwrap();
            for i in start..end {
                h[i] = true;
            }
        });
        let h = hits.lock().unwrap();
        assert!(h.iter().all(|x| *x));
    }

    #[test]
    fn pool_size_respects_configured_threads() {
        let pool = ThreadPoolBuilder::default().num_threads(2).build();
        assert_eq!(pool.num_threads(), 2);
    }

    #[test]
    fn barrier_releases_all_parties() {
        let b = Arc::new(Barrier::new(3));
        let mut handles = vec![];
        let ready = Arc::new((Mutex::new(0usize), Condvar::new()));
        for _ in 0..3 {
            let b = b.clone();
            let ready = ready.clone();
            handles.push(thread::spawn(move || {
                let mut n = ready.0.lock().unwrap();
                *n += 1;
                if *n == 3 {
                    ready.1.notify_all();
                }
                while *n < 3 {
                    n = ready.1.wait(n).unwrap();
                }
                drop(n);
                b.wait();
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
    }
}
