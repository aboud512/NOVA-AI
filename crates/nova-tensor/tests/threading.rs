//! Tests for tensor threading (P5-W4).
//!
//! Covers: parallel-for determinism across thread counts, barrier at region
//! boundaries, and no thread-pool oversubscription.

use nova_tensor::threading::{Barrier, ThreadPoolBuilder};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, mpsc};

#[test]
fn parallel_for_deterministic_across_thread_counts() {
    let items: usize = 10_000;
    // Each tile computes a disjoint slice; results are summed in tile-index
    // order, so the total is independent of the thread count.
    let r1 = parallel_sum(items, 1);
    let r2 = parallel_sum(items, 4);
    let r8 = parallel_sum(items, 8);
    assert_eq!(r1, r2);
    assert_eq!(r1, r8);
}

fn parallel_sum(items: usize, threads: usize) -> f64 {
    let pool = ThreadPoolBuilder::default().num_threads(threads).build();
    let n_tiles = 16;
    let (tx, rx) = mpsc::channel::<(usize, f64)>();
    let tx_for_pool = tx.clone();
    pool.parallel_for(items, n_tiles, move |start, end| {
        let tx = tx_for_pool.clone();
        let mut sum = 0.0f64;
        for i in start..end {
            sum += i as f64;
        }
        let _ = tx.send((start, sum));
    });
    drop(tx);
    let mut sums: Vec<(usize, f64)> = rx.into_iter().collect();
    sums.sort_by_key(|(start, _)| *start);
    sums.into_iter().map(|(_, s)| s).sum()
}

#[test]
fn barrier_synchronizes_region_boundaries() {
    let n: usize = 8;
    let barrier = Arc::new(Barrier::new(n));
    let counter = Arc::new(AtomicUsize::new(0));
    let mut handles = vec![];

    for _ in 0..n {
        let b = barrier.clone();
        let c = counter.clone();
        handles.push(std::thread::spawn(move || {
            // Phase 1: enter the region, announce arrival.
            c.fetch_add(1, Ordering::SeqCst);
            // Barrier: no thread may proceed to phase 2 until all have arrived.
            b.wait();
            // Phase 2: every thread must have passed the barrier.
            assert_eq!(c.load(Ordering::SeqCst), n, "all threads must reach the barrier");
        }));
    }

    for h in handles {
        h.join().unwrap();
    }
}

#[test]
fn pool_does_not_oversubscribe_physical_cores() {
    let physical = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    // Default pool size equals the physical core count (no oversubscription).
    let pool = ThreadPoolBuilder::default().build();
    assert!(pool.num_threads() <= physical.max(1),
        "default pool size {} must not exceed physical cores {}",
        pool.num_threads(), physical);

    // Submit far more tasks than workers; max concurrency must stay within
    // the configured pool size.
    let (tx, rx) = mpsc::channel::<()>();
    let active = Arc::new(AtomicUsize::new(0));
    let max_active = Arc::new(AtomicUsize::new(0));
    for _ in 0..2000 {
        let tx = tx.clone();
        let active = active.clone();
        let max_active = max_active.clone();
        pool.parallel_for(1, 1, move |_start, _end| {
            let cur = active.fetch_add(1, Ordering::SeqCst);
            let _ = max_active.fetch_max(cur + 1, Ordering::SeqCst);
            std::thread::sleep(std::time::Duration::from_millis(2));
            let _ = active.fetch_sub(1, Ordering::SeqCst);
            let _ = tx.send(());
        });
    }
    drop(tx);
    for _ in 0..2000 {
        let _ = rx.recv();
    }
    let max = max_active.load(Ordering::SeqCst);
    assert!(max <= pool.num_threads(),
        "max concurrent workers {} must not exceed pool size {}",
        max, pool.num_threads());
}

#[test]
fn parallel_for_empty_range_is_noop() {
    let pool = ThreadPoolBuilder::default().num_threads(2).build();
    let counter = Arc::new(AtomicUsize::new(0));
    let counter2 = counter.clone();
    pool.parallel_for(0, 4, move |_start, _end| {
        counter2.fetch_add(1, Ordering::SeqCst);
    });
    assert_eq!(counter.load(Ordering::SeqCst), 0);
}
