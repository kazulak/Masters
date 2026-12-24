//! Litmus tests for the C++11 / Rust memory model, run on real hardware.
//!
//! Safe Rust cannot express a data race, so every shared access here is an atomic and the only
//! question is which `Ordering` it uses. The runner is the same as the Java one: two actor threads
//! sweep the same batch of slots, released together by a spin barrier.

use std::hint::spin_loop;
use std::sync::atomic::{fence, AtomicI32, AtomicUsize, Ordering, Ordering::*};
use std::thread;

pub const BATCH: usize = 1024;

pub trait Test: Sync {
    fn outcomes(&self) -> &'static [&'static str];
    fn actor1(&self, i: usize);
    fn actor2(&self, i: usize);
    fn outcome(&self, i: usize) -> usize;
    fn reset(&self);
}

/// Runs `batches` x `BATCH` samples and returns how often each outcome was seen.
pub fn run(test: &impl Test, batches: usize) -> Vec<u64> {
    let mut counts = vec![0; test.outcomes().len()];
    let arrived = AtomicUsize::new(0);
    thread::scope(|s| {
        s.spawn(|| {
            for b in 0..batches {
                barrier(&arrived, 2 * b);
                (0..BATCH).for_each(|i| test.actor2(i));
                barrier(&arrived, 2 * b + 1);
            }
        });
        for b in 0..batches {
            barrier(&arrived, 2 * b);
            (0..BATCH).for_each(|i| test.actor1(i));
            barrier(&arrived, 2 * b + 1);
            // The barrier's SeqCst operations order both actors' writes before these reads.
            (0..BATCH).for_each(|i| counts[test.outcome(i)] += 1);
            test.reset();
        }
    });
    counts
}

/// Spin barrier for two threads: phase p completes once 2 * (p + 1) arrivals have happened.
fn barrier(arrived: &AtomicUsize, phase: usize) {
    arrived.fetch_add(1, SeqCst);
    while arrived.load(SeqCst) < 2 * (phase + 1) {
        spin_loop();
    }
}

#[derive(Default)]
struct Slot {
    a: AtomicI32,
    b: AtomicI32,
    r1: AtomicI32,
    r2: AtomicI32,
}

fn slots() -> Vec<Slot> {
    (0..BATCH).map(|_| Slot::default()).collect()
}

fn clear(slots: &[Slot]) {
    for s in slots {
        for v in [&s.a, &s.b, &s.r1, &s.r2] {
            v.store(0, Relaxed);
        }
    }
}

/// Store buffering: `x = 1; r1 = y` against `y = 1; r2 = x`. r1 = r2 = 0 is not sequentially
/// consistent. Release/Acquire does not forbid it: it orders a store before *later* accesses of
/// the reader, but says nothing about a store followed by a load in the same thread. Only SeqCst
/// accesses (a single total order) or a SeqCst fence between store and load rule it out.
pub struct StoreBuffering {
    store: Ordering,
    load: Ordering,
    full_fence: bool,
    slots: Vec<Slot>,
}

pub const SB_OUTCOMES: &[&str] = &["r1=0 r2=0 (non-SC)", "r1=0 r2=1", "r1=1 r2=0", "r1=1 r2=1"];
pub const SB_FORBIDDEN: usize = 0;

impl StoreBuffering {
    pub fn new(store: Ordering, load: Ordering, full_fence: bool) -> Self {
        StoreBuffering {
            store,
            load,
            full_fence,
            slots: slots(),
        }
    }
    fn side(&self, mine: &AtomicI32, other: &AtomicI32, result: &AtomicI32) {
        mine.store(1, self.store);
        if self.full_fence {
            fence(SeqCst);
        }
        result.store(other.load(self.load), Relaxed);
    }
}

impl Test for StoreBuffering {
    fn outcomes(&self) -> &'static [&'static str] {
        SB_OUTCOMES
    }
    fn actor1(&self, i: usize) {
        let s = &self.slots[i];
        self.side(&s.a, &s.b, &s.r1);
    }
    fn actor2(&self, i: usize) {
        let s = &self.slots[i];
        self.side(&s.b, &s.a, &s.r2);
    }
    fn outcome(&self, i: usize) -> usize {
        let s = &self.slots[i];
        (2 * s.r1.load(Relaxed) + s.r2.load(Relaxed)) as usize
    }
    fn reset(&self) {
        clear(&self.slots);
    }
}

/// Message passing: `data = 42; ready = 1` against `r1 = ready; r2 = data`. The data accesses are
/// always Relaxed; only the flag's ordering changes. A Release store read by an Acquire load
/// creates happens-before, so seeing ready = 1 implies seeing data = 42. With Relaxed the model
/// allows ready = 1, data = 0; x86 will not show it (TSO keeps stores and loads in order) but
/// ARM can, and the compiler may reorder relaxed accesses anywhere.
pub struct MessagePassing {
    store: Ordering,
    load: Ordering,
    slots: Vec<Slot>,
}

pub const MP_OUTCOMES: &[&str] = &[
    "ready=0 data=0",
    "ready=0 data=42",
    "ready=1 data=0 (broken)",
    "ready=1 data=42",
];
pub const MP_FORBIDDEN: usize = 2;

impl MessagePassing {
    pub fn new(store: Ordering, load: Ordering) -> Self {
        MessagePassing {
            store,
            load,
            slots: slots(),
        }
    }
}

impl Test for MessagePassing {
    fn outcomes(&self) -> &'static [&'static str] {
        MP_OUTCOMES
    }
    fn actor1(&self, i: usize) {
        let s = &self.slots[i];
        s.a.store(42, Relaxed);
        s.b.store(1, self.store);
    }
    fn actor2(&self, i: usize) {
        let s = &self.slots[i];
        s.r1.store(s.b.load(self.load), Relaxed);
        s.r2.store(s.a.load(Relaxed), Relaxed);
    }
    fn outcome(&self, i: usize) -> usize {
        let s = &self.slots[i];
        (2 * s.r1.load(Relaxed) + i32::from(s.r2.load(Relaxed) == 42)) as usize
    }
    fn reset(&self) {
        clear(&self.slots);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BATCHES: usize = 1000;

    #[test]
    fn sb_seqcst_is_sequentially_consistent() {
        let counts = run(&StoreBuffering::new(SeqCst, SeqCst, false), BATCHES);
        assert_eq!(counts[SB_FORBIDDEN], 0, "{counts:?}");
    }

    #[test]
    fn sb_relaxed_with_seqcst_fence_is_sequentially_consistent() {
        let counts = run(&StoreBuffering::new(Relaxed, Relaxed, true), BATCHES);
        assert_eq!(counts[SB_FORBIDDEN], 0, "{counts:?}");
    }

    #[test]
    fn mp_release_acquire_never_sees_flag_without_data() {
        let counts = run(&MessagePassing::new(Release, Acquire), BATCHES);
        assert_eq!(counts[MP_FORBIDDEN], 0, "{counts:?}");
    }

    /// Without real overlap of the actors the tests above would pass vacuously.
    #[test]
    fn harness_interleaves_actors() {
        let counts = run(&StoreBuffering::new(SeqCst, SeqCst, false), BATCHES);
        assert!(counts[3] > 0 && counts[1] + counts[2] > 0, "{counts:?}");
    }
}
