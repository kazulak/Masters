//! The bugs of `examples.py`, written as ordinary Rust concurrent code.
//!
//! Normally the types below are `std::sync`. Built with `RUSTFLAGS="--cfg loom"` they are
//! `loom::sync`: the same code, but every atomic access and lock is a point where loom's
//! scheduler can switch threads, and every atomic load may return any value the C11 memory
//! model allows. `tests/loom.rs` then runs each case under all such executions.

pub mod sync {
    #[cfg(loom)]
    pub use loom::sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc, Mutex,
    };
    #[cfg(not(loom))]
    pub use std::sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc, Mutex,
    };
}

use sync::{AtomicBool, AtomicUsize, Mutex, Ordering};

// Lost update. Each access is atomic, but load-then-store is two steps and another thread
// can increment in between; fetch_add is one indivisible read-modify-write.

pub fn increment_racy(counter: &AtomicUsize) {
    let v = counter.load(Ordering::SeqCst);
    counter.store(v + 1, Ordering::SeqCst);
}

pub fn increment(counter: &AtomicUsize) {
    counter.fetch_add(1, Ordering::SeqCst);
}

// High-level data race. There is no data race at all in the Rust sense (all accesses are
// atomic), yet a reader can see x moved and y not: the invariant x == y spans two locations.

#[derive(Default)]
pub struct SplitPoint {
    x: AtomicUsize,
    y: AtomicUsize,
}

impl SplitPoint {
    pub fn move_to(&self, v: usize) {
        self.x.store(v, Ordering::SeqCst);
        self.y.store(v, Ordering::SeqCst);
    }

    pub fn read(&self) -> (usize, usize) {
        (self.x.load(Ordering::SeqCst), self.y.load(Ordering::SeqCst))
    }
}

/// The fix: one lock protects the whole view {x, y}.
#[derive(Default)]
pub struct Point(Mutex<(usize, usize)>);

impl Point {
    pub fn move_to(&self, v: usize) {
        *self.0.lock().unwrap() = (v, v);
    }

    pub fn read(&self) -> (usize, usize) {
        *self.0.lock().unwrap()
    }
}

// Message passing. The sender writes the data, then raises a flag. With Relaxed the flag
// store does not order the earlier data store for other threads, so a receiver can see the
// flag and still read the old data. Release on the flag store and Acquire on the flag load
// make everything before the store visible after the load. Under sequential consistency,
// which the Python checker assumes, the Relaxed version would look correct.

pub struct Mailbox {
    data: AtomicUsize,
    ready: AtomicBool,
    publish: Ordering,
    consume: Ordering,
}

impl Mailbox {
    pub fn relaxed() -> Self {
        Self::with(Ordering::Relaxed, Ordering::Relaxed)
    }

    pub fn release_acquire() -> Self {
        Self::with(Ordering::Release, Ordering::Acquire)
    }

    fn with(publish: Ordering, consume: Ordering) -> Self {
        let (data, ready) = (AtomicUsize::new(0), AtomicBool::new(false));
        Mailbox {
            data,
            ready,
            publish,
            consume,
        }
    }

    pub fn send(&self, v: usize) {
        self.data.store(v, Ordering::Relaxed);
        self.ready.store(true, self.publish);
    }

    pub fn try_recv(&self) -> Option<usize> {
        if self.ready.load(self.consume) {
            Some(self.data.load(Ordering::Relaxed))
        } else {
            None
        }
    }
}

// Deadlock from lock-order inversion: transfer(0, 1) holds account 0 and waits for 1 while
// transfer(1, 0) holds 1 and waits for 0. Locking in a global order (lower index first)
// makes such a cycle of waiting threads impossible, as with the ordered philosophers.

pub struct Bank {
    accounts: [Mutex<i64>; 2],
}

impl Bank {
    pub fn new(balance: i64) -> Self {
        Bank {
            accounts: [Mutex::new(balance), Mutex::new(balance)],
        }
    }

    pub fn transfer(&self, from: usize, to: usize, amount: i64) {
        let mut a = self.accounts[from].lock().unwrap();
        let mut b = self.accounts[to].lock().unwrap();
        *a -= amount;
        *b += amount;
    }

    pub fn transfer_ordered(&self, from: usize, to: usize, amount: i64) {
        let (first, second) = (from.min(to), from.max(to));
        let mut lo = self.accounts[first].lock().unwrap();
        let mut hi = self.accounts[second].lock().unwrap();
        let (a, b) = if from == first {
            (&mut *lo, &mut *hi)
        } else {
            (&mut *hi, &mut *lo)
        };
        *a -= amount;
        *b += amount;
    }

    pub fn total(&self) -> i64 {
        self.accounts.iter().map(|m| *m.lock().unwrap()).sum()
    }
}

/// Plain `cargo test`: the fixed versions with real threads. These runs cannot show that the
/// broken versions are broken; a run that happens to pass proves nothing, which is the point.
#[cfg(all(test, not(loom)))]
mod tests {
    use super::*;
    use std::thread;

    #[test]
    fn fixed_versions_with_real_threads() {
        let counter = AtomicUsize::new(0);
        let point = Point::default();
        let bank = Bank::new(100);
        thread::scope(|s| {
            for i in 0..4 {
                let (counter, point, bank) = (&counter, &point, &bank);
                s.spawn(move || {
                    for _ in 0..1000 {
                        increment(counter);
                        point.move_to(i);
                        let (x, y) = point.read();
                        assert_eq!(x, y);
                        bank.transfer_ordered(i % 2, 1 - i % 2, 1);
                    }
                });
            }
        });
        assert_eq!(counter.load(Ordering::SeqCst), 4000);
        assert_eq!(bank.total(), 200);
    }

    #[test]
    fn message_arrives_with_release_acquire() {
        let mailbox = Mailbox::release_acquire();
        thread::scope(|s| {
            s.spawn(|| mailbox.send(42));
            let v = loop {
                if let Some(v) = mailbox.try_recv() {
                    break v;
                }
                std::hint::spin_loop();
            };
            assert_eq!(v, 42);
        });
    }
}
