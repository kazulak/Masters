//! Treiber stack whose popped nodes are freed, made safe by epoch-based reclamation.
//!
//! The C stack next door never frees a node; this one does, through `crossbeam-epoch`. Every
//! operation runs inside a `Guard` (the thread is "pinned"). A popped node is not freed at once:
//! `defer_destroy` queues it, and the library frees it only after every thread that was pinned
//! at the time of the pop has unpinned. So:
//!
//! - **No use-after-free.** A thread that loaded `head` while pinned may still read `head.next`
//!   after another thread popped that node: the node cannot have been freed yet.
//! - **No ABA.** The allocator cannot hand the node's memory to a new push while any guard
//!   that might hold the old pointer is alive, so a `head` equal to the one we read really is
//!   the same node, with the same `next` (which is never changed after publication).

use crossbeam_epoch::{self as epoch, Atomic, Owned};
use std::mem::ManuallyDrop;
use std::ptr;
use std::sync::atomic::Ordering::{Acquire, Relaxed, Release};

struct Node<T> {
    // ManuallyDrop: the value is moved out by the pop that unlinks the node, so the deferred
    // destruction of the node must not drop it again.
    value: ManuallyDrop<T>,
    next: Atomic<Node<T>>,
}

pub struct TreiberStack<T> {
    head: Atomic<Node<T>>,
}

impl<T> TreiberStack<T> {
    pub fn new() -> Self {
        TreiberStack {
            head: Atomic::null(),
        }
    }

    pub fn push(&self, value: T) {
        let mut node = Owned::new(Node {
            value: ManuallyDrop::new(value),
            next: Atomic::null(),
        });
        let guard = epoch::pin();
        loop {
            let head = self.head.load(Relaxed, &guard);
            node.next.store(head, Relaxed);
            // Linearization point: the successful CAS. Release publishes `value` and `next`.
            match self
                .head
                .compare_exchange(head, node, Release, Relaxed, &guard)
            {
                Ok(_) => return,
                Err(e) => node = e.new, // the CAS hands ownership of the node back
            }
        }
    }

    pub fn pop(&self) -> Option<T> {
        let guard = epoch::pin();
        loop {
            // Linearization point of an empty pop: this load returning null.
            let head = self.head.load(Acquire, &guard);
            // SAFETY: `head` was loaded while pinned, so even if another thread pops and
            // retires the node right now, it is not freed before `guard` is dropped.
            let node = unsafe { head.as_ref() }?;
            let next = node.next.load(Relaxed, &guard);
            // Linearization point of a successful pop: the successful CAS.
            if self
                .head
                .compare_exchange(head, next, Relaxed, Relaxed, &guard)
                .is_ok()
            {
                // SAFETY: only the thread whose CAS unlinked the node gets here, so the value
                // is moved out once and the node is retired once. Other pinned threads may
                // still read `node.next`, never `node.value`; the memory stays valid for them
                // until they unpin.
                unsafe {
                    guard.defer_destroy(head);
                    return Some(ManuallyDrop::into_inner(ptr::read(&node.value)));
                }
            }
        }
    }
}

impl<T> Default for TreiberStack<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> Drop for TreiberStack<T> {
    fn drop(&mut self) {
        while self.pop().is_some() {}
    }
}

#[cfg(test)]
mod tests {
    use super::TreiberStack;
    use std::sync::Arc;
    use std::thread;

    #[test]
    fn behaves_like_a_vec_when_sequential() {
        let stack = TreiberStack::new();
        let mut model = Vec::new();
        let mut x: u32 = 12345; // xorshift: a fixed pseudo-random mix of pushes and pops
        for i in 0..10_000 {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            if x.is_multiple_of(3) {
                assert_eq!(stack.pop(), model.pop());
            } else {
                stack.push(i);
                model.push(i);
            }
        }
        while let Some(v) = model.pop() {
            assert_eq!(stack.pop(), Some(v));
        }
        assert_eq!(stack.pop(), None);
    }

    #[test]
    fn every_value_comes_out_exactly_once() {
        const THREADS: u64 = 4;
        const PER_THREAD: u64 = 100_000;
        let stack = Arc::new(TreiberStack::new());
        let handles: Vec<_> = (0..THREADS)
            .map(|t| {
                let stack = Arc::clone(&stack);
                thread::spawn(move || {
                    let mut popped = Vec::new();
                    for i in 0..PER_THREAD {
                        stack.push(t * PER_THREAD + i);
                        if i % 2 == 1 {
                            popped.extend(stack.pop());
                            popped.extend(stack.pop());
                        }
                    }
                    popped
                })
            })
            .collect();
        let mut all: Vec<u64> = handles
            .into_iter()
            .flat_map(|h| h.join().unwrap())
            .collect();
        while let Some(v) = stack.pop() {
            all.push(v);
        }
        all.sort_unstable();
        let expected: Vec<u64> = (0..THREADS * PER_THREAD).collect();
        assert_eq!(all, expected);
    }

    #[test]
    fn values_are_dropped_exactly_once() {
        let token = Arc::new(());
        {
            let stack = TreiberStack::new();
            for _ in 0..100 {
                stack.push(Arc::clone(&token));
            }
            for _ in 0..40 {
                drop(stack.pop());
            }
            // 60 values are still inside; dropping the stack must drop each of them once.
        }
        assert_eq!(Arc::strong_count(&token), 1);
    }
}
