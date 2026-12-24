//! Every case under loom: RUSTFLAGS="--cfg loom" cargo test --release -- --nocapture
//!
//! A broken version must make loom fail, so its test is #[should_panic] with the message of
//! the assertion (or loom's own "deadlock" report). If loom ever stopped finding the bug, the
//! test would fail.
#![cfg(loom)]

use loom::thread;
use loom_cases::sync::{Arc, AtomicUsize, Ordering};
use loom_cases::{Bank, Mailbox, Point, SplitPoint};

/// Runs `f` under every execution loom considers and prints how many there were.
fn model<F: Fn() + Sync + Send + 'static>(name: &str, f: F) {
    let mut builder = loom::model::Builder::new();
    // At most this many preemptive thread switches per execution, unless LOOM_MAX_PREEMPTIONS
    // says otherwise. Without a bound the number of executions grows exponentially.
    if builder.preemption_bound.is_none() {
        builder.preemption_bound = Some(3);
    }
    // std, not loom: this counter lives outside the model and survives between executions.
    let runs = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let counted = runs.clone();
    builder.check(move || {
        counted.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        f();
    });
    println!(
        "{name}: no bug in {} executions",
        runs.load(std::sync::atomic::Ordering::Relaxed)
    );
}

fn two_increments(name: &str, increment: fn(&AtomicUsize)) {
    model(name, move || {
        let counter = Arc::new(AtomicUsize::new(0));
        let other = counter.clone();
        let t = thread::spawn(move || increment(&other));
        increment(&counter);
        t.join().unwrap();
        assert_eq!(counter.load(Ordering::SeqCst), 2, "lost update");
    });
}

#[test]
#[should_panic(expected = "lost update")]
fn load_then_store_loses_an_update() {
    two_increments("load then store", loom_cases::increment_racy);
}

#[test]
fn fetch_add_never_loses_an_update() {
    two_increments("fetch_add", loom_cases::increment);
}

#[test]
#[should_panic(expected = "half-moved point")]
fn atomic_fields_do_not_make_the_pair_atomic() {
    model("split point", || {
        let point = Arc::new(SplitPoint::default());
        let mover = point.clone();
        let t = thread::spawn(move || mover.move_to(1));
        let (x, y) = point.read();
        t.join().unwrap();
        assert_eq!(x, y, "reader saw the half-moved point");
    });
}

#[test]
fn one_lock_for_the_pair() {
    model("locked point", || {
        let point = Arc::new(Point::default());
        let mover = point.clone();
        let t = thread::spawn(move || mover.move_to(1));
        let (x, y) = point.read();
        t.join().unwrap();
        assert_eq!(x, y, "reader saw the half-moved point");
    });
}

fn message_passing(name: &str, mailbox: fn() -> Mailbox) {
    model(name, move || {
        let mailbox = Arc::new(mailbox());
        let sender = mailbox.clone();
        let t = thread::spawn(move || sender.send(42));
        let received = mailbox.try_recv();
        t.join().unwrap();
        // None is fine (the flag was not up yet); Some(0) means the flag arrived before the data.
        assert!(
            matches!(received, None | Some(42)),
            "stale data: {received:?}"
        );
    });
}

#[test]
#[should_panic(expected = "stale data: Some(0)")]
fn relaxed_flag_can_arrive_before_the_data() {
    message_passing("relaxed", Mailbox::relaxed);
}

#[test]
fn release_acquire_publishes_the_data() {
    message_passing("release/acquire", Mailbox::release_acquire);
}

fn opposite_transfers(name: &str, transfer: fn(&Bank, usize, usize, i64)) {
    model(name, move || {
        // Leaked rather than shared through an Arc: when loom reports the deadlock it unwinds
        // the blocked threads, and dropping a loom Arc during that unwind aborts the process.
        let bank: &'static Bank = Box::leak(Box::new(Bank::new(100)));
        let t = thread::spawn(move || transfer(bank, 0, 1, 10));
        transfer(bank, 1, 0, 20);
        t.join().unwrap();
        assert_eq!(bank.total(), 200);
    });
}

#[test]
#[should_panic(expected = "deadlock")]
fn opposite_lock_orders_deadlock() {
    opposite_transfers("transfer", Bank::transfer);
}

#[test]
fn global_lock_order_does_not_deadlock() {
    opposite_transfers("transfer_ordered", Bank::transfer_ordered);
}
