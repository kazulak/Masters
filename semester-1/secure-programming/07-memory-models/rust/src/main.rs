use memory_models::{run, MessagePassing, StoreBuffering, Test};
use std::sync::atomic::Ordering::*;

const BATCHES: usize = 2000; // x 1024 samples per test

fn show(title: &str, test: &impl Test) {
    let counts = run(test, BATCHES);
    println!("{title}:");
    for (name, n) in test.outcomes().iter().zip(counts) {
        println!("    {name:<24} {n:>10}");
    }
}

fn main() {
    show("SB, Relaxed", &StoreBuffering::new(Relaxed, Relaxed, false));
    show(
        "SB, Release store / Acquire load",
        &StoreBuffering::new(Release, Acquire, false),
    );
    show("SB, SeqCst", &StoreBuffering::new(SeqCst, SeqCst, false));
    show(
        "SB, Relaxed + SeqCst fence",
        &StoreBuffering::new(Relaxed, Relaxed, true),
    );
    show("MP, Relaxed flag", &MessagePassing::new(Relaxed, Relaxed));
    show(
        "MP, Release / Acquire flag",
        &MessagePassing::new(Release, Acquire),
    );
}
