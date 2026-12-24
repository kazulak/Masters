# Safety through types: OCaml

> Part of [Safety-Oriented Programming](../) · algebraic types, exhaustive matching, abstract types and immutability, each ruling out a class of bugs at compile time

## Why it matters

Tests show that a program works on the inputs you tried; a type checker shows that whole classes of
mistakes cannot happen on any input. OCaml (ML family, 1970s onward) puts the useful guarantees in the
everyday language: no null, no unhandled variant, no forged value of an abstract type, and immutable
data by default. Rust took its enums, `match`, `Option`/`Result` and traits-as-modules from this
lineage and added ownership on top. The same ideas appear in F#, Haskell, Scala, Swift and Kotlin.

## Core ideas

| Feature | What it rules out | Where in the code |
|---|---|---|
| `option` instead of null | null dereference: absence is a separate type you must match on | `Env.find_opt`, `Pqueue.pop` |
| Variants + exhaustive `match` | unhandled cases: a missing constructor is a compile-time warning (an error in dune's default profile) | `src/expr.ml` |
| `result` for expected errors | ignored errors: the success value is unreachable without handling `Error` | `Expr.check`, `Expr.eval` |
| Abstract types behind a signature | broken invariants: only the module can build a `t`, so validate once and trust it everywhere | `src/money.mli` |
| Immutability and persistence | aliasing bugs and data races: nobody writes, so sharing is safe, also across domains | `src/pqueue.ml`, last test |
| Functors | duplicated, untyped containers: `Map.Make (String)` builds a map typed to its keys | `Expr.Env` |

**Exhaustiveness.** Delete the `| Less (a, b) -> ...` arm in `Expr.check` and `dune build` stops with:

```
File "src/expr.ml", lines 35-54, characters 2-35:
...
Error (warning 8 [partial-match]): this pattern-matching is not exhaustive.
Here is an example of a case that is not matched:
Less (_, _)
```

The same happens in every function when you add a constructor to `expr`: the compiler gives you the
to-do list. A wildcard `| _ -> ...` silences this, which is why the code here never uses one on `expr`.

**Well-typed is not error-free.** `typecheck` rejects `1 + true` before anything runs, but
`10 / 0` is well-typed and fails at run time, so `eval` still returns `result`. `eval` also has arms
for "ill-typed" values that can never be reached after `typecheck`; the plain `expr` type cannot
express that. A GADT (`type _ expr = Int : int -> int expr | ...`) can, and those arms disappear.

**Abstract types.** Inside `money.ml`, `type t = int`. The signature says only `type t`, so outside
it is a distinct type. Client code cannot forge a value:

```ocaml
let rich : Money.t = -1_000_000
```

```
Error: The constant "-1_000_000" has type "int"
       but an expression was expected of type "Money.t"
```

Every `Money.t` therefore came from `of_cents`, `add` or `sub`, each of which keeps `cents >= 0`;
no function that receives one has to check again. `add` returns `option` because `max_int + 1` wraps
to a negative number, which would break the invariant silently.

**Persistence.** `Pqueue.push 4 q0` returns a new queue and `q0` still holds `[1; 2; 3]`. The two
versions share their list cells; nothing is copied and nothing can be overwritten. In OCaml 5,
`Domain.spawn` runs code in parallel, and four domains can drain the same queue value without a lock
(test `shared_across_domains`). Doing that with the mutable `Stdlib.Queue` would be a data race.
OCaml does not stop you from sharing mutable data between domains; it only makes immutable data the
default and cheap.

**Comparison with Rust.**

| OCaml | Rust | Note |
|---|---|---|
| `type expr = Int of int \| Add of expr * expr` | `enum Expr { Int(i64), Add(Box<Expr>, Box<Expr>) }` | Rust needs `Box` for recursion: it must know the size |
| `match`, warning 8 | `match`, error E0004 | Rust makes non-exhaustive matches a hard error |
| `'a option`, `('a, 'e) result` | `Option<T>`, `Result<T, E>`, `?` | `let*` plays the role of `?` |
| abstract `type t` in a `.mli` | private fields + `pub fn new` | same idea: construct only through the module |
| immutable by default, GC | immutable by default, ownership and borrowing | Rust rules out races on *mutable* data too (`Send`/`Sync`), without a GC |
| functors (`Map.Make`) | generics + traits (`BTreeMap<K: Ord, V>`) | |

## Hands-on

| Path | What it is |
|---|---|
| `src/expr.ml` | expression ADT, type checker returning `result`, evaluator |
| `src/money.mli`, `src/money.ml` | abstract non-negative money: valid by construction |
| `src/pqueue.mli`, `src/pqueue.ml` | persistent two-list FIFO queue |
| `test/test_safety.ml` | asserts for all three, plus parallel domains sharing one queue |
| `demo/main.ml` | prints each idea with a few inputs |

Needs OCaml 5 and dune, no other packages. From this folder:

```bash
dune test                  # runs test/test_safety.ml, prints "all tests passed"
dune exec demo/main.exe
```

Without a local OCaml, through Docker:

```bash
docker run --rm -v "$PWD:/w" -w /w ocaml/opam:debian-12-ocaml-5.3 \
  sh -c 'opam install -y dune && cp -r /w /tmp/p && cd /tmp/p &&
         opam exec -- dune test && opam exec -- dune exec demo/main.exe'
```

## Check yourself

1. Add a `Not of expr` constructor. Which functions does the compiler make you change, and why does
   none of them compile silently with the old behaviour?
2. Replace the `Less` arm in `check` by `| _ -> Ok TBool`. What bug can you now write that the
   compiler no longer reports?
3. Change `type t` in `money.mli` to `type t = int`. Everything still compiles. Write one line of
   client code that now breaks the invariant, and explain why `of_cents` no longer protects anything.
4. Why is the queue's amortised O(1) bound lost if a program keeps popping the same old version
   whose `front` has length 1 and whose `back` is long? (Okasaki fixes this with laziness.)
5. Rewrite `expr` as a GADT so that `eval : 'a expr -> 'a` needs no "ill-typed" arms.

<!-- connections:start -->
<!-- generated by tools/connections.py from tools/edges.tsv: edit there, then rerun -->

## Connections

- Feeds into [BSR 09 Vulnerability assessment](../../distributed-systems-security/): memory and type safety remove whole classes of vulnerabilities

<!-- connections:end -->

## Further reading

- R. Milner, *A Theory of Type Polymorphism in Programming*, JCSS, 1978
- X. Leroy et al., *The OCaml system: documentation and user's manual*, chapters on modules and the module system
- Y. Minsky, A. Madhavapeddy, *Real World OCaml*, 2nd ed., chapters "Variants", "Error Handling", "Files, Modules, and Programs", "Functors"
- C. Okasaki, *Purely Functional Data Structures*, Cambridge University Press, 1998, section 5.2 (batched queues)
- K. Sivaramakrishnan et al., *Retrofitting Parallelism onto OCaml*, ICFP 2020
- Y. Minsky, *Effective ML* talk, "make illegal states unrepresentable"
