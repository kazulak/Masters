"""Dijkstra's K-state token ring (1974), under a central daemon.

Machines 0..N-1 sit on a ring; machine i reads only its own state and its left neighbour's.
  machine 0    privileged iff S[0] == S[N-1];  move: S[0] := (S[0] + 1) mod K
  machine i>0  privileged iff S[i] != S[i-1];  move: S[i] := S[i-1]
A privilege is the token. Legitimate states have exactly one. From any state, whatever order the
daemon picks privileged machines in, the ring reaches a legitimate state (convergence) and stays
in legitimate states (closure), provided K >= N - 1. With fewer states it can cycle forever.
"""
import itertools
import random
import statistics


def privileged(s, k):
    n = len(s)
    return [i for i in range(n) if (s[0] == s[-1] if i == 0 else s[i] != s[i - 1])]


def move(s, i, k):
    s = list(s)
    s[i] = (s[0] + 1) % k if i == 0 else s[i - 1]
    return tuple(s)


def legitimate(s, k):
    return len(privileged(s, k)) == 1


def run(n, k, seed, max_steps=100_000):
    """Random initial state, random central daemon. Return (steps to stabilise, final state)."""
    rng = random.Random(seed)
    s = tuple(rng.randrange(k) for _ in range(n))
    for step in range(max_steps):
        if legitimate(s, k):
            return step, s
        s = move(s, rng.choice(privileged(s, k)), k)
    return None, s


def find_cycle(n, k):
    """Search all K^N states for a cycle of illegitimate states (more than one privilege).

    The daemon may pick any privileged machine, so this is a depth-first search over every
    possible schedule. Returns [(state, machine that moves), ...] whose last move leads back to
    the first state, or None. None is a proof, for this N and K, that every schedule from every
    state reaches a legitimate state: every state has at least one privilege (if no machine
    i > 0 is privileged, all states are equal and machine 0 is), so the ring never deadlocks,
    and with no cycle among the finitely many illegitimate states it cannot stay there forever.
    """
    illegal = {s for s in itertools.product(range(k), repeat=n) if not legitimate(s, k)}
    done, on_path = set(), {}
    for root in sorted(illegal):
        if root in done:
            continue
        # Explicit stack of (state, remaining moves, move taken); on_path maps state -> depth.
        stack = [[root, iter(privileged(root, k)), None]]
        on_path[root] = 0
        while stack:
            frame = stack[-1]
            for i in frame[1]:
                t = move(frame[0], i, k)
                if t not in illegal or t in done:
                    continue
                frame[2] = i
                if t in on_path:  # back edge: a cycle the daemon can repeat forever
                    return [(f[0], f[2]) for f in stack[on_path[t]:]]
                on_path[t] = len(stack)
                stack.append([t, iter(privileged(t, k)), None])
                break
            else:
                done.add(frame[0])
                del on_path[frame[0]]
                stack.pop()
    return None


def closed(n, k):
    """Closure, checked exhaustively: every move from a legitimate state is legitimate."""
    return all(legitimate(move(s, i, k), k)
               for s in itertools.product(range(k), repeat=n) if legitimate(s, k)
               for i in privileged(s, k))


def main():
    print("Steps to stabilise from a random state, K = N, random central daemon, 200 seeds:")
    print(f"{'N':>4} {'mean':>8} {'max':>6}")
    for n in (3, 5, 10, 20, 40):
        steps = [run(n, n, seed)[0] for seed in range(200)]
        print(f"{n:>4} {statistics.mean(steps):>8.1f} {max(steps):>6}")

    print("\nExhaustive search for a cycle of illegitimate states:")
    for n in range(3, 7):
        row = ", ".join(f"K={k}: {'cycle' if find_cycle(n, k) else 'none'}" for k in range(2, n + 1))
        print(f"  N={n}: {row}")

    n, k = 4, 2
    print(f"\nA cycle for N={n}, K={k} (state, privileged machines, machine that moves):")
    for s, i in find_cycle(n, k):
        print(f"  {s}  privileged {privileged(s, k)}  -> machine {i} moves")


if __name__ == "__main__":
    main()
