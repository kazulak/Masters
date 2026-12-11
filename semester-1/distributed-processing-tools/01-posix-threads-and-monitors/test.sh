#!/bin/sh
# Every item produced is consumed exactly once, and sequences stay unbroken.
# Each program also runs under ThreadSanitizer, which fails on a data race.
set -eu
cd "$(dirname "$0")"
fail=0

expect() {   # name, expected sorted values (one per line), actual values
    if [ "$2" = "$3" ]; then echo "ok   $1"; else echo "FAIL $1"; fail=1; fi
}

ones=$(seq 1 99)
pairs=$( (seq 1001 1099; seq 2001 2099) | sort -n)

for run in 1 2 3 4 5; do
    expect "single_slot run $run" "$ones" "$(./single_slot | sort -n)"
    expect "ring_buffer run $run" "$ones" "$(./ring_buffer | sort -n)"
    expect "two_by_two run $run" "$pairs" "$(./two_by_two | sort -n)"

    out=$(./sequences | sort -n)
    expect "sequences run $run: every item once" \
        "$( (seq 1000 1098; seq 2000 2098) | sort -n)" "$(echo "$out" | cut -d' ' -f2 | sort -n)"
    # In removal order, an item that starts a sequence (offset % 3 == 0) is
    # followed by the other two items of that sequence.
    broken=$(echo "$out" | cut -d' ' -f2 | awk '
        { v[NR] = $1 }
        END { for (i = 1; i <= NR; i++)
                  if (v[i] % 1000 % 3 == 0 && (v[i+1] != v[i] + 1 || v[i+2] != v[i] + 2)) n++
              print n + 0 }')
    expect "sequences run $run: sequences unbroken" 0 "$broken"
done

# ThreadSanitizer in GCC 14 cannot place its shadow memory when the kernel
# randomizes mmap addresses with more than 28 bits (vm.mmap_rnd_bits): runs
# then fail or crash at random. The check runs only where the setting allows
# it; CI lowers it with `sysctl vm.mmap_rnd_bits=28`.
bits=$(cat /proc/sys/vm/mmap_rnd_bits 2>/dev/null || echo 0)
for p in single_slot ring_buffer two_by_two sequences; do
    if [ "$bits" -gt 28 ]; then
        echo "skip $p under ThreadSanitizer (vm.mmap_rnd_bits is $bits, needs 28 or less)"
    elif ./tsan/$p >/dev/null 2>tsan/$p.log; then
        echo "ok   $p under ThreadSanitizer"
    else
        echo "FAIL $p under ThreadSanitizer"; sed -n 1,20p tsan/$p.log; fail=1
    fi
done

exit $fail
