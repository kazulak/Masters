#!/bin/sh
# Usage: expect.sh race|clean PROGRAM [ARGS]
# Runs a TSan-instrumented program and checks ThreadSanitizer's verdict:
# race = a data-race warning and exit code 66, clean = no warning and exit 0.
expected=$1
shift
name="$*"
# TSan's shadow memory needs fixed address ranges. With full ASLR
# (vm.mmap_rnd_bits=32 on recent kernels) gcc 14's runtime can die with
# "FATAL: ThreadSanitizer: unexpected memory mapping"; clang 18+ re-executes
# itself without ASLR. setarch -R does the same for both, where it is allowed.
if setarch "$(uname -m)" -R true 2>/dev/null; then
    set -- setarch "$(uname -m)" -R "$@"
fi
out=$(TSAN_OPTIONS=exitcode=66 "$@" 2>&1)
status=$?
if printf '%s\n' "$out" | grep -q 'WARNING: ThreadSanitizer: data race'; then
    verdict=race
else
    verdict=clean
fi
case "$verdict $status" in
    "race 66" | "clean 0") ;;
    *) verdict="$verdict, exit $status" ;;
esac
if [ "$verdict" = "$expected" ]; then
    echo "ok    $name: $verdict"
else
    printf '%s\n' "$out"
    echo "FAIL  $name: expected $expected, got $verdict"
    exit 1
fi
