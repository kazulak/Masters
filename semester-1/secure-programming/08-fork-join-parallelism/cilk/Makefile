# Needs OpenCilk's clang first on PATH (or CC=/path/to/opencilk/bin/clang).
CC = clang
CFLAGS = -fopencilk -std=c11 -Wall -Wextra -Werror
B = build

.PHONY: all test scale clean
all: $(B)/fib $(B)/sum

$(B):
	mkdir -p $(B)

# Plain optimised build: the Cilk runtime with one worker per core.
$(B)/%: %.c | $(B)
	$(CC) $(CFLAGS) -O2 $< -o $@

# Cilksan: instruments every memory access and runs the program serially,
# reporting any two logically parallel accesses to one location (at least one
# a write). It checks all schedules of this input, not only the one that ran.
$(B)/%-san: %.c | $(B)
	$(CC) $(CFLAGS) -Og -g -fsanitize=cilk $< -o $@

# Cilkscale: measures work and span of the computation DAG in time units.
$(B)/%-scale: %.c | $(B)
	$(CC) $(CFLAGS) -O2 -fcilktool=cilkscale $< -o $@

test: all $(B)/fib-san $(B)/sum-san
	$(B)/fib 25 0 10 15 20 > $(B)/fib.out
	test "$$(grep -c '^fib(25) = 75025 ' $(B)/fib.out)" = 4
	$(B)/fib 32 15 | grep '^fib(32) = 2178309 '
	$(B)/sum reducer
	$(B)/sum spawn
	@echo '--- Cilksan on the racy sum: races expected'
	$(B)/sum-san racy 10000 > $(B)/racy.log 2>&1
	grep 'Race detected' $(B)/racy.log | head -1
	grep 'Cilksan detected [1-9]' $(B)/racy.log
	@echo '--- Cilksan on fib and the correct sums: no races expected'
	$(B)/fib-san 20 0 10 > $(B)/clean.log 2>&1
	$(B)/sum-san reducer 10000 >> $(B)/clean.log 2>&1
	$(B)/sum-san spawn 10000 >> $(B)/clean.log 2>&1
	test "$$(grep -c 'Cilksan detected 0 distinct races' $(B)/clean.log)" = 3
	! grep 'Race detected' $(B)/clean.log
	@echo 'all checks passed'

# One worker: the DAG's work and span do not depend on P, and a serial run
# keeps steals and contention out of the measured strand times.
scale: $(B)/fib-scale $(B)/sum-scale
	CILK_NWORKERS=1 $(B)/fib-scale 25 0 10 15 20
	CILK_NWORKERS=1 $(B)/fib-scale 32 0 15
	CILK_NWORKERS=1 $(B)/sum-scale reducer
	CILK_NWORKERS=1 $(B)/sum-scale spawn

clean:
	rm -rf $(B)
