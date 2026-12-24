CFLAGS = -std=c11 -Wall -Wextra -O2 -pthread
TSAN = -g -fsanitize=thread -DITERS=20000
SRC = counter.c locks.h barrier.h

counter: $(SRC)
	$(CC) $(CFLAGS) -o $@ counter.c

counter_tsan: $(SRC)
	$(CC) $(CFLAGS) $(TSAN) -o $@ counter.c

counter_broken: $(SRC)
	$(CC) $(CFLAGS) $(TSAN) -DBROKEN_ORDER -o $@ counter.c

test: counter
	./counter test

bench: counter
	./counter bench

# The racy counter is left out: it is a data race on purpose.
tsan: counter_tsan
	./counter_tsan test tas ttas ticket mcs barrier

# Passes only if ThreadSanitizer reports the data race that relaxed orders allow.
tsan-broken: counter_broken
	./counter_broken test tas 2>&1 | tee counter_broken.log; \
	grep -q "WARNING: ThreadSanitizer: data race" counter_broken.log

clean:
	rm -f counter counter_tsan counter_broken counter_broken.log

.PHONY: test bench tsan tsan-broken clean
