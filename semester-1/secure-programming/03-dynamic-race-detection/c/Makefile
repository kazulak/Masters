CC ?= cc
CFLAGS = -std=c11 -D_POSIX_C_SOURCE=200809L -Wall -Wextra -O2 -g -fsanitize=thread
LDFLAGS = -fsanitize=thread -pthread
PROGRAMS = forgotten_lock disciplined two_locks rwlock queue_handoff hidden_race

all: $(PROGRAMS)

%: %.c
	$(CC) $(CFLAGS) $< -o $@ $(LDFLAGS)

# race: TSan must print a data-race warning and exit 66; clean: exit 0, no warning.
test: all
	./expect.sh race  ./forgotten_lock
	./expect.sh clean ./disciplined
	./expect.sh race  ./two_locks
	./expect.sh clean ./rwlock write
	./expect.sh race  ./rwlock read
	./expect.sh clean ./queue_handoff
	./expect.sh clean ./hidden_race t1-first
	./expect.sh race  ./hidden_race t2-first

clean:
	rm -f $(PROGRAMS)

.PHONY: all test clean
