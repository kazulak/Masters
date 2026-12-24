CFLAGS ?= -std=c11 -O2 -Wall -Wextra -Werror
CFLAGS += -pthread
PROGRAMS = test_aba stress

all: $(PROGRAMS)

%: %.c stack.h
	$(CC) $(CFLAGS) -o $@ $<

test: all
	./test_aba
	./stress

# ThreadSanitizer finds no data race in either variant: every shared access is atomic.
# ABA is a logic error, invisible to a race detector. Fewer iterations: TSan is slow.
tsan/%: %.c stack.h
	@mkdir -p tsan
	$(CC) -std=c11 -O1 -g -fsanitize=thread -pthread -o $@ $<

tsan: $(addprefix tsan/,$(PROGRAMS))
	./tsan/test_aba
	./tsan/stress 3 20000

clean:
	rm -rf $(PROGRAMS) tsan

.PHONY: all test tsan clean
