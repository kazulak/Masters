CFLAGS ?= -std=c11 -O2 -Wall -Wextra -Werror
CFLAGS += -pthread
PROGRAMS = single_slot ring_buffer two_by_two sequences

all: $(PROGRAMS)

%: %.c
	$(CC) $(CFLAGS) -o $@ $<

# Thread-sanitizer builds of the same programs, used by the tests.
tsan/%: %.c
	@mkdir -p tsan
	$(CC) -std=c11 -O1 -g -fsanitize=thread -pthread -o $@ $<

test: all $(addprefix tsan/,$(PROGRAMS))
	./test.sh

clean:
	rm -rf $(PROGRAMS) tsan

.PHONY: all test clean
