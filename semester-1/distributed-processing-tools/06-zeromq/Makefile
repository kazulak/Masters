CC = gcc
CFLAGS = -Wall -Wextra -std=c99
LIBS = -lzmq
PROGS = req-all req-all-client req-rep req-pull req-sub

all: $(PROGS)

%: %.c
	$(CC) $(CFLAGS) -o $@ $< $(LIBS)

clean:
	rm -f $(PROGS)

.PHONY: all clean
