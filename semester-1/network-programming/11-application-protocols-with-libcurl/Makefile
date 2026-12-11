CFLAGS ?= -std=gnu11 -O2 -Wall -Wextra -Werror
CURL_CFLAGS := $(shell pkg-config --cflags libcurl)
CURL_LIBS := $(shell pkg-config --libs libcurl)
PROGRAMS = http_cache_get

all: $(PROGRAMS)

http_cache_get: http_cache_get.c
	$(CC) $(CFLAGS) $(CURL_CFLAGS) -o $@ $< $(CURL_LIBS)

test: all
	./test.sh

clean:
	rm -f $(PROGRAMS)

.PHONY: all test clean
