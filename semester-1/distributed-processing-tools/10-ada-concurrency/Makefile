all:
	gprbuild -q -P concurrency.gpr

test: all
	timeout 60 ./demo

clean:
	gprclean -q -P concurrency.gpr
	rm -rf build

.PHONY: all test clean
