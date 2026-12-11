JAVAC ?= javac
JAVA ?= java

all: build/classic/Main.class build/util-concurrent/Main.class

build/classic/Main.class: classic/*.java
	$(JAVAC) -d build/classic $^

build/util-concurrent/Main.class: util-concurrent/*.java
	$(JAVAC) -d build/util-concurrent $^

test: all
	$(JAVA) -cp build/classic Main 3 3 2000 10
	$(JAVA) -cp build/classic Main 1 5 2000 1
	for kind in fixed cached virtual; do \
	    $(JAVA) -cp build/util-concurrent Main $$kind 3 3 2000 10 || exit 1; done
	timeout 30 $(JAVA) -cp build/util-concurrent ExecutorTour

clean:
	rm -rf build

.PHONY: all test clean
