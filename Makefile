CC ?= gcc
CFLAGS ?= -std=c11 -O2 -Wall -Wextra -Wpedantic -Werror -Iinclude

.PHONY: all test demo clean

all:
	python3 build.py

test:
	$(CC) $(CFLAGS) src/cknn.c tests/test_cknn.c -o /tmp/test_cknn -lm && /tmp/test_cknn
	python3 -m unittest discover -s tests

demo: all
	python3 examples/demo.py

clean:
	rm -rf build
