CC ?= gcc
CFLAGS ?= -O2 -std=c11 -Wall -Wextra

all: bench

bench: src/bench.c
	$(CC) $(CFLAGS) $< -o $@ -lm

run: bench
	./bench

clean:
	rm -f bench
