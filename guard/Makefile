CC ?= gcc
CFLAGS ?= -O2 -std=c11 -Wall -Wextra

all: guard

guard: src/guard.c
	$(CC) $(CFLAGS) $< -o $@ -lm

test: guard
	./guard

bench: guard
	./guard bench

clean:
	rm -f guard
