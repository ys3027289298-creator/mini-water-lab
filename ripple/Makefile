CC ?= gcc
CFLAGS ?= -O2 -std=c11 -Wall -Wextra

all: ripple

ripple: src/ripple.c
	$(CC) $(CFLAGS) $< -o $@ -lm

test: ripple
	./ripple

clean:
	rm -f ripple
