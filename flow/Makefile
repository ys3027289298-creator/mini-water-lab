CC ?= gcc
CFLAGS ?= -O2 -std=c11 -Wall -Wextra

all: flow

flow: src/flow.c
	$(CC) $(CFLAGS) $< -o $@ -lm

test: flow
	./flow

clean:
	rm -f flow
