CC ?= gcc
CFLAGS ?= -O2 -std=c11 -Wall -Wextra

all: foam_order

foam_order: src/foam_order.c
	$(CC) $(CFLAGS) $< -o $@ -lm

test: foam_order
	./foam_order

clean:
	rm -f foam_order
