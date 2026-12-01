CC ?= gcc
CFLAGS ?= -O2 -std=c11 -Wall -Wextra

all: foam

foam: src/foam.c
	$(CC) $(CFLAGS) $< -o $@ -lm

test: foam
	./foam

clean:
	rm -f foam
