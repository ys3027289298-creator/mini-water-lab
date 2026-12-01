CC ?= gcc
CFLAGS ?= -O2 -std=c11 -Wall -Wextra

all: refract

refract: src/refract.c
	$(CC) $(CFLAGS) $< -o $@ -lm

test: refract
	./refract

clean:
	rm -f refract
