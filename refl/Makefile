CC ?= gcc
CFLAGS ?= -O2 -std=c11 -Wall -Wextra

all: refl

refl: src/refl.c
	$(CC) $(CFLAGS) $< -o $@ -lm

test: refl
	./refl

clean:
	rm -f refl
