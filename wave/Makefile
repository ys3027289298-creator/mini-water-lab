CC ?= gcc
CFLAGS ?= -O2 -std=c11 -Wall -Wextra

all: wave surface precision_exp

wave: src/wave.c
	$(CC) $(CFLAGS) $< -o $@ -lm

surface: src/surface.c
	$(CC) $(CFLAGS) $< -o $@ -lm
	$(CC) $(CFLAGS) -DWATER_DOUBLE $< -o surface_dbl -lm

precision_exp: precision_exp.c
	$(CC) $(CFLAGS) $< -o $@ -lm

test: wave surface precision_exp
	./wave
	./surface
	./surface_dbl
	./precision_exp

clean:
	rm -f wave surface surface_dbl precision_exp
