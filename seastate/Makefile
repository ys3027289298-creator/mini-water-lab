CC ?= gcc
CFLAGS ?= -O2 -std=c11 -Wall -Wextra
INC = -I../wave/src -I../foam/src

all: measure

measure: src/measure.c ../wave/src/wave.c ../foam/src/foam.c
	$(CC) $(CFLAGS) $(INC) src/measure.c -o $@ -lm

test: measure
	./measure

clean:
	rm -f measure
