CC ?= gcc
CFLAGS ?= -O2 -std=c11 -Wall -Wextra

all: wave

HDRS := $(wildcard src/*.h)

wave: src/wave.c $(HDRS)
	$(CC) $(CFLAGS) $< -o $@ -lm

test: wave
	./wave

PY ?= ../.venv/bin/python

# re-render the reference frames, re-measure them, refresh src/crest_ref.h
crest:
	$(PY) -I analysis/crest_metric.py --all

clean:
	rm -f wave
