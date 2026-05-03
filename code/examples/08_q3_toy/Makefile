CC      ?= cc
CFLAGS  ?= -O2 -Wall -Wextra -Wpedantic -std=c99
LDFLAGS ?= -lm

q3_toy: q3_toy.c
	$(CC) $(CFLAGS) -o $@ $< $(LDFLAGS)

test: q3_toy
	./q3_toy

clean:
	rm -f q3_toy

.PHONY: test clean
