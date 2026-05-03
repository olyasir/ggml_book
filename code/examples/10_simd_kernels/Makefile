CC      ?= cc
CFLAGS  ?= -O3 -march=native -Wall -Wextra -std=c99
LDFLAGS ?= -lm

q4_0_dot: q4_0_dot.c
	$(CC) $(CFLAGS) -o $@ $< $(LDFLAGS)

test: q4_0_dot
	./q4_0_dot

clean:
	rm -f q4_0_dot

.PHONY: test clean
