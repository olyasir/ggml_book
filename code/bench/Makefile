CC      ?= cc
CFLAGS  ?= -O3 -march=native -Wall -Wextra -std=c99
LDFLAGS ?= -lm

bench_kernel: bench_kernel.c
	$(CC) $(CFLAGS) -o $@ $< $(LDFLAGS)

run: bench_kernel
	./bench_kernel

clean:
	rm -f bench_kernel

.PHONY: run clean
