CC      ?= cc
CFLAGS  ?= -O2 -Wall -Wextra -Wpedantic -std=c99

mini_gguf: mini_gguf.c
	$(CC) $(CFLAGS) -o $@ $<

clean:
	rm -f mini_gguf

.PHONY: clean
