CC      ?= gcc
CFLAGS  ?= -O2 -std=gnu11 -Wall -Wextra -Werror -D_FORTIFY_SOURCE=2 -fstack-protector-strong
LDFLAGS ?= -Wl,-z,relro,-z,now

.PHONY: all clean bench

all: epoll_srv uring_srv tcp_bench disk_bench

epoll_srv: epoll_srv.c
	$(CC) $(CFLAGS) $(LDFLAGS) -o $@ $<

uring_srv: uring_srv.c uring_min.h
	$(CC) $(CFLAGS) $(LDFLAGS) -o $@ $<

tcp_bench: tcp_bench.c
	$(CC) $(CFLAGS) $(LDFLAGS) -o $@ $<

disk_bench: disk_bench.c uring_min.h
	$(CC) $(CFLAGS) $(LDFLAGS) -pthread -o $@ $<

bench: all
	./bench.sh

clean:
	rm -f epoll_srv uring_srv tcp_bench disk_bench
