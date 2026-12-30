CC      ?= gcc
CFLAGS  ?= -O2 -std=gnu11 -Wall -Wextra -Werror -D_FORTIFY_SOURCE=2 -fstack-protector-strong
LDFLAGS ?= -Wl,-z,relro,-z,now

NSCAGE_BIN ?= $(if $(wildcard /usr/local/bin/nscage),/usr/local/bin/nscage,./nscage)

.PHONY: all clean test bench

all: nscage nstrace test_escape

nscage: nscage.c
	$(CC) $(CFLAGS) $(LDFLAGS) -o $@ $<

nstrace: nstrace.c
	$(CC) $(CFLAGS) $(LDFLAGS) -o $@ $<

test_escape: test_escape.c
	$(CC) $(CFLAGS) $(LDFLAGS) -o $@ $<

test: all
	systemd-run --quiet --user --scope -p Delegate=yes \
	  $(NSCAGE_BIN) --ro $(CURDIR)/test_escape:/opt/test_escape \
	                --tmpfs /tmp:8m \
	                --mem 64M --pids 32 \
	                -- /opt/test_escape
	systemd-run --quiet --user --scope -p Delegate=yes \
	  $(NSCAGE_BIN) --ro $(CURDIR)/test_escape:/opt/test_escape \
	                --tmpfs /tmp:8m \
	                --net host --connect-tcp 443 \
	                --mem 64M --pids 32 \
	                -- /opt/test_escape --host-net

bench: all
	./bench.sh

clean:
	rm -f nscage nstrace test_escape
