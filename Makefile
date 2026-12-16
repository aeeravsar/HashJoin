CC ?= cc
CFLAGS ?= -O3
WARN = -std=c99 -Wall -Wextra -Werror -pedantic -fno-short-enums
COMPILE = $(CC) $(CPPFLAGS) $(CFLAGS) $(WARN) -Isrc

SOURCES = src/blake3_ref.c src/hashjoin.c
HEADERS = src/hashjoin.h src/hashjoin_internal.h src/blake3_ref.h src/bytes.h
OBJECTS = build/blake3_ref.o build/hashjoin.o
FLAG_NAMES = CC CPPFLAGS CFLAGS LDFLAGS LDLIBS
FLAG_VALUES = $(foreach flag,$(FLAG_NAMES),'$(flag)=$(subst ','"'"',$($(flag)))')

.PHONY: all shared test clean FORCE
.DELETE_ON_ERROR:

all: libhashjoin.a hashjoin-verify hashjoin-simple

shared: libhashjoin.so

build/%.o: src/%.c $(HEADERS) build/flags Makefile
	$(COMPILE) -c $< -o $@

libhashjoin.a: $(OBJECTS)
	$(RM) $@
	$(AR) rcs $@ $(OBJECTS)

libhashjoin.so: $(SOURCES) $(HEADERS) build/flags Makefile
	$(COMPILE) -fPIC -fvisibility=hidden -shared $(LDFLAGS) $(SOURCES) $(LDLIBS) -o $@

hashjoin-verify: tools/hashjoin_verify.c tools/cli.h libhashjoin.a build/flags Makefile
	$(COMPILE) $(LDFLAGS) tools/hashjoin_verify.c libhashjoin.a $(LDLIBS) -o $@

hashjoin-simple: tools/hashjoin_simple.c tools/cli.h $(HEADERS) libhashjoin.a build/flags Makefile
	$(COMPILE) $(LDFLAGS) tools/hashjoin_simple.c libhashjoin.a $(LDLIBS) -o $@

test-hashjoin: tests/test_hashjoin.c tests/solver_cpu.c tests/solver_cpu.h libhashjoin.a build/flags Makefile
	$(COMPILE) $(LDFLAGS) tests/test_hashjoin.c tests/solver_cpu.c libhashjoin.a $(LDLIBS) -o $@

test: test-hashjoin hashjoin-verify hashjoin-simple
	./test-hashjoin
	./hashjoin-verify -q < tests/golden_b28.txt
	./hashjoin-simple -b 12 -n 1 > build/simple.txt
	./hashjoin-verify -q < build/simple.txt
	./hashjoin-verify -q -b 12 -H "$$(sed -n '2s/^header=//p' build/simple.txt)" -n 1 -s 0 \
		--proof "$$(sed -n '5s/^proof=//p' build/simple.txt)"
	./hashjoin-simple -b 12 -n 0 -H "$$(printf '%04088d' 0)" > build/long.txt
	./hashjoin-verify -q < build/long.txt
	awk '{printf "%s%s", $$0, NR < 5 ? "\r\n" : ""}' tests/golden_b28.txt | ./hashjoin-verify -q
	! printf '%s\0junk\n' "$$(cat build/long.txt)" | ./hashjoin-verify -q
	{ sed '1a w=128' tests/golden_b28.txt; cat tests/golden_b28.txt; } | ./hashjoin-verify > build/verdicts; \
		test $$? -eq 1 && test "$$(sed 's/ .*//' build/verdicts)" = "$$(printf 'FAIL\nOK')"
	{ printf 'b=28\nlz=28\n'; cat tests/golden_b28.txt; } | ./hashjoin-verify > build/verdicts; \
		test $$? -eq 1 && test "$$(sed 's/ .*//' build/verdicts)" = "$$(printf 'FAIL\nOK')"
	./hashjoin-verify -q w=128 2>/dev/null; test $$? -eq 2
	./hashjoin-simple -r 0 --target "" 2>/dev/null; test $$? -eq 2

build/flags: FORCE | build
	@printf '%s\n' $(FLAG_VALUES) | cmp -s - $@ || printf '%s\n' $(FLAG_VALUES) > $@

build:
	mkdir -p $@

clean:
	rm -rf build libhashjoin.a libhashjoin.so hashjoin-verify hashjoin-simple test-hashjoin
