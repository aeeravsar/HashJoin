NVCC ?= nvcc
CC ?= cc
ARCH ?= native
CFLAGS ?= -O3
NVCCFLAGS ?= -O3
PTXASFLAGS ?=
WARN = -std=c99 -Wall -Wextra -Werror -pedantic -fno-short-enums
CUDA_COMPILE = $(NVCC) $(CPPFLAGS) $(NVCCFLAGS) -std=c++17 $(if $(PTXASFLAGS),-Xptxas="$(PTXASFLAGS)") -arch=$(ARCH) -I../../src

SOURCES := ../../src/blake3_ref.c ../../src/hashjoin.c
HEADERS := ../../src/hashjoin.h ../../src/hashjoin_internal.h ../../src/blake3_ref.h ../../src/bytes.h
OBJECTS := $(patsubst ../../src/%.c,build/%.o,$(SOURCES))
TEST_OBJECTS := $(OBJECTS) build/solver_cpu.o
CUDA_HEADERS := device_hash.cuh kernels.cuh
TEST_HEADERS := test_cuda.cuh ../../tests/solver_cpu.h
FLAG_NAMES := CC CPPFLAGS CFLAGS LDFLAGS LDLIBS NVCC NVCCFLAGS ARCH PTXASFLAGS
FLAG_VALUES = $(foreach flag,$(FLAG_NAMES),'$(flag)=$(subst ','"'"',$($(flag)))')

.PHONY: all test clean FORCE
.DELETE_ON_ERROR:

all: hashjoin-cuda

hashjoin-cuda: hashjoin_cuda.cu $(CUDA_HEADERS) $(OBJECTS) $(HEADERS) build/flags Makefile
	$(CUDA_COMPILE) $(LDFLAGS) $< $(OBJECTS) $(LDLIBS) -o $@

test-cuda: hashjoin_cuda.cu $(CUDA_HEADERS) $(TEST_HEADERS) $(TEST_OBJECTS) $(HEADERS) build/flags Makefile
	$(CUDA_COMPILE) -DHASHJOIN_CUDA_TEST -I../../tests $(LDFLAGS) $< $(TEST_OBJECTS) $(LDLIBS) -o $@

test: test-cuda
	./test-cuda

# C99 references use the C compiler and are linked into the CUDA C++ host executable.
build/%.o: ../../src/%.c $(HEADERS) build/flags Makefile | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARN) -I../../src -c $< -o $@

build/solver_cpu.o: ../../tests/solver_cpu.c ../../tests/solver_cpu.h $(HEADERS) build/flags Makefile | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARN) -I../../src -I../../tests -c $< -o $@

build/flags: FORCE | build
	@printf '%s\n' $(FLAG_VALUES) | cmp -s - $@ || printf '%s\n' $(FLAG_VALUES) > $@

build:
	mkdir -p $@

clean:
	rm -rf build hashjoin-cuda test-cuda
