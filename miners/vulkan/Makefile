CC ?= cc
CFLAGS ?= -O3
GLSLC ?= glslc
GLSLANG ?= glslangValidator
SPIRV_VAL ?= spirv-val

WARN = -std=c99 -Wall -Wextra -Werror -pedantic -fno-short-enums
SOURCES = vulkan_context.c vulkan_solver.c ../../src/blake3_ref.c ../../src/hashjoin.c
HEADERS = abi.h vulkan_context.h vulkan_solver.h ../../tools/cli.h \
	../../src/blake3_ref.h ../../src/bytes.h ../../src/hashjoin.h ../../src/hashjoin_internal.h
SHADERS = reset_graph top_up_pages rewind_wave free_wave_pages finish_level generate bucket_round bucket_round_subgroup recover_leaves
EMBEDDED = $(SHADERS:%=build/%.spv.h)
GLSL_HEADERS = abi.h $(wildcard shaders/*.glsl)
FLAG_NAMES = CC CPPFLAGS CFLAGS LDFLAGS LDLIBS GLSLC GLSLANG SPIRV_VAL
FLAG_VALUES = $(foreach flag,$(FLAG_NAMES),'$(flag)=$(subst ','"'"',$($(flag)))')

.PHONY: all test check-shaders clean FORCE
.DELETE_ON_ERROR:

all: hashjoin-vulkan

hashjoin-vulkan: hashjoin_vulkan.c $(SOURCES) $(HEADERS) $(EMBEDDED) build/flags Makefile
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARN) -I../../src -I../../tools $(LDFLAGS) hashjoin_vulkan.c $(SOURCES) $(LDLIBS) -lvulkan -o $@

test-vulkan: test_vulkan.c $(SOURCES) $(HEADERS) ../../tests/solver_cpu.c ../../tests/solver_cpu.h $(EMBEDDED) build/flags Makefile
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARN) -DHASHJOIN_VULKAN_TEST -I../../src -I../../tools -I../../tests $(LDFLAGS) test_vulkan.c $(SOURCES) ../../tests/solver_cpu.c $(LDLIBS) -lvulkan -o $@

test: test-vulkan
	./test-vulkan

build:
	mkdir -p $@

build/flags: FORCE | build
	@printf '%s\n' $(FLAG_VALUES) | cmp -s - $@ || printf '%s\n' $(FLAG_VALUES) > $@

build/%.spv: shaders/%.comp $(GLSL_HEADERS) build/flags Makefile | build
	$(GLSLC) --target-env=vulkan1.1 -O -Werror -I. $< -o $@

build/bucket_round_subgroup.spv: shaders/bucket_round.comp $(GLSL_HEADERS) build/flags Makefile | build
	$(GLSLC) --target-env=vulkan1.1 -DSUBGROUP_REFILL -O -Werror -I. $< -o $@

# SPIR-V files contain little-endian bytes. Emit native uint32_t literals for pCode.
build/%.spv.h: build/%.spv Makefile
	@od -An -v -t x1 $< > $@.tmp && \
	    awk -v name='$*' 'BEGIN { printf "static const uint32_t %s_spv[] = {\n", name } \
	        { for (i = 1; i <= NF; i += 4) printf "0x%s%s%s%su, ", $$(i+3), $$(i+2), $$(i+1), $$i; print "" } \
	        END { print "};" }' $@.tmp > $@ && $(RM) $@.tmp

check-shaders: $(SHADERS:%=build/%.validated)

build/%.validated: build/%.spv
	$(SPIRV_VAL) --target-env vulkan1.1 $<
	$(GLSLANG) -V --target-env vulkan1.1 -I. $(if $(filter bucket_round_subgroup,$*),-DSUBGROUP_REFILL shaders/bucket_round.comp,shaders/$*.comp) -o build/$*.glslang.spv
	$(SPIRV_VAL) --target-env vulkan1.1 build/$*.glslang.spv
	touch $@

.SECONDARY: $(SHADERS:%=build/%.spv)

clean:
	rm -rf build hashjoin-vulkan test-vulkan
