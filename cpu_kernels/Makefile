# On CT211 first source /etc/profile.d/barbatos-rust-cuda.sh
override OUT := /data/barbatos-serve/target-wave4a
export CUDA_VISIBLE_DEVICES :=
export TMPDIR := $(OUT)
export XDG_CACHE_HOME := $(OUT)
CXX := g++
FLAGS := -O3 -std=c++20 -march=znver4 -mavx512f -mavx512bw -mavx512dq -mavx512vl \
         -mavx512vnni -mavx512bf16 -fno-omit-frame-pointer -Wall -Wextra -Werror \
         -pthread -Iinclude
LIB := $(OUT)/libptx_cpu_kernels.a
HEADER := include/ptx_cpu_kernels.h
OBJS := $(OUT)/moe.o $(OUT)/lru.o

.PHONY: all test audit bench check
.NOTPARALLEL: check
all: $(LIB)

$(OUT):
	mkdir -p $@

$(OUT)/%.o: src/%.cpp $(HEADER) Makefile | $(OUT)
	$(CXX) $(FLAGS) -fPIC -c $< -o $@

$(LIB): $(OBJS)
	$(AR) rcs $@ $^

$(OUT)/%: tests/%.cpp $(LIB) $(HEADER) Makefile | $(OUT)
	$(CXX) $(FLAGS) $< $(LIB) -lm -o $@

$(OUT)/abi: $(LIB) $(HEADER) Makefile
	printf '%s\n' '#include "ptx_cpu_kernels.h"' \
	    'int main(void) {' \
	    '    bs_cpu_pool *p = 0; bs_expert_lru *l = 0;' \
	    '    if (bs_cpu_pool_create(1, &p) || bs_expert_lru_create(0, &l)) return 1;' \
	    '    bs_cpu_pool_destroy(p); bs_expert_lru_destroy(l);' \
	    '    return bs_cpu_ue8m0(127) != 1.0f;' \
	    '}' | $(CC) -std=c11 -Wall -Wextra -Werror -Iinclude -x c - -x none \
	    $(LIB) -lstdc++ -lm -pthread -o $@

check: test audit bench

test: $(OUT)/verify $(OUT)/cache $(OUT)/abi
	cd $(OUT) && ./abi && ./cache && ./verify

bench: $(OUT)/verify
	cd $(OUT) && ./verify --bench

# Audit every instantiated tile, including prologue and horizontal sum.
# A stack access anywhere in a dot function is stricter than a loop spill.
audit: $(OUT)/moe.o $(LIB)
	$(AR) p $(LIB) moe.o | cmp - $<
	objdump -d -C -Mintel --no-show-raw-insn $< > $(OUT)/moe.asm
	@awk '\
	function finish() { \
	    if (!active) return; \
	    print name, "K=" start ".." end, op "=" dots, "stack_refs=" stack; \
	    if (stack || !start || dots != expect) bad=1; \
	    count++ \
	} \
	/^[0-9a-f]+ </ { \
	    finish(); active=match($$0,/dot_(bf16|vnni)<[124]>/); \
	    if (active) { \
	        name=substr($$0,RSTART,RLENGTH); bf=(name~/bf16/); \
	        op=bf?"vdpbf16ps":"vpdpbusd"; expect=substr(name,length(name)-1,1)*(bf?4:2); \
	        start=end=""; dots=stack=0 \
	    } \
	    next \
	} \
	active && $$2==op { dots++ } \
	active && /\[[^]]*(rsp|rbp)|[[:space:]](push|pop|call)[[:space:]]/ { stack++ } \
	active && $$2=="jne" && dots { start=$$3; end=substr($$1,1,length($$1)-1) } \
	END { finish(); if (bad || count!=6) exit 1 }' $(OUT)/moe.asm > $(OUT)/spill.audit
	cat $(OUT)/spill.audit
