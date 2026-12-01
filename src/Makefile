# Portable Makefile for CertVec (Linux x86_64 AVX-512/AMX/io_uring + Portable macOS/ARM64 Scalar Fallback)
UNAME_S := $(shell uname -s)
UNAME_M := $(shell uname -m)

CXX ?= g++
CC  ?= gcc
ROARING_DIR ?= third_party/CRoaring
LIBURING_DIR ?= third_party/install

COMMON_FLAGS := -O3 -std=c++20 -fPIC -Wall -Wextra -Wno-unused-parameter -I. -I$(ROARING_DIR) -I$(ROARING_DIR)/include -I$(ROARING_DIR)/include/roaring
HEADERS := pm_certvec.h pm_kernels.hpp pm_s3fifo_cache.hpp pm_io_backend.hpp pm_exact_sign.hpp pm_quantize.hpp beta_quantiles_gen.hpp

ifeq ($(UNAME_S),Linux)
  ARCH_FLAGS := -march=native -fopenmp
  ifeq ($(UNAME_M),x86_64)
    AMX_TEST := $(shell $(CXX) -mamx-tile -mamx-bf16 -x c++ -c /dev/null -o /dev/null 2>/dev/null && echo yes || echo no)
    ifeq ($(AMX_TEST),yes)
      ARCH_FLAGS += -mamx-tile -mamx-bf16
    endif
  endif
  ifneq ($(wildcard $(LIBURING_DIR)/lib/liburing.a),)
    IO_FLAGS := -DPM_HAS_LIBURING -I$(LIBURING_DIR)/include
    IO_LIBS  := $(LIBURING_DIR)/lib/liburing.a
  else
    IO_FLAGS :=
    IO_LIBS  :=
  endif
  SHARED_EXT := so
  SHARED_FLAG := -shared
  RPATH_FLAG := -Wl,-rpath,'$$ORIGIN'
  LDFLAGS := -lpthread -ldl
else
  CXX := clang++
  CC  := clang
  ARCH_FLAGS := -DPM_PORTABLE_SCALAR
  IO_FLAGS :=
  IO_LIBS  :=
  SHARED_EXT := dylib
  SHARED_FLAG := -dynamiclib
  RPATH_FLAG := -Wl,-rpath,@loader_path
  LDFLAGS := -lpthread
endif

.PHONY: all clean check-roaring test

all: libpm_certvec.$(SHARED_EXT) test_r6_hardening

check-roaring:
	@if [ ! -f "$(ROARING_DIR)/roaring.c" ] && [ ! -f "$(ROARING_DIR)/amalgamation/roaring.c" ]; then \
		echo "[ERROR] CRoaring amalgamation not found under $(ROARING_DIR). Run scripts/fetch_croaring.sh first."; \
		exit 1; \
	fi

ROARING_C := $(if $(wildcard $(ROARING_DIR)/amalgamation/roaring.c),$(ROARING_DIR)/amalgamation/roaring.c,$(ROARING_DIR)/roaring.c)

roaring_pic.o: $(ROARING_C)
	$(CC) -O3 -fPIC -c $< -o $@

libpm_certvec.$(SHARED_EXT): pm_certvec_core.cpp $(HEADERS) roaring_pic.o
	$(CXX) $(COMMON_FLAGS) $(ARCH_FLAGS) $(IO_FLAGS) $(SHARED_FLAG) pm_certvec_core.cpp roaring_pic.o $(IO_LIBS) -o $@ $(LDFLAGS)

test_r6_hardening: test_r6_hardening.cpp libpm_certvec.$(SHARED_EXT) $(HEADERS) roaring_pic.o
	$(CXX) $(COMMON_FLAGS) $(ARCH_FLAGS) $(IO_FLAGS) test_r6_hardening.cpp -L. $(RPATH_FLAG) -lpm_certvec roaring_pic.o -o $@ $(LDFLAGS)

test: test_r6_hardening
	./test_r6_hardening

clean:
	rm -f roaring_pic.o libpm_certvec.so libpm_certvec.dylib test_r6_hardening
