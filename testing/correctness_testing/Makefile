NVCC ?= nvcc
CUDA_ARCH ?= sm_61
TARGET := bin/uvm_dt_correctness
NVCCFLAGS := -std=c++14 -arch=$(CUDA_ARCH) -I./common
LDLIBS := -lpthread
CUDA_LIB_DIR ?= /usr/local/cuda/lib64
NVIDIA_UVM_LIB_DIR ?= /home/cs614/data/NVIDIA-Linux-x86_64-575.51.03
RUN_ENV := env LD_LIBRARY_PATH=$(NVIDIA_UVM_LIB_DIR):$(CUDA_LIB_DIR)
SOURCES := main.cu \
           suite_basic.cu \
           suite_validation.cu \
           suite_migration.cu \
           suite_concurrency.cu \
           suite_coverage_gaps.cu

.PHONY: all clean list run run-probes

all: $(TARGET)

$(TARGET): $(SOURCES) common/uvm_dt_ioctl.h common/uvm_dt_test_common.h common/suites.h
	@mkdir -p bin
	$(NVCC) $(NVCCFLAGS) -o $@ $(SOURCES) $(LDLIBS)

list: $(TARGET)
	$(RUN_ENV) ./$(TARGET) --list

run: $(TARGET)
	sudo $(RUN_ENV) ./$(TARGET) --kind all

run-probes: $(TARGET)
	sudo $(RUN_ENV) ./$(TARGET) --kind probe

clean:
	rm -f $(TARGET)
