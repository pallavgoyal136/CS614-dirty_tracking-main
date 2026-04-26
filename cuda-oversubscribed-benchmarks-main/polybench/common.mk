ARCH ?= -gencode arch=compute_61,code=sm_61

all:
	nvcc $(ARCH) -Wno-deprecated-gpu-targets -O3 ${CUFILES} ${DEF} -o ${EXECUTABLE}

debug:
	nvcc $(ARCH) -g -Wno-deprecated-gpu-targets ${CUFILES} ${DEF} -o ${EXECUTABLE}

clean:
	rm -f *~ *.exe
