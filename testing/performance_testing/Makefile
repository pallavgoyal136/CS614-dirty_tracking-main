PYTHON ?= python3

.PHONY: build smoke run verify clean

all: build

build:
	$(PYTHON) scripts/build.py

smoke: build
	$(PYTHON) scripts/run_benchmarks.py --small --runs 1 --warmups 0

run: build
	$(PYTHON) scripts/run_benchmarks.py --runs 5 --warmups 1

verify:
	$(PYTHON) scripts/verify_instrumentation.py

clean:
	rm -rf build results sources
