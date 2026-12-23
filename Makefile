SHELL := /bin/bash
.PHONY: check emit gpu assemble sanitize
check:
	blood check
	blood test
	blood lint

emit:
	mkdir -p build
	blood build emit.main -o build/emit
	build/emit > build/demo.ptx

gpu:
	mkdir -p build
	blood build run.main -o build/run
	build/run

assemble: emit
	set -e; for arch in sm_80 sm_90 sm_120 sm_121a; do \
		build/emit $$arch > build/$$arch.ptx; \
		ptxas -arch=$$arch build/$$arch.ptx -o build/$$arch.cubin; \
	done

sanitize: gpu
	compute-sanitizer --tool memcheck --error-exitcode 79 build/run
