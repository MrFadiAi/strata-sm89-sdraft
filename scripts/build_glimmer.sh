#!/bin/bash
# Stage-2 clean rebuild (2026-12-26)
export LD_LIBRARY_PATH=$HOME/fixedlib
export PATH=$HOME/cuda13/bin:$HOME/.local/bin:$PATH
cd ~/strata_orig/engine/src/glimmer15 || exit 1
cmake -G Ninja -B build89 -DGLIMMER_GGUF=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DOPENSSL_ROOT_DIR=$HOME/openssl-local > /tmp/cmake.log 2>&1
ninja -C build89 glimmer_runner 2>&1 | grep -iE "error|FAILED" | head -10
ls -la --time-style=+"%H:%M:%S" build89/glimmer_runner 2>/dev/null
