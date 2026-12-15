#!/usr/bin/env bash
set -euo pipefail
cd /serina
jobs=${SERINA_JOBS:-3}
mkdir -p native/http
rm -f native/http/.verified
cmake -S /serina-src -B native/build >/dev/null
cmake --build native/build --target AilaWorker --parallel "$jobs"
# Only GCC needs these paths. They break IntelLLVM's SYCL include order.
export LIBRARY_PATH=/usr/lib:/usr/lib64 C_INCLUDE_PATH=/usr/include CPLUS_INCLUDE_PATH=/usr/include
bash /serina-src/tools/server/dependencies-linux.sh /serina/server-deps "$jobs"
if [[ -d server-deps/prefix/lib64 && ! -e server-deps/prefix/lib ]]; then
    ln -s lib64 server-deps/prefix/lib
fi
JOBS="$jobs" bash /serina-src/tools/server/build-linux.sh /serina/native/build /serina/native/http /serina/server-deps/prefix
ctest --test-dir /serina/native/http --output-on-failure --no-tests=error --timeout 60
git -C /serina-src rev-parse HEAD >native/http/.verified
