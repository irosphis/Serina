#!/usr/bin/env bash
# Linux CTest tiers. The explicit --with-dflash2 launcher supplies the two model directories.
set -euo pipefail
cd /serina/native/build
jobs=${SERINA_JOBS:-3}
case "$1" in
    test) filter=(-R '^Aila(Chat|Bnb4BitLinearKernel|Qwen4ExpKernel)Tests$') ;;
    test-cpu) filter=(-L 'cpu|abi' -LE 'gpu') ;;
    test-native) filter=(-L 'cpu|abi|qwen4_exp') ;;
    *) exit 2 ;;
esac
# CMake script-only tests have no corresponding build target.
manifest=$(ctest --show-only=json-v1 "${filter[@]}")
mapfile -t targets < <(python3 -c 'import json,sys
for t in json.load(sys.stdin)["tests"]:
    if not t["name"].endswith("CMakeTests"):
        print(t["name"])' <<<"$manifest")
(( ${#targets[@]} )) || exit 1
if [[ $1 == test-native ]]; then
    targets+=(AilaBnb4BitLinearKernelTests AilaMoeExpertXmxTests AilaQwen4ExpKernelTests)
fi
cmake --build . --parallel "$jobs" --target "${targets[@]}"
if [[ $1 == test-native ]]; then
    ctest -R '^Aila(Bnb4BitLinearKernel|MoeExpertXmx|Qwen4ExpKernel)Tests$' --output-on-failure --no-tests=error
fi
ctest "${filter[@]}" --output-on-failure --no-tests=error --parallel "$jobs"
