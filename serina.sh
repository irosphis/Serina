#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export SERINA_ROOT="$PWD"
weights="${SERINA_MODEL_DIR:-$PWD/models/weights}"
envbin="$PWD/.local/native-env/bin/serina-arc"
# Prior installations can still use the old CLI and NF4 service before the first native build.
[[ -x "$envbin" ]] || envbin="$PWD/.local/env/bin/serina-arc"
cli=/serina/native/build/Aila
[[ -x .local/native/build/Aila ]] || cli=/serina/build/Aila
fail() { printf '%s\n' "$*" >&2; exit 1; }

native_env() {
    nix-build tools/arc.nix -o "$PWD/.local/native-env"
    envbin="$PWD/.local/native-env/bin/serina-arc"
}

api_secret() {
    umask 077
    mkdir -p .local/api
    local file=.local/api/key
    [[ ! -L $file && ! -L .local/api ]] || fail '密钥路径不能是符号链接'
    chmod 700 .local/api
    if [[ ! -e $file ]]; then
        python3 -I -c 'import secrets
with open(".local/api/key", "x") as f:
    print("sk-serina-" + secrets.token_hex(32), file=f)'
    fi
    [[ -f $file && -O $file ]] || fail '请检查 API 密钥文件及其所有者'
    chmod 600 "$file"
    AILA_SERVER_API_KEY=$(<"$file")
    [[ $AILA_SERVER_API_KEY =~ ^sk-serina-[0-9a-f]{64}$ ]] || fail 'API 密钥文件内容异常'
    export AILA_SERVER_API_KEY
}

token_rate() {
    export SERINA_TPS="${SERINA_TPS:-60}"
    [[ $SERINA_TPS =~ ^(0|[1-9][0-9]{0,2})$ ]] || fail 'SERINA_TPS 应为 0 到 999 的整数'
}

nf4_defaults() {
    export SERINA_PREFILL_GEMM="${SERINA_PREFILL_GEMM:-1}"
    export SERINA_FIXED_EXPERTS="${SERINA_FIXED_EXPERTS:-1}"
    export AILA_Q4E_HC_W8A16="${AILA_Q4E_HC_W8A16:-0}"
    export AILA_Q4E_VRAM_RESERVE_MB="${AILA_Q4E_VRAM_RESERVE_MB:-1800}"
}

inference_defaults() {
    nf4_defaults
    select_gpu
    exec 9>.local/gpu.lock
    flock -n 9 || fail '已有 Serina 进程占用 A770，请先关闭另一个聊天或 API 进程'
    check_sizes "$weights" models/qwen4-nf4.sizes
    export AILA_Q4E_PLE_PREFETCH="${AILA_Q4E_PLE_PREFETCH:-1}"
    export SERINA_RELEASE_CACHE="${SERINA_RELEASE_CACHE:-1}"
    token_rate
}

prepare_aurex() {
    local rev=d04b20324dc886a540a3b6543ec4f28658764ea1 target=.local/src/Aurex
    local patch="$PWD/tools/aurex/iq.patch"
    if [[ ! -e $target/.git ]]; then
        git init --quiet "$target"
        git -C "$target" remote add origin "https://github.com/Blackwood416/Aurex.git"
    fi
    if ! git -C "$target" rev-parse --verify -q HEAD >/dev/null; then
        git -C "$target" fetch --depth=1 origin "$rev"
        git -C "$target" checkout --detach "$rev"
    fi
    # Accept the same tracked changes in a local Aurex fork or on a clean upstream checkout.
    if [[ $(git -C "$target" rev-parse HEAD) != "$rev" ]]; then
        git -C "$target" diff --binary --full-index "$rev" HEAD | cmp -s - "$patch" ||
            fail "Unexpected Aurex revision in $target"
    fi
    if ! git -C "$target" apply --reverse --check "$patch" 2>/dev/null; then
        git -C "$target" diff --quiet "$rev" -- || fail "Check local changes in $target before updating Aurex"
        git -C "$target" apply --check "$patch"
        git -C "$target" apply "$patch"
    fi
}

arc_test_lock() {
    mkdir -p .local/src/Aurex/ops/out
    exec 8>.local/src/Aurex/ops/out/gpu_lease.lock
    flock -w 180 8 || fail '另一个 GPU 测试仍在运行'
}

arc() {
    [[ -x $envbin ]] || fail '请先运行 bash serina.sh env'
    exec "$envbin" -c 'exec "$@"' serina "$@"
}

select_gpu() {
    local pci="${SERINA_PCI:-0000:03:00.0}"
    local sys="/sys/bus/pci/devices/$pci"
    [[ -r "$sys/vendor" && $(<"$sys/vendor") == 0x8086 && $(<"$sys/device") == 0x56a0 ]] ||
        fail "在 $pci 未找到 A770（8086:56a0）"
    local node
    node=$(readlink -e "/dev/dri/by-path/pci-$pci-render") || fail '缺少 Intel 渲染节点'
    [[ -c "$node" && -r "$node" && -w "$node" ]] || fail "无法读写 $node"
    local selector=level_zero:0
    # Explicit PP needs the entire Level Zero GPU list for topology validation.
    if [[ ${AILA_PP_DEVICES:-} == *,* ]]; then selector=level_zero:gpu; fi
    export ONEAPI_DEVICE_SELECTOR="${ONEAPI_DEVICE_SELECTOR:-$selector}"
}

check_sizes() {
    local dir=$1 manifest=$2 bytes name
    while read -r bytes name; do
        [[ -f "$dir/$name" && $(stat -c%s "$dir/$name") == "$bytes" ]] ||
            fail "缺少或未完成 $dir/$name"
    done < "$manifest"
}

case "${1:-help}" in
    env)
        mkdir -p .local/{src,opt,logs}
        native_env
        python3 -I tools/fetch.py intel --jobs 4
        ar_bin="$(nix-build '<nixpkgs>' --no-out-link -A binutils-unwrapped)/bin/ar"
        while read -r name _; do
            "$ar_bin" p ".local/debs/$name.deb" data.tar.xz | tar -xJf - -C .local ./opt
        done <tools/intel.lock
        arc icpx --version
        ;;
    probe)
        select_gpu
        arc sycl-ls
        ;;
    build)
        prepare_aurex
        native_env
        arc bash -ec '
            cd /serina
            cmake -S /serina-src -B native/build -G Ninja -DCMAKE_BUILD_TYPE=Release \
                -DAILA_AUREX_DIR=/serina/src/Aurex \
                -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx \
                -DAILA_SYCL_AOT_DG2=ON -DAILA_SYCL_DEVICE_CODE_SPLIT=per_source
            cmake --build native/build --target Aila SerinaGsqCheck AilaGsqArcTests AilaGsqSparseTests SerinaGsqNative --parallel "${SERINA_JOBS:-3}"'
        ;;
    api-build)
        [[ -f .local/native/build/CMakeCache.txt ]] || fail '请先运行 bash serina.sh build'
        native_env
        bash tools/gsq-env.sh --gateway-only
        arc bash /serina-src/tools/build-api.sh
        ;;
    test|test-cpu|test-native)
        nf4_defaults
        [[ -f .local/native/build/CMakeCache.txt ]] || fail '请先运行 bash serina.sh build'
        if [[ $1 == test-native && ( ${2:-} == --with-dflash2 || -n ${SERINA_DRAFT_DIR:-} ) ]]; then
            # This optional real-model test must not share the card with the API.
            exec 9>.local/gpu.lock
            flock -n 9 || fail '已有 Serina 进程占用 A770，请先关闭另一个聊天或 API 进程'
            check_sizes "$weights" models/qwen4-nf4.sizes
            draft="${SERINA_DRAFT_DIR:-$PWD/models/draft}"
            check_sizes "$draft" models/dflash2.sizes
            SERINA_MODEL_DIR=$(realpath "$weights")
            SERINA_DRAFT_DIR=$(realpath "$draft")
            export SERINA_MODEL_DIR SERINA_DRAFT_DIR AILA_QWEN4EXP_MODEL_DIR="$SERINA_MODEL_DIR"
            export SERINA_RELEASE_CACHE="${SERINA_RELEASE_CACHE:-1}"
        fi
        if [[ $1 != test-cpu ]]; then select_gpu; arc_test_lock; fi
        arc bash /serina-src/tools/test-native.sh "$1"
        ;;
    test-pp)
        # Match chunk boundaries and the CPU/GPU expert partition on both sides.
        # The first 4000 ranked 35B experts contain exactly 2000 in each half.
        inference_defaults
        arc_test_lock
        SERINA_MODEL_DIR=$(realpath "$weights")
        export SERINA_MODEL_DIR
        arc bash -ec '
            cd /serina/native/build
            cmake --build . --parallel "${SERINA_JOBS:-3}" --target AilaInterGpuTransportTests AilaQwen4ExpPpTests
            ./AilaInterGpuTransportTests
            gold=$(mktemp)
            trap "unlink \"$gold\"" EXIT
            unset AILA_PP_DEVICES AILA_PP_SPLIT AILA_Q4E_HOTSET_PROFILE
            export AILA_PP_PREFILL_MICRO_CHUNK=256
            AILA_Q4E_MAX_GPU_SLOTS=4000 ./AilaQwen4ExpPpTests "$SERINA_MODEL_DIR" --record "$gold"
            AILA_ALLOW_VIRTUAL_PP=1 AILA_PP_DEVICES=0,0 AILA_PP_SPLIT=20,20 AILA_Q4E_MAX_GPU_SLOTS=2000 \
                ./AilaQwen4ExpPpTests "$SERINA_MODEL_DIR" --verify "$gold"'
        ;;
    test-aurex)
        prepare_aurex
        select_gpu
        arc_test_lock
        arc bash -ec '
            cd /serina
            cmake -S src/Aurex -B native/aurex -G Ninja -DCMAKE_BUILD_TYPE=Release \
                -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx \
                -DAUREX_BUILD_TESTS=ON -DAUREX_BUILD_BENCH=OFF \
                -DAUREX_SYCL_AOT_DG2=ON -DAUREX_SYCL_DEVICE_CODE_SPLIT=per_source
            cmake --build native/aurex --parallel "${SERINA_JOBS:-3}"
            ctest --test-dir native/aurex --output-on-failure --no-tests=error --timeout 180'
        ;;
    fetch) exec python3 -I tools/fetch.py model --jobs "${SERINA_DOWNLOAD_JOBS:-8}" ;;
    fetch-draft) exec python3 -I tools/fetch.py dflash2 ;;
    gsq-env) exec bash tools/gsq-env.sh ;;
    gsq-fetch) exec python3 -I tools/gsq-fetch.py ;;
    gsq-verify) exec python3 -I tools/gsq-fetch.py --verify ;;
    gsq-sparse)
        shift
        arc /serina/native/build/AilaGsqSparseTests "$@"
        ;;
    gsq-native)
        token_rate
        select_gpu
        exec 9>.local/gpu.lock
        flock -n 9 || fail 'A770 已使用。请先停止 API 或使用当前 API'
        arc_test_lock
        [[ -x .local/native/build/SerinaGsqNative ]] || fail '请先运行 bash serina.sh build'
        shift
        mapfile -t shards < <(cut -d' ' -f3 tools/gsq.lock)
        arc /serina/native/build/SerinaGsqNative "$PWD/models/gsq325/${shards[0]}" "$PWD/models/gsq325/${shards[1]}" "$weights" "$@"
        ;;
    gsq-check|gsq-arc)
        check_bin=SerinaGsqCheck
        if [[ $1 == gsq-arc ]]; then
            select_gpu
            arc_test_lock
            check_bin=AilaGsqArcTests
        fi
        [[ -x .local/native/build/$check_bin ]] || fail '请先运行 bash serina.sh build'
        shift
        mapfile -t shards < <(cut -d' ' -f3 tools/gsq.lock)
        arc "/serina/native/build/$check_bin" "$PWD/models/gsq325/${shards[0]}" "$PWD/models/gsq325/${shards[1]}" "$@"
        ;;
    gsq-status) exec python3 -I tools/gsq-switch.py status ;;
    xmx-on|xmx-off) exec python3 -I tools/gsq-switch.py "$1" ;;
    fast-enable) exec python3 -I tools/gsq-switch.py gsq-fast ;;
    arc-enable) exec python3 -I tools/gsq-switch.py gsq-arc ;;
    gsq-enable) exec python3 -I tools/gsq-switch.py gsq325 ;;
    nf4-enable) exec python3 -I tools/gsq-switch.py nf4 ;;
    status) exec python3 -I tools/fetch.py status ;;
    verify)
        (cd -- "$weights" && sha256sum --check --quiet "$SERINA_ROOT/models/qwen4-nf4.sha256")
        if [[ -f models/draft/model.safetensors || ${SERINA_ACCEL:-} == dflash2 ]]; then
            (cd models/draft && sha256sum --check --quiet "$SERINA_ROOT/models/dflash2.sha256")
        fi
        ;;
    check|speed|soak)
        suite=$1
        shift
        limit=384
        [[ $suite == check ]] && limit=64
        python3 -I tools/workload.py "$suite" |
            bash serina.sh chat --stream --stream-chunk 1 --max-new-tokens "$limit" "$@"
        ;;
    api-test) shift; exec python3 -I tools/check-api.py "$@" ;;
    api-doctor) shift; exec python3 -I tools/check-phone.py "$@" ;;
    api-key)
        api_secret
        printf '%s\n' "$AILA_SERVER_API_KEY"
        ;;
    api|api-phone|api-chatbox)
        [[ $# == 1 ]] || fail 'API 启动命令不接受附加参数'
        exec bash tools/api-service.sh
        ;;
    _api-serve)
        [[ $# == 1 ]] || fail 'API 启动命令不接受附加参数'
        backend=nf4
        [[ ! -f .local/api/backend ]] || backend=$(<.local/api/backend)
        if [[ $backend == gsq325 || $backend == gsq-arc || $backend == gsq-fast ]]; then
            if [[ $backend != gsq325 ]]; then token_rate; fi
            select_gpu
            exec 9>.local/gpu.lock
            flock -n 9 || fail '已有 Serina 进程占用 A770'
            api_secret
            if [[ $backend == gsq-fast ]]; then
                exec .local/gsq-python/bin/python3 -I tools/gsq-api.py --arc-fast
            elif [[ $backend == gsq-arc ]]; then
                exec .local/gsq-python/bin/python3 -I tools/gsq-api.py --arc
            fi
            exec .local/gsq-python/bin/python3 -I tools/gsq-api.py
        fi
        [[ $backend == nf4 ]] || fail "Unknown API backend"
        native=native/
        if [[ ! -e .local/native/http/.verified ]]; then
            native=
            envbin="$PWD/.local/http-env/bin/serina-arc"
        fi
        [[ -x $envbin && -x .local/${native}http/AilaServer && -x .local/${native}build/AilaWorker ]] || fail '请先运行 bash serina.sh api-build'
        inference_defaults
        api_secret
        [[ -x .local/gsq-python/bin/python3 ]] || fail '请先运行 bash serina.sh api-build 安装网关'
        context=${SERINA_API_CONTEXT:-262144}
        [[ $context =~ ^(32768|65536|131072|262144|524288)$ ]] || fail 'SERINA_API_CONTEXT 可选 32768、65536、131072、262144 或 524288'
        export AILA_SERVER_EXIT_ON_WORKER_FAULT=1
        export SERINA_FIT_OUTPUT="${SERINA_FIT_OUTPUT:-1}"
        export SERINA_TOOL_RECOVERY="${SERINA_TOOL_RECOVERY:-1}"
        # Keep one active request. A suspended peer retains its prefix in host RAM.
        # A 512K KV mirror uses over 5 GiB per session before other allocations.
        cache_default=1
        if (( context > 262144 )); then
            cache_default=0
            export AILA_Q4E_SKIP_VISION="${AILA_Q4E_SKIP_VISION:-1}"
        fi
        if [[ ${AILA_PP_DEVICES:-} != *,* ]]; then
            # Single A770 + Ryzen 9955HX. Keep the original 16K device KV pool
            # when the second cache would otherwise shrink it to 8208 tokens.
            export AILA_Q4E_CPU_POOL_PIN="${AILA_Q4E_CPU_POOL_PIN:-0}"
            if (( context == 262144 )); then
                export AILA_Q4E_KV_RESIDENT_TOKENS="${AILA_Q4E_KV_RESIDENT_TOKENS:-16384}"
            fi
        fi
        export AILA_Q4E_TWO_CHAT_CACHE="${AILA_Q4E_TWO_CHAT_CACHE:-$cache_default}"
        export AILA_Q4E_RESIDENT_SESSIONS="${AILA_Q4E_RESIDENT_SESSIONS:-1}"
        chunk=${SERINA_API_CHUNK:-8192}
        [[ $chunk =~ ^[1-9][0-9]{0,3}$ && $chunk -le 8192 ]] || fail 'SERINA_API_CHUNK 应为 1 到 8192 的整数'
        exec .local/gsq-python/bin/python3 -I tools/gsq-api.py --nf4 "$envbin" -c 'exec "$@"' serina "/serina/${native}http/AilaServer" --model "$(realpath "$weights")" --worker "/serina/${native}build/AilaWorker" \
            --model-id serina --no-webui \
            --context "$context" --max-new-tokens auto --prefill-chunk-size "$chunk" --sessions 1 \
            --default-temperature 0 --cpu-threads 8 --no-mtp --no-ple-host-ram
        ;;
    smoke|chat|ask|bench)
        inference_defaults
        [[ -x .local/${cli#/serina/} ]] || fail '请先运行 bash serina.sh build'
        action=$1
        shift
        args=(--model "$(realpath "$weights")" --max-seq "${SERINA_CONTEXT:-4096}"
              --prefill-chunk "${SERINA_CHUNK:-4096}" --cpu-threads "${SERINA_THREADS:-8}"
              --greedy --thinking-budget 0)
        mode=${SERINA_ACCEL:-mtp}
        if [[ -z ${SERINA_ACCEL:-} && ${SERINA_MTP:-1} == 0 ]]; then mode=plain; fi
        if [[ $action == bench ]]; then
            mode=plain
            export SERINA_TPS=0
        fi
        case "$mode" in
            plain) args+=(--no-mtp) ;;
            mtp) args+=(--mtp) ;;
            dflash2)
                check_sizes "$PWD/models/draft" models/dflash2.sizes
                args+=(--no-mtp --dflash2-model "$PWD/models/draft")
                ;;
            *) fail "SERINA_ACCEL 可选 plain、mtp、dflash2" ;;
        esac
        case "$action" in
            smoke)
                arc "$cli" "${args[@]}" --max-new-tokens 64 --messages-json - --no-stream "$@" \
                    <<<'{"messages":[{"role":"user","content":"请只回复计算结果，不要解释。17 加 25 等于多少？"}]}' ;;
            ask) arc "$cli" "${args[@]}" --messages-json - --no-stream "$@" ;;
            bench) arc "$cli" "${args[@]}" --bench --bench-warmup 1 --bench-iters 3 --bench-pp 512 --bench-tg 128 "$@" ;;
            chat) arc "$cli" "${args[@]}" "$@" ;;
        esac
        ;;
    help|-h|--help) printf '%s\n' 'bash serina.sh {env|probe|build|test|test-cpu|test-native [--with-dflash2]|test-pp|test-aurex|fetch|fetch-draft|status|verify|smoke|check|ask|bench|speed|soak|chat|api-build|api|api-key|api-test [--speed|--soak]|api-doctor [设备IP]|gsq-env|gsq-fetch|gsq-verify|gsq-check [--layer 0..39]|gsq-arc [--layer 0..40] [--bench]|gsq-sparse [--long]|gsq-native {--prompt TEXT|--self-test} [--slots N|--resident [--xmx-prefill]] [--context N] [--no-think] [--max-tokens N] [--verify-mtp]|gsq-status|gsq-enable|arc-enable|fast-enable|xmx-on|xmx-off|nf4-enable}' ;;
    *) fail "未知步骤 $1" ;;
esac
