#!/usr/bin/env bash
# Install just the Vulkan engine and a pinned local HTTP environment. No GPU inference.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
mkdir -p .local/logs
nix-build -E 'with import <nixpkgs> {}; python3.withPackages(ps: [ps.aiohttp ps.mcp ps.jsonschema ps.ddgs])' -o "$PWD/.local/gsq-python"
if [[ ${1:-} == --gateway-only ]]; then exit 0; fi
release=b13304
archive=".local/llama-$release.tar.gz"
digest=2758f180d2ef525e76e9204e47148f381c5c2640f6a83dcb147ea5c733c6219a
if [[ ! -f $archive ]]; then
    curl -fsSL --proto '=https' --retry 4 --continue-at - \
        "https://github.com/ggml-org/llama.cpp/releases/download/$release/llama-$release-bin-ubuntu-vulkan-x64.tar.gz" \
        -o "$archive.part"
    echo "$digest  $archive.part" | sha256sum --check
    mv -- "$archive.part" "$archive"
fi
echo "$digest  $archive" | sha256sum --check
if [[ ! -x .local/llama-$release/llama-server ]]; then tar -xzf "$archive" -C .local; fi
nix-build '<nixpkgs>' -A vulkan-loader -o "$PWD/.local/vulkan-loader"
.local/gsq-python/bin/python3 -I tools/gsq-api.py --probe
