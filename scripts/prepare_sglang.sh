#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
revision=7c35342c10e201899e22fe2972d40e60da19ff3e
dest=upstream/sglang
if [[ ! -d "$dest/.git" ]]; then
    mkdir -p upstream
    git clone --filter=blob:none --no-checkout https://github.com/sgl-project/sglang.git "$dest"
    git -C "$dest" checkout --detach "$revision"
fi
if [[ "$(git -C "$dest" rev-parse HEAD)" != "$revision" ]]; then
    echo "Expected SGLang revision $revision in $dest" >&2
    exit 1
fi
patch="$PWD/sglang/beacon.patch"
if ! git -C "$dest" apply --reverse --check "$patch" 2>/dev/null; then
    git -C "$dest" apply --check "$patch"
    git -C "$dest" apply "$patch"
fi
echo "Patched checkout: $PWD/$dest"
