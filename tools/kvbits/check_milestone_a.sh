#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/../.." && pwd)
BUILD_DIR=${1:-$ROOT/build-kvbits}
LLAMA_CLI=${LLAMA_CLI:-$BUILD_DIR/bin/llama-cli}

if [[ ! -x $LLAMA_CLI ]]; then
    echo "error: llama-cli not found or not executable: $LLAMA_CLI" >&2
    echo "build it first, for example: cmake --build $BUILD_DIR --target llama-cli" >&2
    exit 1
fi

TMPDIR=$(mktemp -d)
trap 'rm -rf "$TMPDIR"' EXIT

python3 "$ROOT/tools/kvbits/make_milestone_a_fixture.py" "$TMPDIR" >/dev/null

BASE=$TMPDIR/muse-kvbits-base.gguf
SHARD=$TMPDIR/muse-kvbits-shard.gguf
NO_SHARD_LOG=$TMPDIR/no-shard.log
SHARD_LOG=$TMPDIR/shard.log

run_cli() {
    local log=$1
    shift
    if ! "$LLAMA_CLI" -v --simple-io --fit off -m "$BASE" --ctx-size 256 -p a -n 1 "$@" >"$log" 2>&1; then
        echo "error: llama-cli failed; last log lines:" >&2
        tail -80 "$log" >&2 || true
        exit 1
    fi
}

need() {
    local pattern=$1
    local log=$2
    local what=$3
    if ! grep -Eq "$pattern" "$log"; then
        echo "error: missing evidence: $what" >&2
        echo "pattern: $pattern" >&2
        tail -120 "$log" >&2 || true
        exit 1
    fi
}

reject() {
    local pattern=$1
    local log=$2
    local what=$3
    if grep -Eq "$pattern" "$log"; then
        echo "error: unexpected evidence: $what" >&2
        grep -E "$pattern" "$log" >&2 || true
        exit 1
    fi
}

run_cli "$NO_SHARD_LOG"
need 'llama_kv_cache_iswa: creating non-SWA KV cache' "$NO_SHARD_LOG" 'fallback iswa base cache'
need 'llama_kv_cache_iswa: creating     SWA KV cache' "$NO_SHARD_LOG" 'fallback iswa SWA cache'
reject 'using kvbits KV cache memory' "$NO_SHARD_LOG" 'kvbits memory without a shard'
reject 'kvbits tensor' "$NO_SHARD_LOG" 'kvbits tensors without a shard'

SHARD_NOFLAG_LOG=$TMPDIR/shard-noflag.log
run_cli "$SHARD_NOFLAG_LOG" --shard "$SHARD"
reject 'using kvbits KV cache memory' "$SHARD_NOFLAG_LOG" 'kvbits memory with shard but no --kvbits flag'
need 'llama_kv_cache_iswa: creating non-SWA KV cache' "$SHARD_NOFLAG_LOG" 'iswa fallback with shard but no flag'

# --kvbits without a shard must fail closed at load time
if "$LLAMA_CLI" -v --simple-io --fit off -m "$BASE" --ctx-size 256 -p a -n 1 --kvbits >"$TMPDIR/flag-noshard.log" 2>&1; then
    echo "error: --kvbits without shard did not fail" >&2
    exit 1
fi
need 'kvbits enabled but no kvbits codec tensors loaded' "$TMPDIR/flag-noshard.log" 'fail-closed error without shard'

run_cli "$SHARD_LOG" --shard "$SHARD" --kvbits
need 'appended extra GGUF shard' "$SHARD_LOG" 'extra shard registration'
need 'load_arch_hparams: kvbits: 13 codec layers, r=512, r_layer=384, h_kv=2, d=128' "$SHARD_LOG" 'codec hparams'
need 'kvbits tensor kvbits\.e_bias +f32 +512,' "$SHARD_LOG" 'global encoder bias shape and dtype'
need 'kvbits tensor kvbits\.codec_layers +i32 +13,' "$SHARD_LOG" 'codec layer tensor shape and dtype'
need 'kvbits tensor kvbits\.l3\.wk +f16 +384, +128, +2,' "$SHARD_LOG" 'WK shape and dtype'
need 'kvbits tensor kvbits\.l3\.wv +f16 +128, +384, +2,' "$SHARD_LOG" 'WV shape and dtype'
need 'kvbits tensor kvbits\.l3\.ef +f16 +384, +512,' "$SHARD_LOG" 'encoder shape and dtype'
need 'kvbits tensor kvbits\.l3\.byte_idx +i32 +192,' "$SHARD_LOG" 'byte index shape and dtype'
need 'create_memory: using kvbits KV cache memory' "$SHARD_LOG" 'kvbits memory selection'
need 'llama_kv_cache_kvbits: creating non-SWA KV cache' "$SHARD_LOG" 'kvbits base cache'
need 'llama_kv_cache_kvbits: creating     SWA KV cache' "$SHARD_LOG" 'kvbits SWA cache'
reject 'llama_kv_cache_iswa: creating non-SWA KV cache' "$SHARD_LOG" 'fallback iswa memory with a shard'

echo "kvbits milestone A validation passed"
