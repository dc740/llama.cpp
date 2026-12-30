#!/usr/bin/env python3
"""Create a synthetic muse-glimmer GGUF and KVBits shard for serving-loader tests."""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "gguf-py"))

import gguf  # noqa: E402


def add_tensor(writer, name, arr):
    arr = np.ascontiguousarray(arr)
    # GGUF stores ggml ne[] order. Reversing the declared numpy shape keeps the
    # contiguous byte layout unchanged, matching export_gguf.py.
    writer.add_tensor(name, arr, raw_shape=list(arr.shape)[::-1])


def main():
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("kvbits-milestone-a-fixture")
    out_dir.mkdir(parents=True, exist_ok=True)

    base_path = out_dir / "muse-kvbits-base.gguf"
    shard_path = out_dir / "muse-kvbits-shard.gguf"

    n_layer = 52
    n_embd = 256
    n_head = 2
    n_head_kv = 2
    d = 128
    n_ff = 32
    n_vocab = 128
    n_ctx = 256
    codec = list(range(3, n_layer, 4))
    if len(codec) != 13:
        raise RuntimeError("fixture must have 13 codec layers")

    f32 = np.float32
    one = lambda shape: np.ones(shape, dtype=f32)
    zero = lambda shape: np.zeros(shape, dtype=f32)

    writer = gguf.GGUFWriter(base_path, "muse-glimmer")
    writer.add_name("kvbits-milestone-a-fixture")
    writer.add_uint32("muse-glimmer.vocab_size", n_vocab)
    writer.add_uint32("muse-glimmer.context_length", n_ctx)
    writer.add_uint32("muse-glimmer.embedding_length", n_embd)
    writer.add_uint32("muse-glimmer.block_count", n_layer)
    writer.add_uint32("muse-glimmer.feed_forward_length", n_ff)
    writer.add_uint32("muse-glimmer.attention.head_count", n_head)
    writer.add_uint32("muse-glimmer.attention.head_count_kv", n_head_kv)
    writer.add_float32("muse-glimmer.attention.layer_norm_rms_epsilon", 1e-5)
    writer.add_uint32("muse-glimmer.attention.sliding_window", n_ctx // 8)
    writer.add_float32("muse-glimmer.logit_scale", 1.0)
    writer.add_key_value(
        "muse-glimmer.attention.sliding_window_pattern",
        [0 if il % 4 == 3 else 1 for il in range(n_layer)],
        gguf.GGUFValueType.ARRAY,
        gguf.GGUFValueType.UINT32,
    )
    writer.add_string("tokenizer.ggml.model", "test")
    writer.add_key_value(
        "tokenizer.ggml.tokens",
        [f"tok_{i}" for i in range(n_vocab)],
        gguf.GGUFValueType.ARRAY,
        gguf.GGUFValueType.STRING,
    )
    writer.add_key_value(
        "tokenizer.ggml.scores",
        [0.0] * n_vocab,
        gguf.GGUFValueType.ARRAY,
        gguf.GGUFValueType.FLOAT32,
    )

    add_tensor(writer, "token_embd.weight", zero((n_embd, n_vocab)))
    add_tensor(writer, "output_norm.weight", one((n_embd,)))
    add_tensor(writer, "output.weight", zero((n_embd, n_vocab)))

    for il in range(n_layer):
        prefix = f"blk.{il}"
        add_tensor(writer, f"{prefix}.attn_norm.weight", one((n_embd,)))
        add_tensor(writer, f"{prefix}.attn_q_norm.weight", one((d,)))
        add_tensor(writer, f"{prefix}.attn_k_norm.weight", one((d,)))
        add_tensor(writer, f"{prefix}.post_attention_norm.weight", one((n_embd,)))
        add_tensor(writer, f"{prefix}.attn_q.weight", zero((n_embd, n_head * d)))
        add_tensor(writer, f"{prefix}.attn_k.weight", zero((n_embd, n_head_kv * d)))
        add_tensor(writer, f"{prefix}.attn_v.weight", zero((n_embd, n_head_kv * d)))
        add_tensor(writer, f"{prefix}.attn_output.weight", zero((n_head * d, n_embd)))
        add_tensor(writer, f"{prefix}.attn_gate.weight", zero((n_embd, n_head * d)))
        add_tensor(writer, f"{prefix}.ffn_norm.weight", one((n_embd,)))
        add_tensor(writer, f"{prefix}.post_ffw_norm.weight", one((n_embd,)))
        add_tensor(writer, f"{prefix}.ffn_gate.weight", zero((n_embd, n_ff)))
        add_tensor(writer, f"{prefix}.ffn_down.weight", zero((n_ff, n_embd)))
        add_tensor(writer, f"{prefix}.ffn_up.weight", zero((n_embd, n_ff)))

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    r = 512
    r_layer = 384
    g = 64
    levels = 16
    sinks = 4
    window = 128
    flush_block = 16
    h_kv = 2

    shard = gguf.GGUFWriter(shard_path, "kvbits")
    shard.add_string("kvbits.model", "muse-glimmer-fixture")
    for key, value in (
        ("r", r),
        ("r_layer", r_layer),
        ("g", g),
        ("levels", levels),
        ("sinks", sinks),
        ("window", window),
        ("flush_block", flush_block),
        ("h_kv", h_kv),
        ("d", d),
        ("source_step", 0),
    ):
        shard.add_uint32(f"kvbits.{key}", value)

    f16 = np.float16
    i32 = np.int32
    for il in codec:
        prefix = f"kvbits.l{il}"
        add_tensor(shard, f"{prefix}.wk", np.zeros((r_layer, d, h_kv), dtype=f16))
        add_tensor(shard, f"{prefix}.wk_peak", np.ones((h_kv,), dtype=f32))
        add_tensor(shard, f"{prefix}.wv", np.zeros((d, r_layer, h_kv), dtype=f16))
        add_tensor(shard, f"{prefix}.wv_peak", np.ones((h_kv,), dtype=f32))
        add_tensor(shard, f"{prefix}.ck", np.zeros((d, h_kv), dtype=f32))
        add_tensor(shard, f"{prefix}.cv", np.zeros((d, h_kv), dtype=f32))
        add_tensor(shard, f"{prefix}.mu", np.zeros((d, h_kv), dtype=f32))
        add_tensor(shard, f"{prefix}.ef", np.zeros((r_layer, 2 * h_kv * d), dtype=f16))
        add_tensor(shard, f"{prefix}.ef_peak", np.ones((1,), dtype=f32))
        add_tensor(shard, f"{prefix}.enc_bias", np.zeros((r_layer,), dtype=f32))
        add_tensor(shard, f"{prefix}.byte_idx", np.zeros((r_layer // 2,), dtype=i32))
        add_tensor(shard, f"{prefix}.var_idx", np.zeros((r_layer,), dtype=i32))
        add_tensor(shard, f"{prefix}.s2", np.ones((1,), dtype=i32))

    add_tensor(shard, "kvbits.e_bias", np.zeros((r,), dtype=f32))
    add_tensor(shard, "kvbits.codec_layers", np.array(codec, dtype=i32))

    shard.write_header_to_file()
    shard.write_kv_data_to_file()
    shard.write_tensors_to_file()
    shard.close()

    expected = {
        "kvbits.l3.wk": ([r_layer, d, h_kv], gguf.GGMLQuantizationType.F16),
        "kvbits.l3.wv": ([d, r_layer, h_kv], gguf.GGMLQuantizationType.F16),
        "kvbits.l3.ef": ([r_layer, 2 * h_kv * d], gguf.GGMLQuantizationType.F16),
        "kvbits.l3.byte_idx": ([r_layer // 2], gguf.GGMLQuantizationType.I32),
        "kvbits.e_bias": ([r], gguf.GGMLQuantizationType.F32),
        "kvbits.codec_layers": ([len(codec)], gguf.GGMLQuantizationType.I32),
    }
    reader = gguf.GGUFReader(shard_path)
    for name, (shape, dtype) in expected.items():
        tensor = next(t for t in reader.tensors if t.name == name)
        if [int(x) for x in tensor.shape] != shape:
            raise RuntimeError(f"{name}: shape {list(tensor.shape)} != {shape}")
        if tensor.tensor_type != dtype:
            raise RuntimeError(f"{name}: type {tensor.tensor_type} != {dtype}")

    print(base_path)
    print(shard_path)


if __name__ == "__main__":
    main()
