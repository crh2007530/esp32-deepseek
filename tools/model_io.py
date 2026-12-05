"""Read the tensor layout for the pinned DeepSeek GGUF."""

import math

from gguf_header import inspect

MODEL_BYTES = 1_066_227_008
FIELDS = {
    "norm": "attn_norm.weight", "q": "attn_q.weight", "qb": "attn_q.bias",
    "k": "attn_k.weight", "kb": "attn_k.bias", "v": "attn_v.weight", "vb": "attn_v.bias",
    "o": "attn_output.weight", "ffn_norm": "ffn_norm.weight",
    "gate": "ffn_gate.weight", "up": "ffn_up.weight", "down": "ffn_down.weight",
}
FORMAT = {0: (1, 4), 2: (32, 18), 14: (256, 210)}


def metadata(path):
    if path.stat().st_size != MODEL_BYTES:
        raise ValueError("Unexpected model length")
    meta, table, base = inspect(path)
    config = tuple(meta["qwen2." + key] for key in (
        "embedding_length", "feed_forward_length", "block_count",
        "attention.head_count", "attention.head_count_kv"))
    assert meta["general.architecture"] == "qwen2" and config == (1536, 8960, 28, 12, 2)
    assert math.isclose(meta["qwen2.attention.layer_norm_rms_epsilon"], 1e-6, rel_tol=1e-5)
    assert meta["qwen2.rope.freq_base"] == 10000 and meta["tokenizer.ggml.bos_token_id"] == 151646
    full = {"embedding": "token_embd.weight", "output": "output.weight", "final_norm": "output_norm.weight"}
    layers = [{field: f"blk.{index}.{name}" for field, name in FIELDS.items()} for index in range(config[2])]
    assert set(full.values()).union(*(set(layer.values()) for layer in layers)) == set(table)
    tensors = {}
    for name, (shape, kind, offset) in table.items():
        cols, rows = shape if len(shape) == 2 else (shape[0], 1)
        group, payload = FORMAT[kind]
        assert cols % group == 0
        stride = cols // group * payload
        assert base + offset + stride * rows <= MODEL_BYTES
        tensors[name] = (base + offset, cols, rows, kind, stride)
    return full, layers, tensors
