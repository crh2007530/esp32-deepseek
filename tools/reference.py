import argparse
from pathlib import Path
import numpy as np
from model_io import metadata

D, HEAD, H, KH = 1536, 128, 12, 2
FREQ = np.power(np.float32(10000), -np.arange(0, HEAD, 2, dtype=np.float32) / HEAD)
MODEL = Path(__file__).resolve().parents[1] / "sd" / "dseek.bin"


def dequant(data, kind, rows, cols):
    if kind == 0:
        return np.frombuffer(data, dtype="<f4").reshape(rows, cols)
    if kind == 2:
        blocks = np.frombuffer(data, dtype=np.uint8).reshape(-1, 18)
        scale = blocks[:, :2].copy().view("<f2").astype(np.float32)
        code = blocks[:, 2:]
        values = np.concatenate((code & 15, code >> 4), axis=1).astype(np.float32) - 8
        return (scale * values).reshape(rows, cols)
    blocks = np.frombuffer(data, dtype=np.uint8).reshape(-1, 210)
    d = blocks[:, 208:].copy().view("<f2").astype(np.float32)
    lo = blocks[:, :128].reshape(-1, 2, 2, 32)
    hi = blocks[:, 128:192].reshape(-1, 2, 32)
    scales = blocks[:, 192:208].view(np.int8).reshape(-1, 2, 4, 2)
    codes = []
    for group in range(4):
        low = (lo[:, :, group % 2] >> (4 * (group // 2))) & 15
        high = (hi >> (2*group)) & 3
        codes.append(low | (high << 4))
    values = np.stack(codes, axis=2).reshape(-1, 2, 4, 2, 16).astype(np.float32) - 32
    return (values * scales[..., None] * d.reshape(-1, 1, 1, 1, 1)).reshape(rows, cols)


def tensor(desc, start=0, rows=None):
    at, cols, n, kind, stride = desc
    rows = n - start if rows is None else rows
    with MODEL.open("rb") as stream:
        stream.seek(at + start*stride)
        data = stream.read(stride*rows)
    return dequant(data, kind, rows, cols)


def project(desc, x):
    return tensor(desc) @ x


def normalize(x, norm):
    return x * norm / np.sqrt(np.mean(x*x) + np.float32(1e-6))


def rope(x, pos):
    a, b = np.split(x.reshape(-1, HEAD), 2, axis=-1)
    cos, sin = np.cos(pos*FREQ), np.sin(pos*FREQ)
    return np.concatenate((a*cos - b*sin, b*cos + a*sin), axis=-1)


def forward(t, names, layers, keys, values, pos, token, probe):
    x = tensor(t[names["embedding"]], token, 1)[0].copy()
    def best_score(desc, x, rows):
        best = (-1, -np.inf)
        for offset in range(0, rows, 512):
            scores = tensor(desc, offset, min(rows-offset, 512)) @ x
            i = int(np.argmax(scores))
            if scores[i] > best[1]:
                best = (offset+i, scores[i])
        return best
    for i, keys_for_layer in enumerate(layers):
        w = {field: t[name] for field, name in keys_for_layer.items()}
        u = normalize(x, tensor(w["norm"])[0])
        q = rope(project(w["q"], u) + tensor(w["qb"])[0], pos)
        keys[i, pos] = rope(project(w["k"], u) + tensor(w["kb"])[0], pos)
        values[i, pos] = (project(w["v"], u) + tensor(w["vb"])[0]).reshape(KH, HEAD)
        k = np.repeat(keys[i, :pos+1], H//KH, axis=1)
        v = np.repeat(values[i, :pos+1], H//KH, axis=1)
        a = np.einsum("thd,hd->th", k, q) / np.sqrt(np.float32(HEAD))
        a = np.exp(a - np.max(a, axis=0))
        a /= np.sum(a, axis=0)
        x += project(w["o"], np.einsum("th,thd->hd", a, v).reshape(-1))
        u = normalize(x, tensor(w["ffn_norm"])[0])
        g = project(w["gate"], u)
        h = project(w["up"], u) * (g / (1+np.exp(-g)))
        x += project(w["down"], h)
        print("LAYER", pos, i, *map(float, x[[0, 17, 777, -1]]), flush=True)
    final = normalize(x, tensor(t[names["final_norm"]])[0])
    desc = t[names["output"]]
    return best_score(desc, final, 64 if probe else desc[2])


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--probe", action="store_true")
    cli.add_argument("--steps", type=int, choices=range(1, 9), default=1)
    cli.add_argument("--model", type=Path, default=MODEL)
    args = cli.parse_args()
    MODEL = args.model
    if not MODEL.is_file():
        cli.error(f"model file missing: {MODEL}")
    names, layers, descs = metadata(MODEL)
    if args.probe:
        layers = layers[:1]
    steps = 2 if args.probe else args.steps
    kv = np.empty((len(layers), steps, KH, HEAD), dtype=np.float32)
    values = np.empty_like(kv)
    token = 151646
    for pos in range(steps):
        winner, score = forward(descs, names, layers, kv, values, pos, 151646+pos if args.probe else token, args.probe)
        print("TOKEN", pos, winner, float(score), flush=True)
        token = winner

