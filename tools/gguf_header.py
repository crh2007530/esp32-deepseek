from pathlib import Path
import struct

_SCALAR = {
    0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i",
    6: "f", 7: "?", 10: "Q", 11: "q", 12: "d",
}


def unpack(file, form):
    layout = struct.Struct("<" + form)
    return layout.unpack(file.read(layout.size))


def string(file):
    size, = unpack(file, "Q")
    data = file.read(size)
    if len(data) != size:
        raise EOFError("incomplete GGUF string")
    return data.decode("utf-8")


def value(file, kind, keep):
    if kind == 8:
        if keep:
            return string(file)
        length, = unpack(file, "Q")
        file.seek(length, 1)
    elif kind == 9:
        inner, count = unpack(file, "IQ")
        if inner in _SCALAR:
            file.seek(count * struct.calcsize(_SCALAR[inner]), 1)
        else:
            for _ in range(count):
                value(file, inner, False)
    else:
        return unpack(file, _SCALAR[kind])[0]


def inspect(path):
    with path.open("rb") as file:
        magic, version, tensors, metadata = unpack(file, "4sIQQ")
        if (magic, version) != (b"GGUF", 3):
            raise ValueError("expected a little-endian GGUF v3")
        meta = {}
        for _ in range(metadata):
            name = string(file)
            kind, = unpack(file, "I")
            keep = name.startswith(("general.", "qwen2.", "tokenizer.ggml.")) and kind != 9
            item = value(file, kind, keep)
            if keep:
                meta[name] = item
        entries = {}
        for _ in range(tensors):
            name = string(file)
            dims, = unpack(file, "I")
            shape = unpack(file, "Q"*dims)
            kind, offset = unpack(file, "IQ")
            entries[name] = (shape, kind, offset)
        alignment = meta.get("general.alignment", 32)
        base = (file.tell() + alignment - 1) // alignment * alignment
    return meta, entries, base


if __name__ == "__main__":
    from collections import Counter
    import sys
    meta, entries, base = inspect(Path(sys.argv[1]))
    for key, val in meta.items():
        if key in ("general.architecture", "general.file_type", "general.alignment") or key.startswith("qwen2."):
            print(key, val)
    print("data start", base, Counter(item[1] for item in entries.values()))
    for key, val in entries.items():
        if not key.startswith("blk.") or key.startswith("blk.0."):
            print(key, val)

