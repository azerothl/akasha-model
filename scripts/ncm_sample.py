"""Fetch bounded NCM samples. Never unpickle remote files."""

from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path("runs/ncm")
REV = "6580ba41a4b0a976dde876fbe84d25327617b0e6"


def download(name, size):
    dst = ROOT / name
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size == size:
        return
    url = f"https://huggingface.co/datasets/hazyresearch/ncm-datasets/resolve/{REV}/{name}"
    req = Request(url, headers={"Range": f"bytes=0-{size - 1}"})
    with urlopen(req, timeout=60) as response:
        if response.status == 206 and not response.headers.get("Content-Range", "").startswith(
            "bytes 0-"
        ):
            raise ValueError("unexpected offset")
        data = response.read(size)
        if len(data) != size:
            raise ValueError("short sample")
    dst.write_bytes(data)
    print(name, len(data), flush=True)


if __name__ == "__main__":
    for name, size in [
        ("train_bpe_8192.bin", 2097152),
        ("train_bpe_8192_offsets.npy", 65536),
        ("bpe_vocab_8192.pickle", 95122),
        ("valid_bpe_8192.bin", 262144),
    ]:
        download("tinystories/" + name, size)
    for level in ("easy", "medium", "hard"):
        for name, size in [("puzzles", 372063), ("solutions", 364063)]:
            download(f"sudoku/{level}/{name}.pickle", size)


def primitives(path):
    """Parse only the literal containers used by this pinned release."""
    import pickletools

    stack = []
    for op, arg, _ in pickletools.genops(path.read_bytes()):
        name = op.name
        if name in ("PROTO", "FRAME", "MEMOIZE"):
            continue
        if name in ("BININT1", "BININT2", "SHORT_BINBYTES"):
            if not stack or not isinstance(stack[-1], list):
                raise ValueError("unexpected literal")
            stack[-1].append(arg)
        elif name == "EMPTY_LIST":
            stack.append([])
        elif name == "EMPTY_DICT":
            stack.append({})
        elif name == "MARK":
            stack.append([])
        elif name == "APPENDS":
            values = stack.pop()
            stack[-1].extend(values)
            if len(stack) > 1:
                item = stack.pop()
                stack[-1].append(item)
        elif name == "SETITEMS":
            values = stack.pop()
            stack[-1].update(zip(values[::2], values[1::2], strict=True))
        elif name == "STOP" and len(stack) == 1:
            return stack[0]
        else:
            raise ValueError(name)
    raise ValueError("truncated file")


def stories(split, count):
    import numpy as np

    root = ROOT / "tinystories"
    vocab = primitives(root / "bpe_vocab_8192.pickle")
    ids = np.fromfile(root / f"{split}_bpe_8192.bin", dtype="<u2")
    if len(vocab) != 8192 or ids.max() >= 8192:
        raise ValueError("invalid vocabulary")
    if split == "train":
        data = (root / "train_bpe_8192_offsets.npy").read_bytes()
        offsets = np.frombuffer(data[10 + int.from_bytes(data[8:10], "little") :], dtype="<i8")
        offsets = offsets[offsets <= len(ids)]
    else:
        offsets = np.flatnonzero(ids == 0) + 1
    examples = []
    for a, b in zip(offsets[:-1], offsets[1:], strict=True):
        if b - a < 38:
            continue
        pos = a + 32
        while pos < b and not vocab[ids[pos]].strip().isalpha():
            pos += 1
        if pos >= b:
            continue
        prompt = b"".join(vocab[i] for i in ids[pos - 20 : pos]).decode("utf8", "replace")
        word = vocab[ids[pos]].decode("ascii").strip()
        examples.append((prompt, word))
        if len(examples) == count:
            return examples
    raise ValueError("insufficient stories")
