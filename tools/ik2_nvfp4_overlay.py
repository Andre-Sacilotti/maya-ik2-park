"""tools/ik2_nvfp4_overlay.py - Inkling-2-Mini's Q8_0 experts as NVFP4, in a small GGUF that maya-ik2 reads over the
model (IK2_OVERLAY=FILE: a tensor of the overlay takes the place of the model's of the same name).

unsloth's UD-Q4_K_XL keeps layers 20-23's experts in Q8_0 (8.1 MiB an expert, 4.1 GiB) and the others in NVFP4 (4.3
MiB).  As NVFP4 they take 2.2 GiB - 1.9 GiB less VRAM - and run on the tensor-core kernels the other layers use.
Lossy: measure it (tools/ik2_kl.py) before using it.

    python tools/ik2_nvfp4_overlay.py MODEL.gguf OUT.gguf [--layers 20,21,22,23] [--search 2] [--jobs 8]

Each expert: its Q8_0 rows decoded, divided by the expert's scale (amax / (6 * 448): the largest 16-value block's
UE4M3 scale at the top of its range), and every 16 values given the UE4M3 scale that makes their squared error the
smallest among the code nearest amax / 6 and --search codes either side (0: llama.cpp's quantize_row_nvfp4_ref, the
nearest only), each value the nearest E2M1 under it.  The block layout is ggml's block_nvfp4 (4 scale bytes, 32 bytes
of nibbles: a 16-value part's first 8 values in the low nibbles, the next 8 in the high ones).
"""
import argparse
import os
import struct
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gguf_reader import GGUFFile  # noqa: E402

Q8_0, NVFP4, F32 = 8, 40, 0
E2M1 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6], np.float32)
MID = (E2M1[1:] + E2M1[:-1]) / 2


def ue4m3_table():
    """raw values of the UE4M3 codes 0 .. 0x7E (monotonic; 0x7F is NaN), as ggml_ue4m3_to_fp32 * 2."""
    u = np.arange(0x7F)
    e, m = (u >> 3) & 15, u & 7
    return np.where(e == 0, m * 2.0 ** -9, (1 + m / 8.0) * 2.0 ** (e - 7)).astype(np.float32)


UE = ue4m3_table()


def q8_rows(raw, n_rows, row_w):
    """Q8_0 bytes of n_rows rows of row_w values -> float32 [n_rows][row_w]."""
    b = np.frombuffer(raw, np.uint8).reshape(-1, 34)
    d = b[:, :2].copy().view(np.float16).astype(np.float32)
    q = b[:, 2:].view(np.int8).astype(np.float32)
    return (q * d).reshape(n_rows, row_w)


def nvfp4_rows(x, search):
    """float32 [n][row_w] (row_w a multiple of 64) -> block_nvfp4 bytes [n][row_w / 64][36]."""
    n, w = x.shape
    sub = x.reshape(-1, 16)                                     # 16-value parts, in order
    amax = np.abs(sub).max(1)
    c0 = np.clip(np.searchsorted(UE, amax / 6.0), 0, 0x7E)      # (the code at or above amax / 6)
    best_err = np.full(len(sub), np.inf, np.float32)
    best_u = np.zeros(len(sub), np.int32)
    best_q = np.zeros(sub.shape, np.uint8)
    for dc in range(-search - 1, search + 1):
        u = np.clip(c0 + dc, 0, 0x7E)
        r = UE[u]
        with np.errstate(divide="ignore", invalid="ignore"):
            v = np.where(r[:, None] > 0, sub / r[:, None], 0.0)
        mag = np.searchsorted(MID, np.abs(v)).astype(np.uint8)  # (nearest E2M1 magnitude, 0 .. 7)
        err = ((sub - np.sign(v) * E2M1[mag] * r[:, None]) ** 2).sum(1)
        better = err < best_err
        best_err = np.where(better, err, best_err)
        best_u = np.where(better, u, best_u)
        q = np.where((v < 0) & (mag > 0), mag + 8, mag).astype(np.uint8)
        best_q[better] = q[better]
    nb = w // 64
    out = np.zeros((n * nb, 36), np.uint8)
    out[:, :4] = best_u.reshape(-1, 4)
    q = best_q.reshape(-1, 4, 16)                               # [block][part][16]
    out[:, 4:] = (q[:, :, :8] | (q[:, :, 8:] << 4)).reshape(-1, 32)
    return out.reshape(n, nb * 36)


def one_expert(args):
    path, off, n_rows, row_w, search = args
    mm = np.memmap(path, np.uint8, "r")
    nbytes = n_rows * row_w // 32 * 34
    x = q8_rows(mm[off:off + nbytes].tobytes(), n_rows, row_w)
    amax = float(np.abs(x).max())
    s = amax / (6.0 * 448.0) if amax > 0 else 1.0
    q = nvfp4_rows(x / s, search)
    # the error this expert carries, relative: |dequant - x| / |x|
    sub = q.reshape(-1, 36)
    u = UE[sub[:, :4].astype(np.int32)].reshape(-1, 4, 1)
    lo, hi = sub[:, 4:] & 15, sub[:, 4:] >> 4
    nib = np.concatenate([lo.reshape(-1, 4, 8), hi.reshape(-1, 4, 8)], 2)
    val = np.where(nib >= 8, -E2M1[nib & 7], E2M1[nib & 7]) * u * s
    rel = float(np.linalg.norm(val.reshape(x.shape) - x) / max(np.linalg.norm(x), 1e-30))
    return q.tobytes(), s, rel


def write_gguf(path, tensors):
    """tensors: [(name, dims (ne0 first), type, bytes)] -> a GGUF v3 with no metadata, alignment 32."""
    def s(b):
        return struct.pack("<Q", len(b)) + b
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), 0)
    infos, off = b"", 0
    for name, dims, ty, data in tensors:
        infos += s(name.encode()) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims)
        infos += struct.pack("<IQ", ty, off)
        off += (len(data) + 31) // 32 * 32
    pre = head + infos
    pad = (-len(pre)) % 32
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(pre + b"\0" * pad)
        for _, _, _, data in tensors:
            f.write(data)
            f.write(b"\0" * ((-len(data)) % 32))
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("model")
    ap.add_argument("out")
    ap.add_argument("--layers", default="20,21,22,23")
    ap.add_argument("--search", type=int, default=2, help="UE4M3 codes tried either side of amax / 6 (0: the ref's)")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    a = ap.parse_args()
    g = GGUFFile(a.model)
    T = {t.name: t for t in g.tensors}
    out = []
    with ProcessPoolExecutor(a.jobs) as ex:
        for l in [int(x) for x in a.layers.split(",")]:
            for part in ("gate_up", "down"):
                name = f"blk.{l}.ffn_{part}_exps.weight"
                t = T.get(name)
                if t is None or t.type_id != Q8_0:
                    print(f"{name}: {'missing' if t is None else t.type_name} - left as it is")
                    continue
                row_w, n_rows, n_exp = t.shape
                per = n_rows * row_w // 32 * 34
                base = g.data_start + t.offset
                res = list(ex.map(one_expert, [(a.model, base + e * per, n_rows, row_w, a.search) for e in range(n_exp)]))
                data = b"".join(r[0] for r in res)
                sc = np.array([r[1] for r in res], np.float32)
                rel = np.array([r[2] for r in res])
                print(f"{name}: {n_exp} experts, {len(data) / 2**20:.0f} MiB (was {per * n_exp / 2**20:.0f}); "
                      f"relative error mean {rel.mean():.4f}, max {rel.max():.4f}", flush=True)
                out.append((name, [row_w, n_rows, n_exp], NVFP4, data))
                out.append((f"blk.{l}.ffn_{part}_exps.scale", [n_exp], F32, sc.tobytes()))
    write_gguf(a.out, out)
    print(f"{a.out}: {len(out)} tensors, {os.path.getsize(a.out) / 2**30:.2f} GiB")


if __name__ == "__main__":
    main()
