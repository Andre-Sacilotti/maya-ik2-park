"""tools/ik2_kl.py - two runs of maya-ik2 over the same forced tokens, their logits compared.

Each run: IK2_FORCE=ids.txt IK2_LOGITS_OUT=run.f32 maya-ik2 ... --drafting off --gen N (a row of n_vocab F32 a
token, the plain loop's - ik2_main.cu's IK2_LOGITS_OUT).  The first file is the baseline:

    python tools/ik2_kl.py BASE.f32 VARIANT.f32 [--vocab 200058] [--forced ids.txt]

Prints the positions compared, KL(base || variant) mean / median / p99 / max, how often the two agree on the top
token, the largest |dlogp| of the baseline's top token - and with --forced (the ids the runs were fed, the prompt's
continuation) how often each run's top token is the text's next one.  Row i is the model's distribution after forced
token i, so its target is forced token i + 1.  Memory-mapped: the files can be larger than the RAM.
"""
import argparse
import os

import numpy as np


def logp(rows):
    r = rows.astype(np.float64)
    r -= r.max(-1, keepdims=True)
    return r - np.log(np.exp(r).sum(-1, keepdims=True))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("base")
    ap.add_argument("variant")
    ap.add_argument("--vocab", type=int, default=200058)
    ap.add_argument("--forced", help="the ids the runs were fed (comma-separated): next-token accuracy of each run")
    ap.add_argument("--chunk", type=int, default=64, help="rows compared at a time")
    a = ap.parse_args()
    V = a.vocab
    for f in (a.base, a.variant):
        if os.path.getsize(f) % (4 * V):
            raise SystemExit(f"{f}: its size is not a number of rows of {V} F32 (--vocab)")
    A = np.memmap(a.base, np.float32, "r").reshape(-1, V)
    B = np.memmap(a.variant, np.float32, "r").reshape(-1, V)
    n = min(len(A), len(B))
    if n == 0:
        raise SystemExit("no rows to compare")
    forced = None
    if a.forced:
        with open(a.forced) as fh:
            forced = np.array([int(x) for x in fh.read().replace("\n", ",").split(",") if x.strip()])
    kl, top_a, top_b, dtop = [], [], [], []
    for i in range(0, n, a.chunk):
        la, lb = logp(A[i:i + a.chunk][:n - i]), logp(B[i:i + a.chunk][:n - i])
        kl.append((np.exp(la) * (la - lb)).sum(-1))
        ta, tb = la.argmax(-1), lb.argmax(-1)
        top_a.append(ta), top_b.append(tb)
        dtop.append(np.abs(np.take_along_axis(la, ta[:, None], -1) - np.take_along_axis(lb, ta[:, None], -1))[:, 0])
    kl, top_a, top_b, dtop = map(np.concatenate, (kl, top_a, top_b, dtop))
    print(f"{n} positions (base {len(A)}, variant {len(B)} rows)")
    print(f"KL(base || variant): mean {kl.mean():.3e}, median {np.median(kl):.3e}, p99 {np.percentile(kl, 99):.3e}, "
          f"max {kl.max():.3e}")
    print(f"same top token: {np.mean(top_a == top_b) * 100:.2f}% ({int(np.sum(top_a != top_b))} of {n} differ); "
          f"max |dlogp| of the base's top token {dtop.max():.3e}")
    if forced is not None:
        m = min(n, len(forced) - 1)
        if m > 0:
            tgt = forced[1:m + 1]
            print(f"the text's next token is the top one: base {np.mean(top_a[:m] == tgt) * 100:.2f}%, "
                  f"variant {np.mean(top_b[:m] == tgt) * 100:.2f}% ({m} positions)")


if __name__ == "__main__":
    main()
