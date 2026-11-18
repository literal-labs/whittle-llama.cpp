#!/usr/bin/env python3
"""Compare two logits dumps (f32, [positions, n_vocab]) of the same token ids.

    python compare.py a.f32 b.f32 --ids 1,2,3 [--n-vocab 248320]

Prints how many positions agree on the argmax, the KL divergence of b from a, how many rows are
bit-identical, and each side's mean next-token NLL on the ids.
"""
import argparse

import numpy as np


def log_softmax(x):
    x = x.astype(np.float64)
    m = x.max(1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(1, keepdims=True))


ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
ap.add_argument("a")
ap.add_argument("b")
ap.add_argument("--ids", required=True, help="the token ids both dumps were made from, comma separated")
ap.add_argument("--n-vocab", type=int, default=248320)
args = ap.parse_args()

a = np.fromfile(args.a, np.float32).reshape(-1, args.n_vocab)
b = np.fromfile(args.b, np.float32).reshape(-1, args.n_vocab)
ids = [int(t) for t in args.ids.split(",")]
if len(a) != len(b) or len(a) != len(ids):
    raise SystemExit(f"{len(a)} and {len(b)} positions for {len(ids)} ids")
la, lb = log_softmax(a), log_softmax(b)
kl = (np.exp(la) * (la - lb)).sum(1)
agree = a.argmax(1) == b.argmax(1)
print(f"positions {len(a)}: argmax agree {agree.sum()}/{len(a)}, KL mean {kl.mean():.2e} max {kl.max():.2e}, "
      f"bit-identical rows {(a == b).all(1).sum()}, max |dlogit| {np.abs(a - b).max():.3f}")
pos = np.arange(len(ids) - 1)
print(f"next-token NLL: a {-la[pos, ids[1:]].mean():.4f}, b {-lb[pos, ids[1:]].mean():.4f}")
