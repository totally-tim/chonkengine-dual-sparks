#!/usr/bin/env python3
"""Compare two chonkengine-smoke --score-out files (standard library only).

KL is KL(ref || test) at temperature 1, computed over the ids present in both top-256 lists plus one
bucket for everything else. Merging ids can only lower KL, so this is a lower bound; "rest" is the
reference mass that sits in the merged bucket and shows how much could be hidden there.

Intervals are 95% block bootstraps: consecutive rows of one text are resampled together.

Exit: 0 pass, 1 fail, 2 unusable input, 3 inconclusive (an interval straddles a limit).
"""
import argparse
import array
import json
import math
import random
import struct
import sys

MAGIC = b"CHNKDPS1"
ROW_HEAD = struct.Struct("<iiiiff")


class BadInput(Exception):
    pass


def load(path):
    try:
        data = open(path, "rb").read()
    except OSError as e:
        raise BadInput(f"cannot read {path}: {e.strerror}")
    if data[:8] != MAGIC or len(data) < 12:
        raise BadInput(f"{path} is not a decode score file")
    (n,) = struct.unpack_from("<I", data, 8)
    try:
        head = json.loads(data[12 : 12 + n])
        top, count = head["top"], head["rows"]
    except (ValueError, KeyError) as e:
        raise BadInput(f"{path}: damaged header ({e})")
    size, off = ROW_HEAD.size + 8 * top, 12 + n
    if count == 0 or len(data) != off + count * size:
        raise BadInput(f"{path}: expected {count} rows, file size does not match")
    rows = {}
    for i in range(count):
        at = off + i * size
        text, width, pos, target, nll, tail = ROW_HEAD.unpack_from(data, at)
        ids, lps = array.array("i"), array.array("f")
        ids.frombytes(data[at + ROW_HEAD.size : at + ROW_HEAD.size + 4 * top])
        lps.frombytes(data[at + ROW_HEAD.size + 4 * top : at + size])
        if not math.isfinite(nll) or not all(map(math.isfinite, lps)):
            raise BadInput(f"{path}: non-finite value in row {i}")
        rows.setdefault(width, {})[(text, pos)] = (target, nll, tail, ids, lps)
    return head, rows


def row_stats(ref, test):
    _, nll_p, tail_p, ids_p, lp_p = ref
    _, nll_q, tail_q, ids_q, lp_q = test
    q = dict(zip(ids_q, lp_q))
    kl, rest_p, rest_q = 0.0, math.exp(tail_p), math.exp(tail_q)
    for i, lp in zip(ids_p, lp_p):
        lq = q.pop(i, None)
        if lq is None:
            rest_p += math.exp(lp)
        else:
            kl += math.exp(lp) * (lp - lq)
    rest_q += sum(map(math.exp, q.values()))
    if rest_p > 0.0:
        kl += rest_p * math.log(rest_p / max(rest_q, 1e-30))
    return kl, float(ids_p[0] == ids_q[0]), nll_q - nll_p, rest_p


def mean(xs):
    return sum(xs) / len(xs)


def intervals(keys, stats, block, reps, seed):
    """95% block-bootstrap interval for each of the first three statistics."""
    blocks = {}
    for (text, pos), s in zip(keys, stats):
        blocks.setdefault((text, pos // block), []).append(s)
    sums = [(len(b), *(sum(s[j] for s in b) for j in range(3))) for b in blocks.values()]
    if len(sums) < 20:
        raise BadInput(f"only {len(sums)} blocks: score more text or lower --block")
    rng, draws = random.Random(seed), [[], [], []]
    for _ in range(reps):
        pick = rng.choices(sums, k=len(sums))
        n = sum(p[0] for p in pick)
        for j in range(3):
            draws[j].append(sum(p[j + 1] for p in pick) / n)
    out = []
    for d in draws:
        d.sort()
        out.append((d[int(0.025 * reps)], d[min(reps - 1, int(0.975 * reps))]))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ref")
    ap.add_argument("test")
    ap.add_argument("--ref-width", type=int, help="compare every test width with this reference width")
    ap.add_argument("--max-kl", type=float, default=0.007)
    ap.add_argument("--min-top1", type=float, default=0.97)
    ap.add_argument("--max-dnll", type=float, default=0.01, help="nats per token, one-sided")
    ap.add_argument("--block", type=int, default=128)
    ap.add_argument("--reps", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--expect-fail", action="store_true", help="known-bad control: succeed only on FAIL")
    a = ap.parse_args()

    ref_head, ref = load(a.ref)
    test_head, test = load(a.test)
    for key in ("top", "vocab", "prefill", "texts"):
        if ref_head[key] != test_head[key]:
            raise BadInput(f"the files were scored with different {key}")
    if ref_head["perturb"]:
        raise BadInput("the reference is a known-bad control run")
    if bool(test_head["perturb"]) != a.expect_fail:
        raise BadInput("use --expect-fail with a --perturb run, and only with one")
    for label, head in (("ref ", ref_head), ("test", test_head)):
        print(f"{label} {head['command']}")
        for width, paths in head["paths"].items():
            print(f"     T={width}: " + " ".join(f"{k}={v}" for k, v in paths.items() if v))

    verdicts = []
    for width in sorted(test):
        ref_width = a.ref_width or width
        if ref_width not in ref:
            raise BadInput(f"the reference has no rows at width {ref_width}")
        r, t = ref[ref_width], test[width]
        if r.keys() != t.keys():
            raise BadInput(f"width {width}: the files cover different positions")
        keys = sorted(t)
        if any(r[k][0] != t[k][0] for k in keys):
            raise BadInput(f"width {width}: forced tokens differ")
        if ref_head["paths"][str(ref_width)] == test_head["paths"][str(width)]:
            print(f"note: T={width} dispatched to the same kernel families in both runs")
        stats = [row_stats(r[k], t[k]) for k in keys]
        kl, top1, dnll, rest = (mean([s[j] for s in stats]) for j in range(4))
        ci_kl, ci_top1, ci_dnll = intervals(keys, stats, a.block, a.reps, a.seed)
        # (good end, bad end) of each interval, oriented so that larger is worse.
        checks = [
            (ci_kl[0] - a.max_kl, ci_kl[1] - a.max_kl),
            (a.min_top1 - ci_top1[1], a.min_top1 - ci_top1[0]),
            (ci_dnll[0] - a.max_dnll, ci_dnll[1] - a.max_dnll),
        ]
        verdict = (
            "FAIL" if any(good > 0 for good, _ in checks)
            else "PASS" if all(bad <= 0 for _, bad in checks)
            else "INCONCLUSIVE"
        )
        verdicts.append(verdict)
        print(f"\nT={width} vs ref T={ref_width}: {verdict}  ({len(keys)} rows)")
        print(f"  KL     {kl:.5f}  [{ci_kl[0]:.5f}, {ci_kl[1]:.5f}]  limit {a.max_kl}  (rest {rest:.4f})")
        print(f"  top-1  {top1:.4f}  [{ci_top1[0]:.4f}, {ci_top1[1]:.4f}]  limit {a.min_top1}")
        print(f"  dNLL  {dnll:+.5f}  [{ci_dnll[0]:+.5f}, {ci_dnll[1]:+.5f}]  limit {a.max_dnll}")
        groups = [(x["name"], [s for k, s in zip(keys, stats) if k[0] == i]) for i, x in enumerate(ref_head["texts"])]
        groups += [
            ("position < 2048", [s for k, s in zip(keys, stats) if k[1] < 2048]),
            ("position >= 2048", [s for k, s in zip(keys, stats) if k[1] >= 2048]),
        ]
        for name, g in groups:
            if g:
                print(f"    {name:<22} n={len(g):<6} KL {mean([s[0] for s in g]):.5f}  "
                      f"top-1 {mean([s[1] for s in g]):.4f}  dNLL {mean([s[2] for s in g]):+.5f}")

    result = "FAIL" if "FAIL" in verdicts else "INCONCLUSIVE" if "INCONCLUSIVE" in verdicts else "PASS"
    if a.expect_fail:
        caught = result == "FAIL"
        print(f"\ncontrol {'caught' if caught else 'NOT caught: the gate cannot be trusted'}")
        return 0 if caught else 1
    print(f"\n{result}")
    return {"PASS": 0, "FAIL": 1, "INCONCLUSIVE": 3}[result]


if __name__ == "__main__":
    try:
        sys.exit(main())
    except BadInput as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(2)
