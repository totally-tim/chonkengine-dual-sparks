#!/usr/bin/env python3
"""Compare chonkengine-smoke quality score files with 95% block-bootstrap CIs and Perplexity.

Supported modes:
  1. Legacy CHNKDPS1 vs CHNKDPS1 (100% backward compatible with lbf16.bin / main-bf16.bin):
     KL is KL(ref || test) at T=1 over top-256 intersection + merged tail bucket (a lower bound),
     now reported alongside exact Perplexity (exp(mean NLL)) for ref and test.
  2. Exact Full-Vocabulary CHNKFUL1 vs CHNKFUL1 (streaming, constant O(V) RAM):
     Computes exact full-vocabulary KL(P_ref || Q_test) across all 262,144 tokens, exact Perplexity,
     top-1 match, dNLL, max raw logit diff, max logprob diff, and tail KL outside top-256.
  3. Exact Full-Vocabulary Streaming Report CHNKEXK1 (single-file output of --compare-full-out):
     Fast (<50 ms) 95% block-bootstrap CI + Perplexity + exact full-vocab KL + max-logit-diff gate.

Intervals are 95% block bootstraps: consecutive rows of one text are resampled together.

Exit: 0 pass, 1 fail, 2 unusable input, 3 inconclusive (an interval straddles a limit).
"""
import argparse
import array
import json
import math
import os
import random
import struct
import sys
import tempfile

try:
    import numpy as np
except ImportError:
    np = None

MAGIC_DPS = b"CHNKDPS1"
MAGIC_FUL = b"CHNKFUL1"
MAGIC_END = b"CHNKEND1"
MAGIC_EXK = b"CHNKEXK1"

ROW_HEAD = struct.Struct("<iiiiff")
FULL_ROW_HEAD = struct.Struct("<iiiiifff")  # 32 B
EXK_ROW = struct.Struct("<iiiiiiffffff")    # 48 B


class BadInput(Exception):
    pass


def read_magic(path):
    try:
        with open(path, "rb") as f:
            m = f.read(8)
    except OSError as e:
        raise BadInput(f"cannot read {path}: {e.strerror}")
    if len(m) < 8:
        raise BadInput(f"{path} is too short to be a decode score file")
    return m


def load_dps(path):
    try:
        data = open(path, "rb").read()
    except OSError as e:
        raise BadInput(f"cannot read {path}: {e.strerror}")
    if data[:8] != MAGIC_DPS or len(data) < 12:
        raise BadInput(f"{path} is not a CHNKDPS1 decode score file")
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


def open_ful_index(path):
    try:
        f = open(path, "rb")
    except OSError as e:
        raise BadInput(f"cannot read {path}: {e.strerror}")
    if f.read(8) != MAGIC_FUL:
        f.close()
        raise BadInput(f"{path} is not a CHNKFUL1 full-vocab score file")
    raw_len = f.read(4)
    if len(raw_len) < 4:
        f.close()
        raise BadInput(f"{path}: truncated header length")
    (n,) = struct.unpack("<I", raw_len)
    try:
        head = json.loads(f.read(n))
        count, vocab, dtype = head["rows"], head["vocab"], head["dtype"]
    except (ValueError, KeyError) as e:
        f.close()
        raise BadInput(f"{path}: damaged CHNKFUL1 header ({e})")
    if dtype not in ("fp32", "fp16") or count <= 0 or vocab <= 0:
        f.close()
        raise BadInput(f"{path}: invalid CHNKFUL1 metadata (rows={count}, vocab={vocab}, dtype={dtype})")
    elem_bytes = 2 if dtype == "fp16" else 4
    rec_bytes = FULL_ROW_HEAD.size + vocab * elem_bytes
    data_base = 12 + n
    f.seek(0, os.SEEK_END)
    file_size = f.tell()
    data_end = data_base + count * rec_bytes
    if file_size < data_end:
        f.close()
        raise BadInput(f"{path}: truncated CHNKFUL1 payload ({file_size} < {data_end})")

    # Optional CHNKEND1 trailing paths JSON footer.
    if "paths" not in head:
        head["paths"] = {}
    if file_size >= data_end + 12:
        f.seek(file_size - 12)
        (flen,) = struct.unpack("<I", f.read(4))
        end_m = f.read(8)
        if end_m == MAGIC_END and data_end + flen + 12 == file_size:
            f.seek(data_end)
            try:
                head["paths"] = json.loads(f.read(flen))
            except ValueError as e:
                f.close()
                raise BadInput(f"{path}: damaged CHNKEND1 footer ({e})")
        elif file_size != data_end:
            f.close()
            raise BadInput(f"{path}: trailing bytes after CHNKFUL1 payload")
    elif file_size != data_end:
        f.close()
        raise BadInput(f"{path}: unexpected CHNKFUL1 file size")

    index = {}
    for i in range(count):
        off = data_base + i * rec_bytes
        f.seek(off)
        text, width, pos, target, top1, nll, lse, max_l = FULL_ROW_HEAD.unpack(
            f.read(FULL_ROW_HEAD.size)
        )
        if not (math.isfinite(nll) and math.isfinite(lse) and math.isfinite(max_l)):
            f.close()
            raise BadInput(f"{path}: non-finite header field in row {i}")
        index.setdefault(width, {})[(text, pos)] = (
            off + FULL_ROW_HEAD.size,
            target,
            top1,
            nll,
            lse,
            max_l,
        )
    return f, head, index


def read_ful_logprobs(f, offset, vocab, dtype):
    f.seek(offset)
    if np is not None:
        dt = np.float16 if dtype == "fp16" else np.float32
        arr = np.frombuffer(f.read(vocab * (2 if dtype == "fp16" else 4)), dtype=dt).astype(
            np.float64
        )
        if not np.all(np.isfinite(arr)):
            raise BadInput("non-finite logprob in CHNKFUL1 row")
        return arr
    raw = f.read(vocab * (2 if dtype == "fp16" else 4))
    fmt = f"<{vocab}{'e' if dtype == 'fp16' else 'f'}"
    vals = struct.unpack(fmt, raw)
    if not all(map(math.isfinite, vals)):
        raise BadInput("non-finite logprob in CHNKFUL1 row")
    return vals


def load_exk(path):
    try:
        data = open(path, "rb").read()
    except OSError as e:
        raise BadInput(f"cannot read {path}: {e.strerror}")
    if data[:8] != MAGIC_EXK or len(data) < 12:
        raise BadInput(f"{path} is not a CHNKEXK1 exact comparison file")
    (n,) = struct.unpack_from("<I", data, 8)
    try:
        head = json.loads(data[12 : 12 + n])
        count = head["rows"]
    except (ValueError, KeyError) as e:
        raise BadInput(f"{path}: damaged CHNKEXK1 header ({e})")
    off = 12 + n
    if count == 0 or len(data) != off + count * EXK_ROW.size:
        raise BadInput(f"{path}: expected {count} rows, file size does not match")
    by_width = {}
    for i in range(count):
        (
            text,
            width,
            ref_width,
            pos,
            target,
            top1_match,
            ref_nll,
            test_nll,
            exact_kl,
            top256_kl,
            max_ld,
            max_lpd,
        ) = EXK_ROW.unpack_from(data, off + i * EXK_ROW.size)
        for v in (ref_nll, test_nll, exact_kl, top256_kl, max_ld, max_lpd):
            if not math.isfinite(v):
                raise BadInput(f"{path}: non-finite value in CHNKEXK1 row {i}")
        by_width.setdefault(width, []).append(
            (
                (text, pos),
                ref_width,
                (exact_kl, float(top1_match), test_nll - ref_nll, ref_nll, test_nll, top256_kl, max_ld, max_lpd),
            )
        )
    return head, by_width


def row_stats_dps(ref, test):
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
    return (kl, float(ids_p[0] == ids_q[0]), nll_q - nll_p, nll_p, nll_q, rest_p)


def row_stats_ful(lp_p, lse_p, nll_p, top1_p, lp_q, lse_q, nll_q, top1_q, top_k=256):
    if np is not None:
        lp_p64 = np.asarray(lp_p, dtype=np.float64)
        lp_q64 = np.asarray(lp_q, dtype=np.float64)
        # Renormalize in FP64 so FP16 quantization of stored logprobs never yields negative KL.
        mp = float(np.max(lp_p64))
        mq = float(np.max(lp_q64))
        lp_p64 = lp_p64 - (mp + math.log(float(np.sum(np.exp(lp_p64 - mp)))))
        lp_q64 = lp_q64 - (mq + math.log(float(np.sum(np.exp(lp_q64 - mq)))))
        p = np.exp(lp_p64)
        exact_kl = max(0.0, float(np.sum(p * (lp_p64 - lp_q64))))
        max_lpd = float(np.max(np.abs(lp_q64 - lp_p64)))
        max_ld = float(np.max(np.abs((lp_q64 + lse_q) - (lp_p64 + lse_p))))
        k = min(top_k, lp_p64.shape[0])
        idx_p = np.argpartition(lp_p64, -k)[-k:]
        idx_q = np.argpartition(lp_q64, -k)[-k:]
        set_q = set(idx_q.tolist())
        common = [int(i) for i in idx_p.tolist() if int(i) in set_q]
        if common:
            c_idx = np.array(common, dtype=np.int64)
            kl_t256 = float(np.sum(p[c_idx] * (lp_p64[c_idx] - lp_q64[c_idx])))
            rest_p = max(0.0, 1.0 - float(np.sum(p[c_idx])))
            rest_q = max(0.0, 1.0 - float(np.sum(np.exp(lp_q64[c_idx]))))
        else:
            kl_t256, rest_p, rest_q = 0.0, 1.0, 1.0
        if rest_p > 0.0:
            kl_t256 += rest_p * math.log(rest_p / max(rest_q, 1e-30))
        return (exact_kl, float(top1_p == top1_q), nll_q - nll_p, nll_p, nll_q, kl_t256, max_ld, max_lpd)

    mp = max(lp_p)
    mq = max(lp_q)
    np_norm = mp + math.log(sum(math.exp(a - mp) for a in lp_p))
    nq_norm = mq + math.log(sum(math.exp(b - mq) for b in lp_q))
    lp_p = [a - np_norm for a in lp_p]
    lp_q = [b - nq_norm for b in lp_q]
    exact_kl = 0.0
    max_ld = 0.0
    max_lpd = 0.0
    for a, b in zip(lp_p, lp_q):
        exact_kl += math.exp(a) * (a - b)
        lpd = abs(b - a)
        ld = abs((b + lse_q) - (a + lse_p))
        if lpd > max_lpd:
            max_lpd = lpd
        if ld > max_ld:
            max_ld = ld
    exact_kl = max(0.0, exact_kl)
    V = len(lp_p)
    k = min(top_k, V)
    top_p = sorted(range(V), key=lambda i: (-lp_p[i], i))[:k]
    top_q = set(sorted(range(V), key=lambda i: (-lp_q[i], i))[:k])
    kl_t256 = 0.0
    mass_p = 0.0
    mass_q = 0.0
    for i in top_p:
        if i in top_q:
            pi = math.exp(lp_p[i])
            kl_t256 += pi * (lp_p[i] - lp_q[i])
            mass_p += pi
            mass_q += math.exp(lp_q[i])
    rest_p = max(0.0, 1.0 - mass_p)
    rest_q = max(0.0, 1.0 - mass_q)
    if rest_p > 0.0:
        kl_t256 += rest_p * math.log(rest_p / max(rest_q, 1e-30))
    return (exact_kl, float(top1_p == top1_q), nll_q - nll_p, nll_p, nll_q, kl_t256, max_ld, max_lpd)


def mean(xs):
    return sum(xs) / len(xs)


def intervals(keys, stats, block, reps, seed):
    """95% block-bootstrap interval for (KL, top-1, dNLL)."""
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


def safe_ppl(mean_nll):
    return math.exp(min(mean_nll, 700.0))


def report_width(width, ref_width, keys, stats, texts_meta, args, exact_mode):
    """Prints metrics + Perplexity for one width and returns verdict string."""
    kl = mean([s[0] for s in stats])
    top1 = mean([s[1] for s in stats])
    dnll = mean([s[2] for s in stats])
    ref_nll = mean([s[3] for s in stats])
    test_nll = mean([s[4] for s in stats])
    ref_ppl = safe_ppl(ref_nll)
    test_ppl = safe_ppl(test_nll)
    dppl = test_ppl - ref_ppl

    ci_kl, ci_top1, ci_dnll = intervals(keys, stats, args.block, args.reps, args.seed)
    checks = [
        (ci_kl[0] - args.max_kl, ci_kl[1] - args.max_kl),
        (args.min_top1 - ci_top1[1], args.min_top1 - ci_top1[0]),
        (ci_dnll[0] - args.max_dnll, ci_dnll[1] - args.max_dnll),
    ]
    verdict = (
        "FAIL"
        if any(good > 0 for good, _ in checks)
        else "PASS"
        if all(bad <= 0 for _, bad in checks)
        else "INCONCLUSIVE"
    )
    mode_tag = "EXACT FULL-VOCAB" if exact_mode else "TOP-256 LOWER BOUND"
    print(f"\nT={width} vs ref T={ref_width} [{mode_tag}]: {verdict}  ({len(keys)} rows)")
    if exact_mode:
        t256_kl = mean([s[5] for s in stats])
        mean_ld = mean([s[6] for s in stats])
        worst_ld = max(s[6] for s in stats)
        worst_lpd = max(s[7] for s in stats)
        print(
            f"  KL     {kl:.5f}  [{ci_kl[0]:.5f}, {ci_kl[1]:.5f}]  limit {args.max_kl}"
            f"  (top256 {t256_kl:.5f}, tail {kl - t256_kl:+.5f})"
        )
    else:
        rest = mean([s[5] for s in stats])
        print(
            f"  KL     {kl:.5f}  [{ci_kl[0]:.5f}, {ci_kl[1]:.5f}]  limit {args.max_kl}"
            f"  (rest {rest:.4f})"
        )
    print(f"  top-1  {top1:.4f}  [{ci_top1[0]:.4f}, {ci_top1[1]:.4f}]  limit {args.min_top1}")
    print(f"  dNLL  {dnll:+.5f}  [{ci_dnll[0]:+.5f}, {ci_dnll[1]:+.5f}]  limit {args.max_dnll}")
    print(
        f"  PPL    test {test_ppl:.4f}  ref {ref_ppl:.4f}  dPPL {dppl:+.4f}"
        f"  ratio {math.exp(dnll):.5f}x  [{math.exp(ci_dnll[0]):.5f}x, {math.exp(ci_dnll[1]):.5f}x]"
    )
    if exact_mode:
        print(
            f"  logit  max_diff mean {mean_ld:.5f}  worst {worst_ld:.5f}"
            f"  worst_logprob_diff {worst_lpd:.5f}"
        )

    groups = [
        (x["name"], [s for k, s in zip(keys, stats) if k[0] == i])
        for i, x in enumerate(texts_meta)
    ]
    groups += [
        ("position < 2048", [s for k, s in zip(keys, stats) if k[1] < 2048]),
        ("position >= 2048", [s for k, s in zip(keys, stats) if k[1] >= 2048]),
    ]
    for name, g in groups:
        if g:
            g_ppl_t = safe_ppl(mean([s[4] for s in g]))
            g_ppl_r = safe_ppl(mean([s[3] for s in g]))
            print(
                f"    {name:<22} n={len(g):<6} KL {mean([s[0] for s in g]):.5f}"
                f"  top-1 {mean([s[1] for s in g]):.4f}"
                f"  dNLL {mean([s[2] for s in g]):+.5f}"
                f"  PPL {g_ppl_t:.3f} (ref {g_ppl_r:.3f})"
            )
    return verdict


def run_compare(args):
    m0 = read_magic(args.ref)

    # Mode 3: single-file CHNKEXK1 exact comparison report.
    if m0 == MAGIC_EXK:
        if args.test is not None:
            raise BadInput("pass a single CHNKEXK1 report file (not two files)")
        head, by_width = load_exk(args.ref)
        if bool(head.get("perturb")) != args.expect_fail:
            raise BadInput("use --expect-fail with a --perturb run, and only with one")
        print(f"ref  {head.get('ref_command', '')}  (dtype={head.get('ref_dtype', '?')}, tp={head.get('ref_tp_size', 1)})")
        for w, paths in head.get("ref_paths", {}).items():
            print(f"     T={w}: " + " ".join(f"{k}={v}" for k, v in paths.items() if v))
        print(f"test {head.get('test_command', '')}  (tp={head.get('test_tp_size', 1)})")
        for w, paths in head.get("test_paths", {}).items():
            print(f"     T={w}: " + " ".join(f"{k}={v}" for k, v in paths.items() if v))
        verdicts = []
        for width in sorted(by_width):
            recs = sorted(by_width[width], key=lambda x: x[0])
            keys = [r[0] for r in recs]
            ref_width = recs[0][1]
            stats = [r[2] for r in recs]
            verdicts.append(report_width(width, ref_width, keys, stats, head["texts"], args, exact_mode=True))
        return finalize(verdicts, args.expect_fail)

    if args.test is None:
        raise BadInput("two files (ref and test) are required for CHNKDPS1 / CHNKFUL1 comparison")
    m1 = read_magic(args.test)
    if m0 != m1:
        raise BadInput(f"format mismatch: {args.ref} ({m0!r}) vs {args.test} ({m1!r})")

    # Mode 1: legacy CHNKDPS1 vs CHNKDPS1.
    if m0 == MAGIC_DPS:
        ref_head, ref = load_dps(args.ref)
        test_head, test = load_dps(args.test)
        for key in ("top", "vocab", "prefill", "texts"):
            if ref_head[key] != test_head[key]:
                raise BadInput(f"the files were scored with different {key}")
        if ref_head["perturb"]:
            raise BadInput("the reference is a known-bad control run")
        if bool(test_head["perturb"]) != args.expect_fail:
            raise BadInput("use --expect-fail with a --perturb run, and only with one")
        for label, head in (("ref ", ref_head), ("test", test_head)):
            print(f"{label} {head['command']}")
            for width, paths in head["paths"].items():
                print(f"     T={width}: " + " ".join(f"{k}={v}" for k, v in paths.items() if v))

        verdicts = []
        for width in sorted(test):
            ref_width = args.ref_width or width
            if ref_width not in ref:
                raise BadInput(f"the reference has no rows at width {ref_width}")
            r, t = ref[ref_width], test[width]
            if r.keys() != t.keys():
                raise BadInput(f"width {width}: the files cover different positions")
            keys = sorted(t)
            if any(r[k][0] != t[k][0] for k in keys):
                raise BadInput(f"width {width}: forced tokens differ")
            if ref_head["paths"].get(str(ref_width)) == test_head["paths"].get(str(width)):
                print(f"note: T={width} dispatched to the same kernel families in both runs")
            stats = [row_stats_dps(r[k], t[k]) for k in keys]
            verdicts.append(
                report_width(width, ref_width, keys, stats, ref_head["texts"], args, exact_mode=False)
            )
        return finalize(verdicts, args.expect_fail)

    # Mode 2: streaming full-vocab CHNKFUL1 vs CHNKFUL1.
    if m0 == MAGIC_FUL:
        f_ref, ref_head, ref_idx = open_ful_index(args.ref)
        f_test, test_head, test_idx = open_ful_index(args.test)
        try:
            for key in ("vocab", "prefill", "texts"):
                if ref_head[key] != test_head[key]:
                    raise BadInput(f"the files were scored with different {key}")
            if ref_head.get("perturb"):
                raise BadInput("the reference is a known-bad control run")
            if bool(test_head.get("perturb")) != args.expect_fail:
                raise BadInput("use --expect-fail with a --perturb run, and only with one")
            for label, head in (("ref ", ref_head), ("test", test_head)):
                print(f"{label} {head.get('command', '')}  (dtype={head['dtype']}, tp={head.get('tp_size', 1)})")
                for width, paths in head.get("paths", {}).items():
                    print(f"     T={width}: " + " ".join(f"{k}={v}" for k, v in paths.items() if v))

            vocab = ref_head["vocab"]
            verdicts = []
            for width in sorted(test_idx):
                if args.ref_width:
                    ref_width = args.ref_width
                elif width in ref_idx:
                    ref_width = width
                elif len(ref_idx) == 1:
                    ref_width = next(iter(ref_idx))
                else:
                    raise BadInput(f"the reference has no rows at width {width}")
                if ref_width not in ref_idx:
                    raise BadInput(f"the reference has no rows at width {ref_width}")
                r_map, t_map = ref_idx[ref_width], test_idx[width]
                if r_map.keys() != t_map.keys():
                    raise BadInput(f"width {width}: the files cover different positions")
                keys = sorted(t_map)
                stats = []
                for k in keys:
                    r_off, r_tgt, r_top1, r_nll, r_lse, _ = r_map[k]
                    t_off, t_tgt, t_top1, t_nll, t_lse, _ = t_map[k]
                    if r_tgt != t_tgt:
                        raise BadInput(f"width {width}: forced tokens differ at {k}")
                    lp_p = read_ful_logprobs(f_ref, r_off, vocab, ref_head["dtype"])
                    lp_q = read_ful_logprobs(f_test, t_off, vocab, test_head["dtype"])
                    stats.append(row_stats_ful(lp_p, r_lse, r_nll, r_top1, lp_q, t_lse, t_nll, t_top1))
                verdicts.append(
                    report_width(width, ref_width, keys, stats, ref_head["texts"], args, exact_mode=True)
                )
            return finalize(verdicts, args.expect_fail)
        finally:
            f_ref.close()
            f_test.close()

    raise BadInput(f"{args.ref}: unrecognized magic {m0!r}")


def finalize(verdicts, expect_fail):
    result = (
        "FAIL"
        if "FAIL" in verdicts
        else "INCONCLUSIVE"
        if "INCONCLUSIVE" in verdicts
        else "PASS"
    )
    if expect_fail:
        caught = result == "FAIL"
        print(f"\ncontrol {'caught' if caught else 'NOT caught: the gate cannot be trusted'}")
        return 0 if caught else 1
    print(f"\n{result}")
    return {"PASS": 0, "FAIL": 1, "INCONCLUSIVE": 3}[result]


def _write_synthetic_dps(path, rows_data, top=8, vocab=64, prefill=4, perturb="", cmd="syn"):
    head = {
        "rows": len(rows_data),
        "top": top,
        "vocab": vocab,
        "prefill": prefill,
        "perturb": perturb,
        "command": cmd,
        "paths": {"1": {"dense_bf16": 100}},
        "env": [],
        "texts": [{"name": "syn.txt", "tokens": list(range(prefill + len(rows_data) + 1))}],
    }
    js = json.dumps(head).encode()
    with open(path, "wb") as f:
        f.write(MAGIC_DPS)
        f.write(struct.pack("<I", len(js)))
        f.write(js)
        for text, width, pos, target, nll, tail, ids, lps in rows_data:
            f.write(ROW_HEAD.pack(text, width, pos, target, nll, tail))
            f.write(struct.pack(f"<{top}i", *ids))
            f.write(struct.pack(f"<{top}f", *lps))


def _write_synthetic_ful(path, logits_rows, dtype="fp32", prefill=4, perturb="", cmd="syn_ful"):
    vocab = len(logits_rows[0][4])
    head = {
        "rows": len(logits_rows),
        "vocab": vocab,
        "dtype": dtype,
        "prefill": prefill,
        "tp_size": 1,
        "perturb": perturb,
        "command": cmd,
        "env": [],
        "texts": [{"name": "syn.txt", "tokens": list(range(prefill + len(logits_rows) + 1))}],
    }
    js = json.dumps(head).encode()
    with open(path, "wb") as f:
        f.write(MAGIC_FUL)
        f.write(struct.pack("<I", len(js)))
        f.write(js)
        for text, width, pos, target, logits in logits_rows:
            mx = max(logits)
            top1 = max(range(vocab), key=lambda i: (logits[i], -i))
            lse = mx + math.log(sum(math.exp(v - mx) for v in logits))
            lps = [v - lse for v in logits]
            nll = lse - logits[target]
            f.write(FULL_ROW_HEAD.pack(text, width, pos, target, top1, nll, lse, mx))
            fmt = f"<{vocab}{'e' if dtype == 'fp16' else 'f'}"
            f.write(struct.pack(fmt, *lps))
        pjs = json.dumps({"1": {"dense_bf16": 100}}).encode()
        f.write(pjs)
        f.write(struct.pack("<I", len(pjs)))
        f.write(MAGIC_END)


def _write_synthetic_exk(path, rows_data, prefill=4, perturb=""):
    head = {
        "rows": len(rows_data),
        "vocab": 262144,
        "prefill": prefill,
        "ref_dtype": "fp32",
        "ref_tp_size": 1,
        "ref_command": "ref",
        "ref_paths": {"1": {"dense_bf16": 100}},
        "test_tp_size": 2,
        "test_command": "test",
        "test_paths": {"1": {"dense_mxfp8": 100}},
        "perturb": perturb,
        "env": [],
        "texts": [{"name": "syn.txt", "tokens": list(range(prefill + len(rows_data) + 1))}],
    }
    js = json.dumps(head).encode()
    with open(path, "wb") as f:
        f.write(MAGIC_EXK)
        f.write(struct.pack("<I", len(js)))
        f.write(js)
        for rec in rows_data:
            f.write(EXK_ROW.pack(*rec))


def self_test():
    """Verify CHNKDPS1, CHNKFUL1 (fp32/fp16 + tail-divergence catch), CHNKEXK1, PPL & --expect-fail."""
    def make_args(ref, test=None, expect_fail=False, max_kl=0.007, min_top1=0.97, max_dnll=0.01):
        return argparse.Namespace(
            ref=ref,
            test=test,
            ref_width=None,
            max_kl=max_kl,
            min_top1=min_top1,
            max_dnll=max_dnll,
            block=4,
            reps=200,
            seed=1,
            expect_fail=expect_fail,
        )

    with tempfile.TemporaryDirectory() as td:
        # 1. CHNKDPS1 PASS + known-bad control FAIL + --expect-fail catch + BadInput.
        ref_dps = os.path.join(td, "ref.dps")
        ok_dps = os.path.join(td, "ok.dps")
        bad_dps = os.path.join(td, "bad.dps")
        ids = list(range(8))
        lps_ref = [math.log(0.5), math.log(0.2), math.log(0.1), math.log(0.05),
                   math.log(0.04), math.log(0.03), math.log(0.02), math.log(0.01)]
        tail = math.log(0.05)
        lps_bad = [math.log(0.05), math.log(0.55), math.log(0.1), math.log(0.05),
                   math.log(0.04), math.log(0.03), math.log(0.02), math.log(0.01)]
        rows_ref = [(0, 1, 4 + i, 0, -lps_ref[0], tail, ids, lps_ref) for i in range(100)]
        rows_bad = [(0, 1, 4 + i, 0, -lps_bad[0], tail, [1, 0, 2, 3, 4, 5, 6, 7],
                     [lps_bad[1], lps_bad[0], *lps_bad[2:]]) for i in range(100)]
        _write_synthetic_dps(ref_dps, rows_ref)
        _write_synthetic_dps(ok_dps, rows_ref)
        _write_synthetic_dps(bad_dps, rows_bad, perturb="gdp-scale:1.2")

        assert run_compare(make_args(ref_dps, ok_dps)) == 0, "CHNKDPS1 identical must PASS"
        assert run_compare(make_args(ref_dps, bad_dps, expect_fail=True)) == 0, "CHNKDPS1 control must be caught"
        # Unperturbed file with --expect-fail must raise BadInput (exit 2).
        try:
            run_compare(make_args(ref_dps, ok_dps, expect_fail=True))
            raise AssertionError("expected BadInput when --expect-fail used on non-perturb file")
        except BadInput:
            pass

        # 2. CHNKFUL1 (fp32 & fp16): exact KL matches analytic value AND catches tail-only divergence
        #    outside top-256 that top-256 lower-bound completely misses!
        V = 512
        # Top-256 tokens hold 0.80 mass identically in both ref and test.
        # Tail tokens 256..511 hold 0.20 mass: ref puts it on 256..383, test puts it on 384..511!
        # Top-256 intersection + merged tail sees rest_p == rest_q == 0.20 -> top256_kl == 0.00000!
        # Exact full-vocab KL sees the disjoint tail shift -> exact_kl >> 0.007 -> FAIL caught!
        base_logits_ref = [-20.0] * V
        base_logits_test = [-20.0] * V
        for i in range(256):
            # p_i = 0.80 / 256 (with slight ordering so top-1 is token 0)
            lv = math.log(0.80 / 256.0) + (0.05 if i == 0 else 0.0)
            base_logits_ref[i] = lv
            base_logits_test[i] = lv
        for i in range(256, 384):
            base_logits_ref[i] = math.log(0.20 / 128.0)
            base_logits_test[i] = math.log(1e-6 / 128.0)
        for i in range(384, 512):
            base_logits_ref[i] = math.log(1e-6 / 128.0)
            base_logits_test[i] = math.log(0.20 / 128.0)

        ful_ref_32 = os.path.join(td, "ref32.ful")
        ful_ok_32 = os.path.join(td, "ok32.ful")
        ful_tail_bad = os.path.join(td, "tailbad.ful")
        ful_ref_16 = os.path.join(td, "ref16.ful")
        ful_ok_16 = os.path.join(td, "ok16.ful")
        ful_rows_ref = [(0, 1, 4 + i, 0, base_logits_ref) for i in range(100)]
        ful_rows_bad = [(0, 1, 4 + i, 0, base_logits_test) for i in range(100)]
        _write_synthetic_ful(ful_ref_32, ful_rows_ref, dtype="fp32")
        _write_synthetic_ful(ful_ok_32, ful_rows_ref, dtype="fp32")
        _write_synthetic_ful(ful_tail_bad, ful_rows_bad, dtype="fp32", perturb="expert-zero:0")
        _write_synthetic_ful(ful_ref_16, ful_rows_ref, dtype="fp16")
        _write_synthetic_ful(ful_ok_16, ful_rows_ref, dtype="fp16")

        assert run_compare(make_args(ful_ref_32, ful_ok_32)) == 0, "CHNKFUL1 fp32 identical must PASS"
        assert run_compare(make_args(ful_ref_16, ful_ok_16)) == 0, "CHNKFUL1 fp16 identical must PASS"
        # Verify exact KL vs top-256 lower-bound KL directly on the tail-divergent distribution.
        mx_r = max(base_logits_ref)
        lse_r = mx_r + math.log(sum(math.exp(v - mx_r) for v in base_logits_ref))
        lp_r = [v - lse_r for v in base_logits_ref]
        mx_t = max(base_logits_test)
        lse_t = mx_t + math.log(sum(math.exp(v - mx_t) for v in base_logits_test))
        lp_t = [v - lse_t for v in base_logits_test]
        if np is not None:
            st = row_stats_ful(np.array(lp_r), lse_r, lse_r - base_logits_ref[0], 0,
                               np.array(lp_t), lse_t, lse_t - base_logits_test[0], 0, top_k=256)
        else:
            st = row_stats_ful(lp_r, lse_r, lse_r - base_logits_ref[0], 0,
                               lp_t, lse_t, lse_t - base_logits_test[0], 0, top_k=256)
        exact_kl_val, top1_val, _, ref_nll_val, test_nll_val, t256_kl_val, max_ld_val, _ = st
        assert abs(t256_kl_val) < 1e-6, f"expected top256_kl ~ 0 on tail-only shift, got {t256_kl_val}"
        assert exact_kl_val > 2.0, f"expected exact full-vocab KL > 2.0 on tail shift, got {exact_kl_val}"
        assert top1_val == 1.0 and max_ld_val > 10.0
        assert abs(safe_ppl(ref_nll_val) - math.exp(ref_nll_val)) < 1e-9
        assert run_compare(make_args(ful_ref_32, ful_tail_bad, expect_fail=True)) == 0, (
            "CHNKFUL1 must catch tail-only divergence under --expect-fail"
        )

        # 3. CHNKEXK1 report mode: PASS, INCONCLUSIVE, and --expect-fail control!
        exk_ok = os.path.join(td, "ok.exk")
        exk_inc = os.path.join(td, "inc.exk")
        exk_bad = os.path.join(td, "bad.exk")
        _write_synthetic_exk(
            exk_ok, [(0, 1, 1, 4 + i, 0, 1, 0.90, 0.901, 0.001, 0.0009, 0.02, 0.015) for i in range(100)]
        )
        # Half rows at KL=0.002, half at KL=0.012 -> mean=0.007 straddles max_kl=0.007 -> INCONCLUSIVE (3)
        _write_synthetic_exk(
            exk_inc,
            [(0, 1, 1, 4 + i, 0, 1, 0.90, 0.90, 0.002 if i < 50 else 0.012, 0.001, 0.05, 0.04)
             for i in range(100)],
        )
        _write_synthetic_exk(
            exk_bad,
            [(0, 1, 1, 4 + i, 0, 0, 0.90, 1.40, 0.25, 0.20, 3.5, 2.8) for i in range(100)],
            perturb="gdp-scale:1.2",
        )
        assert run_compare(make_args(exk_ok)) == 0, "CHNKEXK1 ok must PASS"
        assert run_compare(make_args(exk_inc)) == 3, "CHNKEXK1 straddling limit must be INCONCLUSIVE"
        assert run_compare(make_args(exk_bad, expect_fail=True)) == 0, "CHNKEXK1 control must be caught"

    print("\n[PASS] compare_decode_score.py --self-test (CHNKDPS1, CHNKFUL1 fp32/fp16 + tail divergence catch, CHNKEXK1, Perplexity, --expect-fail, INCONCLUSIVE)")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ref", nargs="?", help="reference CHNKDPS1/CHNKFUL1 file, or single CHNKEXK1 report")
    ap.add_argument("test", nargs="?", help="test CHNKDPS1/CHNKFUL1 file")
    ap.add_argument("--ref-width", type=int, help="compare every test width with this reference width")
    ap.add_argument("--max-kl", type=float, default=0.007)
    ap.add_argument("--min-top1", type=float, default=0.97)
    ap.add_argument("--max-dnll", type=float, default=0.01, help="nats per token, one-sided")
    ap.add_argument("--block", type=int, default=128)
    ap.add_argument("--reps", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--expect-fail", action="store_true", help="known-bad control: succeed only on FAIL")
    ap.add_argument("--self-test", action="store_true", help="run built-in verification suite and exit")
    a = ap.parse_args()

    if a.self_test:
        return self_test()
    if a.ref is None:
        raise BadInput("ref file is required (or pass --self-test)")
    return run_compare(a)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except BadInput as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(2)
