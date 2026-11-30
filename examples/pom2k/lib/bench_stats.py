#!/usr/bin/env python3
"""Timing statistics of the pom2k differential benchmarks.

The harnesses print every timed sample as
    SAMPLES_MS variant=<old|new|cuda|hip> <ms> <ms> ...
This script turns those into descriptive statistics and pairwise comparisons.

  bench_stats.py kernel --raw RAW_LOG --kernel K --target T --size S --out-dir DIR
      One kernel (called by lib/run_diff_kernel.sh). Writes DIR/stats.csv,
      DIR/comparisons.csv and DIR/samples.csv and prints a text report.

  bench_stats.py summary --out-prefix P KERNEL_RESULT_DIR...
      All kernels of one run (called by run_all_benchmarks.sh). Concatenates
      the per-kernel CSVs into P_stats.csv, P_comparisons.csv and
      P_samples.csv and prints a report with the aggregates over all kernels.

Per variant: number of samples, total (sum of all samples), arithmetic mean,
sample standard deviation (n-1), standard error of the mean, 95% confidence
interval of the mean (Student t), coefficient of variation, min, quartiles
(linear interpolation), median, max, interquartile range and the number of
Tukey outliers (outside [Q1 - 1.5 IQR, Q3 + 1.5 IQR]).

Per comparison "A_vs_B" (speedup of A over B = time of B / time of A, > 1
means A is faster): speedup of the medians with a 95% bootstrap confidence
interval, speedup of the means and difference of the means.

Only the standard library is used.
"""

import argparse
import csv
import math
import pathlib
import random
import re
import statistics
import sys

VARIANT_COLS = ["kernel", "target", "size", "status", "variant", "n", "total_ms",
                "mean_ms", "std_ms", "sem_ms", "ci95_low_ms", "ci95_high_ms",
                "cv_pct", "min_ms", "q1_ms", "median_ms", "q3_ms", "max_ms",
                "iqr_ms", "outliers"]
COMPARISON_COLS = ["kernel", "target", "size", "status", "comparison", "faster",
                   "baseline", "speedup_median", "speedup_median_ci95_low",
                   "speedup_median_ci95_high", "speedup_mean", "mean_diff_ms"]
SAMPLE_COLS = ["kernel", "target", "size", "status", "variant", "sample", "ms"]
ALPHA = 0.05
BOOTSTRAP_RESAMPLES = 2000


# --- distributions ---------------------------------------------------------

def _betacf(a, b, x):
    """Continued fraction of the regularized incomplete beta (modified Lentz)."""
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-14:
            break
    return h


def betainc(a, b, x):
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbeta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    front = math.exp(lbeta + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def t_sf2(t, df):
    """Two-sided p-value P(|T| >= |t|) of Student's t with df degrees of freedom."""
    return betainc(df / 2.0, 0.5, df / (df + t * t))


def t_ppf(q, df):
    """Quantile of Student's t (bisection on the CDF)."""
    lo, hi = 0.0, 1e4
    target = 2.0 * (1.0 - q)  # two-sided tail mass for q > 0.5
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if t_sf2(mid, df) > target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# --- statistics ------------------------------------------------------------

def quartiles(xs):
    if len(xs) < 2:
        return xs[0], xs[0], xs[0]
    return tuple(statistics.quantiles(xs, n=4, method="inclusive"))


def describe(xs):
    n = len(xs)
    mean = statistics.fmean(xs)
    q1, med, q3 = quartiles(xs)
    iqr = q3 - q1
    d = {"n": n, "total_ms": math.fsum(xs), "mean_ms": mean, "min_ms": min(xs),
         "q1_ms": q1, "median_ms": med, "q3_ms": q3, "max_ms": max(xs),
         "iqr_ms": iqr,
         "outliers": sum(1 for x in xs if x < q1 - 1.5 * iqr or x > q3 + 1.5 * iqr)}
    if n >= 2:
        std = statistics.stdev(xs)
        sem = std / math.sqrt(n)
        half = t_ppf(1.0 - ALPHA / 2.0, n - 1) * sem
        d.update(std_ms=std, sem_ms=sem, ci95_low_ms=mean - half,
                 ci95_high_ms=mean + half,
                 cv_pct=100.0 * std / mean if mean > 0 else None)
    else:
        d.update(std_ms=None, sem_ms=None, ci95_low_ms=None, ci95_high_ms=None,
                 cv_pct=None)
    return d


def ratio(a, b):
    return a / b if b else None


def compare(fast, base, seed):
    """Comparison of variant `fast` against `base` (samples in ms)."""
    mf, mb = statistics.fmean(fast), statistics.fmean(base)
    medf, medb = statistics.median(fast), statistics.median(base)
    r = {"speedup_median": ratio(medb, medf), "speedup_mean": ratio(mb, mf),
         "mean_diff_ms": mb - mf, "speedup_median_ci95_low": None,
         "speedup_median_ci95_high": None}
    nf, nb = len(fast), len(base)
    if nf >= 2 and nb >= 2:
        rng = random.Random(seed)
        boot = []
        for _ in range(BOOTSTRAP_RESAMPLES):
            sf = statistics.median(rng.choices(fast, k=nf))
            sb = statistics.median(rng.choices(base, k=nb))
            if sf > 0:
                boot.append(sb / sf)
        if boot:
            boot.sort()
            r["speedup_median_ci95_low"] = boot[int(ALPHA / 2 * (len(boot) - 1))]
            r["speedup_median_ci95_high"] = boot[int((1 - ALPHA / 2) * (len(boot) - 1))]
    return r


# --- I/O -------------------------------------------------------------------

def fmt(x):
    if x is None:
        return ""
    return f"{x:.9g}" if isinstance(x, float) else str(x)


def write_csv(path, cols, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for row in rows:
            w.writerow([fmt(row.get(c)) for c in cols])


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def num(s):
    return float(s) if s not in (None, "") else None


def parse_raw(path):
    samples, status = {}, ""
    for line in pathlib.Path(path).read_text(errors="replace").splitlines():
        if line.startswith("SAMPLES_MS "):
            parts = line.split()
            m = re.fullmatch(r"variant=(\w+)", parts[1])
            if m:
                samples[m.group(1)] = [float(x) for x in parts[2:]]
        elif line.startswith("SUMMARY "):
            m = re.search(r" status=(\S+)", line)
            status = m.group(1) if m else status
    return samples, status


def comparison_pairs(variants):
    """(fast, base) pairs: new vs old, and new/old vs the native reference."""
    refs = [v for v in variants if v not in ("old", "new")]
    pairs = [("new", "old")] if "new" in variants and "old" in variants else []
    for ref in refs:
        pairs += [(v, ref) for v in ("new", "old") if v in variants]
    return pairs


def g(x, w=10, d=3):
    return f"{x:>{w}.{d}f}" if x is not None else f"{'-':>{w}}"


def variant_table(rows, with_kernel):
    head = (f"{'kernel':<34} " if with_kernel else "") + \
        f"{'variant':<8} {'n':>4} {'total_ms':>11} {'mean_ms':>10} {'std_ms':>10} " \
        f"{'cv_%':>7} {'ci95_low':>10} {'ci95_high':>10} {'min_ms':>10} {'q1_ms':>10} " \
        f"{'median_ms':>10} {'q3_ms':>10} {'max_ms':>10} {'outl':>4}"
    out = [head]
    for r in rows:
        out.append((f"{r['kernel']:<34} " if with_kernel else "") +
                   f"{r['variant']:<8} {int(r['n']):>4} {g(r['total_ms'], 11)} "
                   f"{g(r['mean_ms'])} {g(r['std_ms'])} {g(r['cv_pct'], 7, 2)} "
                   f"{g(r['ci95_low_ms'])} {g(r['ci95_high_ms'])} {g(r['min_ms'])} "
                   f"{g(r['q1_ms'])} {g(r['median_ms'])} {g(r['q3_ms'])} "
                   f"{g(r['max_ms'])} {int(r['outliers']):>4}")
    return out


def comparison_table(rows, with_kernel):
    head = (f"{'kernel':<34} " if with_kernel else "") + \
        f"{'comparison':<12} {'spdup_med':>9} {'ci95_low':>8} {'ci95_high':>9} " \
        f"{'spdup_mean':>10} {'diff_ms':>10}"
    out = [head]
    for r in rows:
        out.append((f"{r['kernel']:<34} " if with_kernel else "") +
                   f"{r['comparison']:<12} {g(r['speedup_median'], 9)} "
                   f"{g(r['speedup_median_ci95_low'], 8)} {g(r['speedup_median_ci95_high'], 9)} "
                   f"{g(r['speedup_mean'], 10)} {g(r['mean_diff_ms'])}")
    return out


LEGEND = [
    "Notes: total = sum of all samples; std = sample standard deviation (n-1);",
    "cv_% = std / mean; ci95 = 95% Student-t confidence interval of the mean;",
    "outl = Tukey outliers (outside Q1 - 1.5 IQR .. Q3 + 1.5 IQR).",
    "A_vs_B: speedup of A over B = time(B) / time(A), > 1 means A is faster;",
    "spdup_med ci95 = percentile bootstrap (%d resamples); diff_ms = mean(B) - mean(A)." % BOOTSTRAP_RESAMPLES,
]


def as_numbers(rows, cols):
    for r in rows:
        for c in cols:
            if c not in ("kernel", "target", "size", "status", "variant",
                         "comparison", "faster", "baseline"):
                r[c] = num(r.get(c))
    return rows


# --- commands --------------------------------------------------------------

def cmd_kernel(a):
    samples, status = parse_raw(a.raw)
    out = pathlib.Path(a.out_dir)
    if not samples:
        print("no SAMPLES_MS lines in the harness output (regenerate the harness)",
              file=sys.stderr)
        return 1
    common = {"kernel": a.kernel, "target": a.target, "size": a.size, "status": status}
    vrows, crows, srows = [], [], []
    for v, xs in samples.items():
        vrows.append({**common, "variant": v, **describe(xs)})
        srows += [{**common, "variant": v, "sample": i, "ms": x} for i, x in enumerate(xs)]
    for i, (fast, base) in enumerate(comparison_pairs(list(samples))):
        crows.append({**common, "comparison": f"{fast}_vs_{base}", "faster": fast,
                      "baseline": base,
                      **compare(samples[fast], samples[base], seed=i)})
    write_csv(out / "stats.csv", VARIANT_COLS, vrows)
    write_csv(out / "comparisons.csv", COMPARISON_COLS, crows)
    write_csv(out / "samples.csv", SAMPLE_COLS, srows)
    print("Timing statistics (ms)")
    print("\n".join(variant_table(vrows, False)))
    print()
    print("\n".join(comparison_table(crows, False)))
    print()
    print("\n".join(LEGEND))
    return 0


def geomean(xs):
    xs = [x for x in xs if x and x > 0]
    return math.exp(statistics.fmean(math.log(x) for x in xs)) if xs else None


def cmd_summary(a):
    vrows, crows, srows = [], [], []
    for d in map(pathlib.Path, a.dirs):
        if not (d / "stats.csv").is_file():
            continue
        vrows += read_csv(d / "stats.csv")
        crows += read_csv(d / "comparisons.csv")
        srows += read_csv(d / "samples.csv")
    write_csv(f"{a.out_prefix}_stats.csv", VARIANT_COLS, vrows)
    write_csv(f"{a.out_prefix}_comparisons.csv", COMPARISON_COLS, crows)
    write_csv(f"{a.out_prefix}_samples.csv", SAMPLE_COLS, srows)
    as_numbers(vrows, VARIANT_COLS)
    as_numbers(crows, COMPARISON_COLS)

    print("Timing statistics per kernel (ms)")
    print("\n".join(variant_table(vrows, True)))
    print()
    print("\n".join(comparison_table(crows, True)))
    print()

    # Aggregates over the kernels that passed and have every variant.
    variants = list(dict.fromkeys(r["variant"] for r in vrows))
    by_kernel = {}
    for r in vrows:
        by_kernel.setdefault(r["kernel"], {})[r["variant"]] = r
    passed = [k for k, vs in by_kernel.items()
              if all(r["status"] == "PASS" for r in vs.values()) and set(vs) == set(variants)]
    print(f"Aggregates over the {len(passed)} kernels with status PASS "
          f"(of {len(by_kernel)} timed)")
    print(f"{'variant':<8} {'sum_total_ms':>14} {'sum_mean_ms':>12} {'sum_median_ms':>14} "
          f"{'mean_cv_%':>10} {'max_cv_%':>9}")
    sums = {}
    for v in variants:
        rs = [by_kernel[k][v] for k in passed]
        sums[v] = math.fsum(r["mean_ms"] for r in rs)
        cvs = [r["cv_pct"] for r in rs if r["cv_pct"] is not None]
        print(f"{v:<8} {g(math.fsum(r['total_ms'] for r in rs), 14)} {g(sums[v], 12)} "
              f"{g(math.fsum(r['median_ms'] for r in rs), 14)} "
              f"{g(statistics.fmean(cvs) if cvs else None, 10, 2)} "
              f"{g(max(cvs) if cvs else None, 9, 2)}")
    print()
    print(f"{'comparison':<12} {'geomean_spdup':>13} {'min_spdup':>10} {'max_spdup':>10} "
          f"{'spdup_of_sums':>13} {'faster':>6} {'slower':>6} {'n.s.':>5}")
    for comp in dict.fromkeys(r["comparison"] for r in crows):
        rs = [r for r in crows if r["comparison"] == comp and r["kernel"] in passed]
        if not rs:
            continue
        sp = [r["speedup_median"] for r in rs if r["speedup_median"]]
        lo = [r["speedup_median_ci95_low"] for r in rs]
        hi = [r["speedup_median_ci95_high"] for r in rs]
        faster = sum(1 for x in lo if x is not None and x > 1)
        slower = sum(1 for x in hi if x is not None and x < 1)
        fast_v, base_v = rs[0]["faster"], rs[0]["baseline"]
        print(f"{comp:<12} {g(geomean(sp), 13)} {g(min(sp) if sp else None, 10)} "
              f"{g(max(sp) if sp else None, 10)} "
              f"{g(ratio(sums.get(base_v, 0), sums.get(fast_v, 0)), 13)} "
              f"{faster:>6} {slower:>6} {len(rs) - faster - slower:>5}")
    print()
    print("\n".join(LEGEND))
    print("sum_total_ms = sum over kernels of all samples; sum_mean_ms = expected time")
    print("of one call of every kernel; geomean/min/max_spdup over the per-kernel")
    print("median speedups; spdup_of_sums = sum_mean_ms(B) / sum_mean_ms(A);")
    print("faster/slower/n.s. = kernels whose spdup_med ci95 lies entirely above 1,")
    print("entirely below 1, or contains 1 (no significant difference).")
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    k = sub.add_parser("kernel")
    k.add_argument("--raw", required=True)
    k.add_argument("--kernel", required=True)
    k.add_argument("--target", required=True)
    k.add_argument("--size", required=True)
    k.add_argument("--out-dir", required=True)
    s = sub.add_parser("summary")
    s.add_argument("--out-prefix", required=True)
    s.add_argument("dirs", nargs="*")
    a = p.parse_args()
    return cmd_kernel(a) if a.cmd == "kernel" else cmd_summary(a)


if __name__ == "__main__":
    sys.exit(main())
