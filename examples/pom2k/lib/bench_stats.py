#!/usr/bin/env python3
"""Timing statistics of the pom2k differential benchmarks.

The harnesses print every timed sample as
    SAMPLES_MS variant=<old|new|cuda|hip> <ms> <ms> ...
and lib/run_diff_kernel.sh ends its output with
    SUMMARY kernel=<k> status=<status> mismatched_arrays=<n>
This script turns those into descriptive statistics and pairwise comparisons.

  bench_stats.py kernel HARNESS_OUTPUT
      Prints the statistics of one kernel (called by lib/run_diff_kernel.sh).

  bench_stats.py summary --manifest TSV --out-txt F --out-csv F --out-samples F
                         [--target T] [--header LINE]...
      The overall summary of one run (called by run_all_benchmarks.sh). The
      manifest has one line per kernel: kernel<TAB>status<TAB>mismatched<TAB>
      output of run_diff_benchmark.sh (empty if it did not run). Writes
        --out-txt      header lines, status overview, per-variant statistics,
                       speedups and the aggregates over all kernels
        --out-csv      one row per kernel with every statistic of every
                       variant and comparison (<variant>_<stat>,
                       <A>_vs_<B>_<stat>)
        --out-samples  every timing sample (kernel, variant, sample, ms), for
                       plots

Per variant: total (sum of all samples), arithmetic mean, sample standard
deviation (n-1), standard error of the mean, 95% confidence interval of the
mean (Student t), coefficient of variation, min, quartiles (linear
interpolation), median, max, interquartile range and the number of Tukey
outliers (outside [Q1 - 1.5 IQR, Q3 + 1.5 IQR]).

Per comparison "A_vs_B" (speedup of A over B = time of B / time of A, > 1
means A is faster): speedup of the medians with a 95% percentile-bootstrap
confidence interval, speedup of the means and difference of the means.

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

VARIANT_STATS = ["total_ms", "mean_ms", "std_ms", "sem_ms", "ci95_low_ms",
                 "ci95_high_ms", "cv_pct", "min_ms", "q1_ms", "median_ms",
                 "q3_ms", "max_ms", "iqr_ms", "outliers"]
COMPARISON_STATS = ["speedup_median", "speedup_median_ci95_low",
                    "speedup_median_ci95_high", "speedup_mean", "mean_diff_ms"]
REFS = {"gpu_a100": "cuda", "gpu_v100": "cuda", "gpu_amd": "hip"}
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


# --- parsing ---------------------------------------------------------------

def parse_output(path):
    """Samples per variant and the fields of the last SUMMARY line."""
    samples, summary = {}, {}
    for line in pathlib.Path(path).read_text(errors="replace").splitlines():
        if line.startswith("SAMPLES_MS "):
            parts = line.split()
            m = re.fullmatch(r"variant=(\w+)", parts[1])
            if m:
                samples[m.group(1)] = [float(x) for x in parts[2:]]
        elif line.startswith("SUMMARY "):
            summary = dict(f.split("=", 1) for f in line.split()[1:] if "=" in f)
    return samples, summary


def comparison_pairs(variants):
    """(A, B) pairs: new vs old, and new/old vs the native reference."""
    refs = [v for v in variants if v not in ("old", "new")]
    pairs = [("new", "old")] if "new" in variants and "old" in variants else []
    for ref in refs:
        pairs += [(v, ref) for v in ("new", "old") if v in variants]
    return pairs


def analyze(samples):
    """{variant: describe()}, {(A, B): compare()}."""
    stats = {v: describe(xs) for v, xs in samples.items() if xs}
    comps = {(a, b): compare(samples[a], samples[b], seed=i)
             for i, (a, b) in enumerate(comparison_pairs(list(stats)))}
    return stats, comps


# --- formatting ------------------------------------------------------------

def g(x, w=10, d=3):
    return f"{x:>{w}.{d}f}" if x is not None else f"{'-':>{w}}"


def fmt(x):
    if x is None:
        return ""
    return f"{x:.9g}" if isinstance(x, float) else str(x)


def variant_table(rows):
    """rows: (kernel or None, variant, stats)."""
    with_kernel = any(k for k, _, _ in rows)
    out = [(f"{'kernel':<34} " if with_kernel else "") +
           f"{'variant':<8} {'n':>4} {'total_ms':>11} {'mean_ms':>10} {'std_ms':>10} "
           f"{'cv_%':>7} {'ci95_low':>10} {'ci95_high':>10} {'min_ms':>10} {'q1_ms':>10} "
           f"{'median_ms':>10} {'q3_ms':>10} {'max_ms':>10} {'outl':>4}"]
    for k, v, r in rows:
        out.append((f"{k:<34} " if with_kernel else "") +
                   f"{v:<8} {r['n']:>4} {g(r['total_ms'], 11)} "
                   f"{g(r['mean_ms'])} {g(r['std_ms'])} {g(r['cv_pct'], 7, 2)} "
                   f"{g(r['ci95_low_ms'])} {g(r['ci95_high_ms'])} {g(r['min_ms'])} "
                   f"{g(r['q1_ms'])} {g(r['median_ms'])} {g(r['q3_ms'])} "
                   f"{g(r['max_ms'])} {r['outliers']:>4}")
    return out


def comparison_table(rows):
    """rows: (kernel or None, (A, B), compare())."""
    with_kernel = any(k for k, _, _ in rows)
    out = [(f"{'kernel':<34} " if with_kernel else "") +
           f"{'comparison':<12} {'spdup_med':>9} {'ci95_low':>8} {'ci95_high':>9} "
           f"{'spdup_mean':>10} {'diff_ms':>10}"]
    for k, (a, b), r in rows:
        out.append((f"{k:<34} " if with_kernel else "") +
                   f"{a + '_vs_' + b:<12} {g(r['speedup_median'], 9)} "
                   f"{g(r['speedup_median_ci95_low'], 8)} {g(r['speedup_median_ci95_high'], 9)} "
                   f"{g(r['speedup_mean'], 10)} {g(r['mean_diff_ms'])}")
    return out


LEGEND = [
    "total = sum of all samples; std = sample standard deviation (n-1);",
    "cv_% = std / mean; ci95 = 95% Student-t confidence interval of the mean;",
    "outl = Tukey outliers (outside Q1 - 1.5 IQR .. Q3 + 1.5 IQR).",
    "A_vs_B: speedup of A over B = time(B) / time(A), > 1 means A is faster;",
    "spdup_med ci95 = percentile bootstrap (%d resamples); diff_ms = mean(B) - mean(A)."
    % BOOTSTRAP_RESAMPLES,
]


# --- commands --------------------------------------------------------------

def cmd_kernel(a):
    samples, _ = parse_output(a.output)
    if not samples:
        print("no SAMPLES_MS lines in the harness output (regenerate the harness)",
              file=sys.stderr)
        return 1
    stats, comps = analyze(samples)
    print("Timing statistics (ms)")
    print("\n".join(variant_table([(None, v, r) for v, r in stats.items()])))
    print()
    print("\n".join(comparison_table([(None, c, r) for c, r in comps.items()])))
    print()
    print("\n".join(LEGEND))
    return 0


def geomean(xs):
    xs = [x for x in xs if x and x > 0]
    return math.exp(statistics.fmean(math.log(x) for x in xs)) if xs else None


def cmd_summary(a):
    kernels = []  # (kernel, status, mismatched, samples, stats, comps)
    for line in pathlib.Path(a.manifest).read_text().splitlines():
        if not line.strip():
            continue
        k, status, mismatched, out = (line.split("\t") + ["", "", ""])[:4]
        samples, stats, comps = {}, {}, {}
        if out and pathlib.Path(out).is_file():
            samples, _ = parse_output(out)
            stats, comps = analyze(samples)
        kernels.append((k, status, mismatched, samples, stats, comps))

    variants = ["old", "new"] + ([REFS[a.target]] if a.target in REFS else [])
    for _, _, _, _, stats, _ in kernels:
        variants += [v for v in stats if v not in variants]
    pairs = comparison_pairs(variants)

    # CSV: one row per kernel.
    with open(a.out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["kernel", "status", "mismatched_arrays", "samples"] +
                   [f"{v}_{s}" for v in variants for s in VARIANT_STATS] +
                   [f"{x}_vs_{y}_{s}" for x, y in pairs for s in COMPARISON_STATS])
        for k, status, mm, samples, stats, comps in kernels:
            n = max((len(xs) for xs in samples.values()), default=None)
            w.writerow([k, status, mm, fmt(n)] +
                       [fmt(stats.get(v, {}).get(s)) for v in variants for s in VARIANT_STATS] +
                       [fmt(comps.get(p, {}).get(s)) for p in pairs for s in COMPARISON_STATS])
    with open(a.out_samples, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["kernel", "status", "variant", "sample", "ms"])
        for k, status, _, samples, _, _ in kernels:
            for v, xs in samples.items():
                w.writerows([k, status, v, i, fmt(x)] for i, x in enumerate(xs))

    out = list(a.header) + [""]
    # Overview: status and medians per kernel.
    ref_pairs = [p for p in pairs if p[0] == "new"]
    out.append("Overview (median ms per variant; speedup of the medians with 95% CI)")
    out.append(f"{'kernel':<34} {'status':<14} {'mismatched':<10} " +
               " ".join(f"{v + '_median':>12}" for v in variants) + " " +
               " ".join(f"{x + '_vs_' + y:>24}" for x, y in ref_pairs))
    for k, status, mm, _, stats, comps in kernels:
        cells = []
        for p in ref_pairs:
            c = comps.get(p)
            cells.append(f"{'-':>24}" if not c or c["speedup_median"] is None else
                         f"{c['speedup_median']:>8.3f} [{g(c['speedup_median_ci95_low'], 6)},"
                         f"{g(c['speedup_median_ci95_high'], 6)}]".rjust(24))
        out.append(f"{k:<34} {status:<14} {mm or '-':<10} " +
                   " ".join(g(stats[v]['median_ms'], 12) if v in stats else f"{'-':>12}"
                            for v in variants) + " " + " ".join(cells))
    counts = {s: sum(1 for kk in kernels if kk[1] == s) for s in ("PASS", "FAIL")}
    out.append("")
    out.append(f"PASS: {counts['PASS']}  FAIL: {counts['FAIL']}  "
               f"OTHER: {len(kernels) - counts['PASS'] - counts['FAIL']}")
    out.append("")

    out.append("Timing statistics per kernel and variant (ms)")
    out += variant_table([(k, v, st[v]) for k, _, _, _, st, _ in kernels
                          for v in variants if v in st])
    out.append("")
    out.append("Speedups")
    out += comparison_table([(k, p, cp[p]) for k, _, _, _, _, cp in kernels
                             for p in pairs if p in cp])
    out.append("")

    # Aggregates over the kernels that passed and have every variant.
    passed = [kk for kk in kernels if kk[1] == "PASS" and all(v in kk[4] for v in variants)]
    out.append(f"Aggregates over the {len(passed)} kernels with status PASS "
               f"(of {len(kernels)})")
    out.append(f"{'variant':<8} {'sum_total_ms':>14} {'sum_mean_ms':>12} {'sum_median_ms':>14} "
               f"{'mean_cv_%':>10} {'max_cv_%':>9}")
    sums = {}
    for v in variants:
        rs = [kk[4][v] for kk in passed]
        sums[v] = math.fsum(r["mean_ms"] for r in rs)
        cvs = [r["cv_pct"] for r in rs if r["cv_pct"] is not None]
        out.append(f"{v:<8} {g(math.fsum(r['total_ms'] for r in rs), 14)} {g(sums[v], 12)} "
                   f"{g(math.fsum(r['median_ms'] for r in rs), 14)} "
                   f"{g(statistics.fmean(cvs) if cvs else None, 10, 2)} "
                   f"{g(max(cvs) if cvs else None, 9, 2)}")
    out.append("")
    out.append(f"{'comparison':<12} {'geomean_spdup':>13} {'min_spdup':>10} {'max_spdup':>10} "
               f"{'spdup_of_sums':>13} {'faster':>6} {'slower':>6} {'n.s.':>5}")
    for x, y in pairs:
        rs = [kk[5][(x, y)] for kk in passed if (x, y) in kk[5]]
        if not rs:
            continue
        sp = [r["speedup_median"] for r in rs if r["speedup_median"]]
        faster = sum(1 for r in rs if (r["speedup_median_ci95_low"] or 0) > 1)
        slower = sum(1 for r in rs if (r["speedup_median_ci95_high"] or math.inf) < 1)
        out.append(f"{x + '_vs_' + y:<12} {g(geomean(sp), 13)} {g(min(sp) if sp else None, 10)} "
                   f"{g(max(sp) if sp else None, 10)} "
                   f"{g(ratio(sums.get(y, 0), sums.get(x, 0)), 13)} "
                   f"{faster:>6} {slower:>6} {len(rs) - faster - slower:>5}")
    out.append("")
    out.append("Notes:")
    out += LEGEND
    out += [
        "sum_total_ms = sum over kernels of all samples; sum_mean_ms = expected time",
        "of one call of every kernel; geomean/min/max_spdup over the per-kernel",
        "median speedups; spdup_of_sums = sum_mean_ms(B) / sum_mean_ms(A);",
        "faster/slower/n.s. = kernels whose spdup_med ci95 lies entirely above 1,",
        "entirely below 1, or contains 1 (no significant difference).",
    ]
    pathlib.Path(a.out_txt).write_text("\n".join(out) + "\n")
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    k = sub.add_parser("kernel")
    k.add_argument("output")
    s = sub.add_parser("summary")
    s.add_argument("--manifest", required=True)
    s.add_argument("--target", default="")
    s.add_argument("--header", action="append", default=[])
    s.add_argument("--out-txt", required=True)
    s.add_argument("--out-csv", required=True)
    s.add_argument("--out-samples", required=True)
    a = p.parse_args()
    return cmd_kernel(a) if a.cmd == "kernel" else cmd_summary(a)


if __name__ == "__main__":
    sys.exit(main())
