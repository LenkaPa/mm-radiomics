"""Power analysis for hypotheses H1-H4 (how many patients are needed).

Run:      python scripts/power_analysis.py
Options:  python scripts/power_analysis.py --n-available 44 --power 0.8

Everything is at patient level (one row = one patient), because tests and the report are per patient.

Two kinds of tests:
  * correlation (Spearman): continuous marker, e.g. % plasma cells in bone marrow (H2),
    circulating tumour cells (H1, if numeric)
  * two groups (Mann-Whitney): yes/no marker, e.g. paraskeletal disease (H3),
    high-risk cytogenetics (H4), CTCs above a cut-off (H1)

Formulas (normal approximation, standard textbook versions):
  * correlation: Fisher z-transformation, n = ((z_a + z_b) / atanh(r))^2 + 3;
    for Spearman the variance is multiplied by (1 + r^2 / 2) (Bonett & Wright 2000)
  * two groups: N = (z_a + z_b)^2 / (d^2 * p * (1 - p)), p = share of the smaller group;
    for Mann-Whitney divided by the asymptotic relative efficiency 0.864 (worst case
    for continuous distributions; 0.955 for normal distributions)
  * several features at once: alpha is divided by the number of tested features
    (Bonferroni). This is stricter than the FDR used in the pipeline, so the numbers are conservative.
"""
import argparse
import math

from scipy.stats import norm

ARE_MANN_WHITNEY = 0.864  # asymptotic relative efficiency of Mann-Whitney vs. t-test


def z_sum(alpha, power):
    """z_(1-alpha/2) + z_power."""
    return norm.ppf(1 - alpha / 2) + norm.ppf(power)


def n_correlation(r, alpha=0.05, power=0.8, spearman=True):
    """Number of patients needed to detect a correlation of strength r (two-sided test)."""
    n = (z_sum(alpha, power) / math.atanh(abs(r))) ** 2
    if spearman:
        n *= 1 + r ** 2 / 2
    return math.ceil(n + 3)


def min_detectable_r(n, alpha=0.05, power=0.8, spearman=True):
    """Weakest correlation that can still be detected with n patients."""
    lo, hi = 0.001, 0.999
    for _ in range(60):
        mid = (lo + hi) / 2
        if n_correlation(mid, alpha, power, spearman) > n:
            lo = mid
        else:
            hi = mid
    return hi


def n_two_groups(d, p_minor, alpha=0.05, power=0.8, mann_whitney=True):
    """Total number of patients needed to detect a two-group difference (Cohen's d)."""
    n = z_sum(alpha, power) ** 2 / (d ** 2 * p_minor * (1 - p_minor))
    if mann_whitney:
        n /= ARE_MANN_WHITNEY
    return math.ceil(n)


def min_detectable_d(n, p_minor, alpha=0.05, power=0.8, mann_whitney=True):
    """Smallest group difference (Cohen's d) that can still be detected with n patients."""
    d = z_sum(alpha, power) / math.sqrt(n * p_minor * (1 - p_minor))
    if mann_whitney:
        d /= math.sqrt(ARE_MANN_WHITNEY)
    return d


# Actual at-diagnosis cohort (CT within 31 days of the start of first-line treatment):
# name: (test type, number of patients, share of the smaller group)
COHORT = {
    "H1 CTCs (%), correlation": ("corr", 35, None),
    "H2 % plasma cells (FC), correlation": ("corr", 39, None),
    "H3 paraskeletal disease yes/no": ("groups", 37, 14 / 37),
    "H4 high-risk cytogenetics yes/no": ("groups", 24, 8 / 24),
}


def d_from_r(r):
    """Convert a correlation to Cohen's d (Cohen 1988), for rough comparison only."""
    return 2 * r / math.sqrt(1 - r ** 2)


def main():
    """Print required and minimal detectable effect sizes for the planned tests."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n-available", type=int, nargs="*", default=[67, 48, 44],
                    help="available numbers of patients (all / first line / first line with %% plasma cells)")
    ap.add_argument("--power", type=float, default=0.8)
    ap.add_argument("--features", type=int, nargs="*", default=[1, 10, 30],
                    help="number of tested features (1 = one pre-selected feature)")
    args = ap.parse_args()
    pw = args.power

    print(f"Power = {pw}, alpha = 0.05 divided by the number of features\n")

    print("CORRELATION (H2, H1 as a number): required number of patients")
    scen = [(0.54, "Reinert 2021, difference entropy"),
            (0.49, "Reinert 2021, uniformity"),
            (0.50, "Rišian 2026, strongest feature vs. beta2M"),
            (0.30, "Rišian 2026, mean vs. % plasma cells"),
            (0.40, "middle")]
    print(f"{'r':>5} " + " ".join(f"{k:>4} feat." for k in args.features) + "  source")
    for r, src in scen:
        row = " ".join(f"{n_correlation(r, 0.05 / k, pw):>9}" for k in args.features)
        print(f"{r:>5.2f} {row}  {src}")

    print("\nWeakest detectable correlation for the available number of patients")
    for n in args.n_available:
        row = ", ".join(f"{k} feat.: |r| >= {min_detectable_r(n, 0.05 / k, pw):.2f}"
                        for k in args.features)
        print(f"  N = {n:>3}: {row}")

    print("\nTWO GROUPS (H3 paraskeletal, H4 cytogenetics, H1 CTCs above cut-off)")
    print("required TOTAL number of patients, Mann-Whitney")
    print(f"{'d':>5} {'small grp':>11} " + " ".join(f"{k:>4} feat." for k in args.features))
    for d in (0.8, 1.1):
        for p in (0.15, 0.25, 0.40):
            row = " ".join(f"{n_two_groups(d, p, 0.05 / k, pw):>9}" for k in args.features)
            print(f"{d:>5.1f} {p:>10.0%} {row}")
    print(f"\n(for comparison: r = 0.49 corresponds to d = {d_from_r(0.49):.2f})")

    print("\nACTUAL AT-DIAGNOSIS COHORT: smallest detectable effect")
    for name, (kind, n, p) in COHORT.items():
        if kind == "corr":
            row = ", ".join(f"{k} feat.: |r| >= {min_detectable_r(n, 0.05 / k, pw):.2f}"
                            for k in args.features)
        else:
            row = ", ".join(f"{k} feat.: d >= {min_detectable_d(n, p, 0.05 / k, pw):.2f}"
                            for k in args.features)
        extra = "" if p is None else f", smaller group {p:.0%}"
        print(f"  {name} (N = {n}{extra}): {row}")


if __name__ == "__main__":
    main()
