"""Generate comparison charts and summary tables from benchmark CSV files."""

from __future__ import annotations

import argparse
import csv
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_ROOT / "results"

MODE_COLORS = {
    "baseline": "#6c757d",
    "norm": "#0d6efd",
    "norm_fixes": "#198754",
    "improved": "#d63384",
    "norm_fixes_tuned": "#fd7e14",
}
FALLBACK_COLORS = ["#6f42c1", "#20c997", "#dc3545", "#0dcaf0"]


def load_csv(path: Path) -> list[dict[str, float | int | str]]:
    rows: list[dict[str, float | int | str]] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            parsed: dict[str, float | int | str] = {"mode": r["mode"]}
            for k, v in r.items():
                if k == "mode":
                    continue
                if k in ("seed", "gen", "best_score", "species_count", "death_cactus",
                         "death_low_bird", "death_mid_bird", "death_high_bird", "death_timeout"):
                    parsed[k] = int(v)
                else:
                    parsed[k] = float(v)
            rows.append(parsed)
    return rows


def color_for(mode: str, idx: int) -> str:
    return MODE_COLORS.get(mode, FALLBACK_COLORS[idx % len(FALLBACK_COLORS)])


def plot_learning_curve(by_mode: dict[str, list[dict[str, float | int | str]]], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharex=True)

    for idx, (mode, rows) in enumerate(by_mode.items()):
        color = color_for(mode, idx)
        gens = sorted({int(r["gen"]) for r in rows})
        best_med, best_min, best_max = [], [], []
        pop_med, pop_min, pop_max = [], [], []

        for g in gens:
            grows = [r for r in rows if int(r["gen"]) == g]
            bvals = [float(r["best_score"]) for r in grows]
            mvals = [float(r["median_score"]) for r in grows]
            best_med.append(statistics.median(bvals))
            best_min.append(min(bvals))
            best_max.append(max(bvals))
            pop_med.append(statistics.median(mvals))
            pop_min.append(min(mvals))
            pop_max.append(max(mvals))

        axes[0].plot(gens, best_med, label=mode, color=color, linewidth=2.2)
        axes[0].fill_between(gens, best_min, best_max, color=color, alpha=0.15)

        axes[1].plot(gens, pop_med, label=mode, color=color, linewidth=2.2)
        axes[1].fill_between(gens, pop_min, pop_max, color=color, alpha=0.15)

    for target, style in ((333, ":"), (500, "--"), (1000, "-.")):
        axes[0].axhline(target, color="#495057", linestyle=style, linewidth=1, alpha=0.6)
        axes[0].text(0.2, target + 18, f"{target}", fontsize=8, color="#495057")

    axes[0].set_title("Best score per generation (median + min-max across seeds)")
    axes[0].set_xlabel("Generation")
    axes[0].set_ylabel("Best score")
    axes[0].grid(True, alpha=0.25)
    axes[0].legend()

    axes[1].set_title("Population median score (median + min-max across seeds)")
    axes[1].set_xlabel("Generation")
    axes[1].set_ylabel("Median score")
    axes[1].grid(True, alpha=0.25)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def first_hit_gen(rows: list[dict[str, float | int | str]], metric: str, target: int) -> int | None:
    for r in sorted(rows, key=lambda x: int(x["gen"])):
        if float(r[metric]) >= target:
            return int(r["gen"])
    return None


def plot_milestones(by_mode: dict[str, list[dict[str, float | int | str]]], out_path: Path) -> None:
    targets = [333, 500, 1000]
    modes = list(by_mode.keys())
    max_gen = max(int(r["gen"]) for rows in by_mode.values() for r in rows)
    fig, ax = plt.subplots(figsize=(10, 5.5))

    x_positions = list(range(len(targets)))
    bar_width = 0.8 / max(1, len(modes))

    print("\n=== First generation reaching score targets (across seeds) ===")
    print(f"{'mode':<18} | {'target':>6} | {'reached':>7} | {'median_gen':>10} | {'per_seed'}")
    print("-" * 78)

    for m_idx, mode in enumerate(modes):
        rows = by_mode[mode]
        seeds = sorted({int(r["seed"]) for r in rows})
        color = color_for(mode, m_idx)
        heights = []
        labels = []
        for t in targets:
            hits = [first_hit_gen([r for r in rows if int(r["seed"]) == s], "best_score", t) for s in seeds]
            valid = [h for h in hits if h is not None]
            med_txt = f"{statistics.median(valid):.1f}" if valid else "-"
            per_seed = [str(h) if h is not None else "-" for h in hits]
            print(f"{mode:<18} | {t:>6} | {len(valid)}/{len(seeds):<5} | {med_txt:>10} | {', '.join(per_seed)}")
            if valid:
                heights.append(statistics.median(valid))
                labels.append(f"{statistics.median(valid):.0f}\n({len(valid)}/{len(seeds)})")
            else:
                heights.append(max_gen + 2)
                labels.append(f"n/a\n(0/{len(seeds)})")

        xs = [x + (m_idx - (len(modes) - 1) / 2) * bar_width for x in x_positions]
        bars = ax.bar(xs, heights, width=bar_width * 0.92, color=color, label=mode)
        for bar, txt in zip(bars, labels):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.5,
                txt,
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    ax.set_xticks(x_positions)
    ax.set_xticklabels([f"best >= {t}" for t in targets])
    ax.set_ylabel("Generation (lower is faster)")
    ax.set_ylim(0, max_gen + 7)
    ax.set_title("First generation reaching target best score (median across seeds)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_inputs_and_deaths(by_mode: dict[str, list[dict[str, float | int | str]]], out_path: Path) -> None:
    modes = list(by_mode.keys())
    input_cols = [
        ("in0_pct", "0: Dist"),
        ("in1_pct", "1: Height"),
        ("in2_pct", "2: Width"),
        ("in3_pct", "3: Bird Y"),
        ("in4_pct", "4: Speed"),
        ("in5_pct", "5: PosY"),
        ("in6_pct", "6: Gap"),
        ("bias_pct", "10: Bias"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.5))

    # Left: Input connectivity on final generation
    bar_width = 0.8 / max(1, len(modes))
    xs_base = list(range(len(input_cols)))
    for m_idx, mode in enumerate(modes):
        rows = by_mode[mode]
        last_gen = max(int(r["gen"]) for r in rows)
        lrows = [r for r in rows if int(r["gen"]) == last_gen]
        vals = [statistics.mean(float(r[col]) for r in lrows) for col, _ in input_cols]
        xs = [x + (m_idx - (len(modes) - 1) / 2) * bar_width for x in xs_base]
        axes[0].bar(xs, vals, width=bar_width * 0.92, color=color_for(mode, m_idx), label=mode)

    axes[0].set_xticks(xs_base)
    axes[0].set_xticklabels([lbl for _, lbl in input_cols], rotation=20, ha="right")
    axes[0].set_ylim(0, 108)
    axes[0].set_ylabel("% of population with active edge")
    axes[0].set_title("Active input connections on final generation")
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend()

    # Right: Death cause breakdown over the last 5 generations
    cause_cols = [
        ("death_cactus", "Cactus", "#6c757d"),
        ("death_low_bird", "Low bird", "#fd7e14"),
        ("death_mid_bird", "Mid bird", "#dc3545"),
        ("death_high_bird", "High bird", "#6f42c1"),
        ("death_timeout", "Survived cap", "#198754"),
    ]
    bottoms = [0.0] * len(modes)
    mx = list(range(len(modes)))
    for col, label, ccolor in cause_cols:
        shares = []
        for mode in modes:
            rows = by_mode[mode]
            last_gen = max(int(r["gen"]) for r in rows)
            recent = [r for r in rows if int(r["gen"]) >= last_gen - 4]
            total = sum(
                sum(int(r[cc]) for cc, _, _ in cause_cols)
                for r in recent
            )
            count = sum(int(r[col]) for r in recent)
            shares.append(100.0 * count / total if total > 0 else 0.0)
        axes[1].bar(mx, shares, bottom=bottoms, color=ccolor, label=label, width=0.55)
        bottoms = [b + s for b, s in zip(bottoms, shares)]

    axes[1].set_xticks(mx)
    axes[1].set_xticklabels(modes)
    axes[1].set_ylim(0, 105)
    axes[1].set_ylabel("% of individuals (last 5 generations)")
    axes[1].set_title("Outcome / death cause breakdown (last 5 gens)")
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend(loc="upper right", fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot DinoGame NEAT benchmark CSVs")
    parser.add_argument(
        "--files",
        type=Path,
        nargs="+",
        default=None,
        help="CSV files to compare (default: auto-discover results/*.csv)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=RESULTS_DIR,
        help="Directory to write PNG plots (default: results/)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.files:
        files = args.files
    else:
        preferred = ["baseline.csv", "norm.csv", "norm_fixes.csv", "improved.csv"]
        found = {p.name: p for p in sorted(RESULTS_DIR.glob("*.csv"))}
        files = [found[name] for name in preferred if name in found]
        for name, p in found.items():
            if p not in files:
                files.append(p)

    if not files:
        raise SystemExit(f"No CSV files found in {RESULTS_DIR}")

    by_mode: dict[str, list[dict[str, float | int | str]]] = {}
    for path in files:
        rows = load_csv(path)
        if not rows:
            continue
        mode = str(rows[0]["mode"])
        by_mode[mode] = rows

    args.out_dir.mkdir(parents=True, exist_ok=True)
    plot_learning_curve(by_mode, args.out_dir / "learning_curve.png")
    plot_milestones(by_mode, args.out_dir / "milestones.png")
    plot_inputs_and_deaths(by_mode, args.out_dir / "inputs_and_deaths.png")
    print(f"\nSaved charts to {args.out_dir}: learning_curve.png, milestones.png, inputs_and_deaths.png")


if __name__ == "__main__":
    main()
