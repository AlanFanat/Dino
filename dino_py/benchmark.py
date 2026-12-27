"""Headless reproducible benchmark for DinoGame NEAT (no pygame window)."""

from __future__ import annotations

import argparse
import csv
import math
import random
import statistics
import struct
import sys
import time
from pathlib import Path

# Support running both as `python dino_py/benchmark.py` and `python -m dino_py.benchmark`
if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dino_py import state
from dino_py.bird import Bird
from dino_py.obstacle import Obstacle
from dino_py.population import Population

CSV_COLUMNS = [
    "mode",
    "seed",
    "gen",
    "best_score",
    "median_score",
    "mean_score",
    "species_count",
    "avg_active_genes",
    "avg_hidden_nodes",
    "elapsed_sec",
    "in0_pct",
    "in1_pct",
    "in2_pct",
    "in3_pct",
    "in4_pct",
    "in5_pct",
    "in6_pct",
    "bias_pct",
    "death_cactus",
    "death_low_bird",
    "death_mid_bird",
    "death_high_bird",
    "death_timeout",
]


class _SpriteSize:
    """Minimal stand-in exposing pygame.Surface width/height getters."""

    def __init__(self, width: int, height: int) -> None:
        self._w = width
        self._h = height

    def get_width(self) -> int:
        return self._w

    def get_height(self) -> int:
        return self._h


def _read_png_size(path: Path) -> tuple[int, int]:
    """Read (width, height) directly from a PNG IHDR chunk."""
    with path.open("rb") as f:
        header = f.read(24)
    if len(header) < 24 or header[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"Not a valid PNG file: {path}")
    width, height = struct.unpack(">II", header[16:24])
    return width, height


def _init_headless_sprites() -> None:
    run_w, run_h = _read_png_size(state.DATA_DIR / "dinorun0000.png")
    duck_w, duck_h = _read_png_size(state.DATA_DIR / "dinoduck0000.png")
    state.dino_run1 = _SpriteSize(run_w, run_h)
    state.dino_duck = _SpriteSize(duck_w, duck_h)


def _reset_obstacles() -> None:
    state.random_addition_history = []
    state.obstacle_history = []
    state.obstacles = []
    state.birds = []
    state.obstacle_timer = 0
    state.random_addition = 0
    state.ground_counter = 0
    state.speed = 10.0


def _add_obstacle() -> None:
    """Exact mirror of main.add_obstacle() (unchanged game rules)."""
    assert state.pop is not None
    lifespan = state.pop.population_life
    if lifespan > 1000 and random.random() < 0.15:
        temp_int = math.floor(random.random() * 3)
        state.birds.append(Bird(temp_int))
    else:
        temp_int = math.floor(random.random() * 3)
        state.obstacles.append(Obstacle(temp_int))
        temp_int += 3

    state.obstacle_history.append(temp_int)
    state.random_addition = math.floor(random.random() * 50)
    state.random_addition_history.append(state.random_addition)
    state.obstacle_timer = 0


def _move_obstacles() -> None:
    for obs in state.obstacles:
        obs.move(state.speed)
    state.obstacles = [obs for obs in state.obstacles if obs.pos_x >= -state.player_xpos]

    for bird in state.birds:
        bird.move(state.speed)
    state.birds = [bird for bird in state.birds if bird.pos_x >= -state.player_xpos]


def _step_world() -> None:
    state.obstacle_timer += 1
    state.speed += 0.002
    if state.obstacle_timer > state.minimum_time_between_obstacles + state.random_addition:
        _add_obstacle()
    _move_obstacles()


def _collect_gen_row(
    mode: str, seed: int, gen: int, pop: Population, elapsed_sec: float
) -> dict[str, object]:
    scores = [p.score for p in pop.pop]
    n = len(pop.pop)
    active_genes = [sum(1 for g in p.brain.genes if g.enabled) for p in pop.pop]
    base_nodes = pop.pop[0].genome_inputs + pop.pop[0].genome_outputs + 1
    hidden_nodes = [len(p.brain.nodes) - base_nodes for p in pop.pop]

    input_indices = [0, 1, 2, 3, 4, 5, 6, 10]
    input_pcts: dict[int, float] = {}
    for node_no in input_indices:
        count = sum(
            1
            for p in pop.pop
            if any(g.enabled and g.from_node.number == node_no for g in p.brain.genes)
        )
        input_pcts[node_no] = round(100.0 * count / n, 2)

    death_counts = {
        "cactus": 0,
        "low_bird": 0,
        "mid_bird": 0,
        "high_bird": 0,
        "timeout": 0,
    }
    for p in pop.pop:
        if p.death_cause in death_counts:
            death_counts[p.death_cause] += 1
        elif not p.dead:
            death_counts["timeout"] += 1

    return {
        "mode": mode,
        "seed": seed,
        "gen": gen,
        "best_score": max(scores),
        "median_score": round(statistics.median(scores), 2),
        "mean_score": round(statistics.mean(scores), 2),
        "species_count": len(pop.species),
        "avg_active_genes": round(statistics.mean(active_genes), 2),
        "avg_hidden_nodes": round(statistics.mean(hidden_nodes), 2),
        "elapsed_sec": round(elapsed_sec, 3),
        "in0_pct": input_pcts[0],
        "in1_pct": input_pcts[1],
        "in2_pct": input_pcts[2],
        "in3_pct": input_pcts[3],
        "in4_pct": input_pcts[4],
        "in5_pct": input_pcts[5],
        "in6_pct": input_pcts[6],
        "bias_pct": input_pcts[10],
        "death_cactus": death_counts["cactus"],
        "death_low_bird": death_counts["low_bird"],
        "death_mid_bird": death_counts["mid_bird"],
        "death_high_bird": death_counts["high_bird"],
        "death_timeout": death_counts["timeout"],
    }


def _print_milestone_summary(rows: list[dict[str, object]], mode: str) -> None:
    targets = (333, 500, 1000)
    by_seed: dict[int, list[dict[str, object]]] = {}
    for row in rows:
        seed = int(row["seed"])  # type: ignore[arg-type]
        by_seed.setdefault(seed, []).append(row)

    print(f"\n=== Milestone summary ({mode}) ===")
    print(f"{'seed':>6} | {'best>=333':>9} {'best>=500':>9} {'best>=1000':>10} | {'med>=333':>8} {'med>=500':>8} {'med>=1000':>9} | {'max_best':>8}")
    print("-" * 82)
    for seed in sorted(by_seed):
        srows = sorted(by_seed[seed], key=lambda r: int(r["gen"]))  # type: ignore[arg-type]
        best_hits = []
        med_hits = []
        for t in targets:
            bgen = next((str(r["gen"]) for r in srows if float(r["best_score"]) >= t), "-")  # type: ignore[arg-type]
            mgen = next((str(r["gen"]) for r in srows if float(r["median_score"]) >= t), "-")  # type: ignore[arg-type]
            best_hits.append(bgen)
            med_hits.append(mgen)
        max_best = max(int(r["best_score"]) for r in srows)  # type: ignore[arg-type]
        print(
            f"{seed:>6} | {best_hits[0]:>9} {best_hits[1]:>9} {best_hits[2]:>10} | "
            f"{med_hits[0]:>8} {med_hits[1]:>8} {med_hits[2]:>9} | {max_best:>8}"
        )


def run_benchmark(
    mode: str,
    seeds: list[int],
    gens: int,
    pop_size: int,
    max_life: int,
    output_path: Path,
) -> list[dict[str, object]]:
    state.set_mode(mode)
    state.quiet_evolution = True
    state.show_nothing = True
    state.width = 1400
    state.height = 720
    _init_headless_sprites()

    all_rows: list[dict[str, object]] = []
    output_path.parent.mkdir(parents=True, exist_ok=True)

    for seed in seeds:
        random.seed(seed)
        state.next_connection_no = 1000
        _reset_obstacles()
        state.pop = Population(pop_size)

        t_seed_start = time.perf_counter()
        for gen in range(gens):
            t_gen_start = time.perf_counter()
            while not state.pop.done() and state.pop.population_life < max_life:
                _step_world()
                state.pop.update_alive(None)
            elapsed = time.perf_counter() - t_gen_start

            # Record pre-selection stats for this generation (after natural_selection() resets pop)
            # We run speciate/species count after logging via a temporary measure after selection?
            # Actually species count of current gen is updated inside natural_selection(), so record
            # species_count right after natural_selection() completes while keeping scores from this gen.
            row = _collect_gen_row(mode, seed, gen, state.pop, elapsed)
            state.pop.natural_selection()
            row["species_count"] = len(state.pop.species)
            all_rows.append(row)
            _reset_obstacles()

        seed_elapsed = time.perf_counter() - t_seed_start
        best_overall = max(int(r["best_score"]) for r in all_rows if r["seed"] == seed)  # type: ignore[arg-type]
        print(
            f"[{mode}] seed={seed} done in {seed_elapsed:.1f}s "
            f"(gens={gens}, best_overall={best_overall})"
        )

    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(all_rows)

    print(f"Saved {len(all_rows)} rows to {output_path}")
    _print_milestone_summary(all_rows, mode)
    return all_rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Headless NEAT DinoGame benchmark")
    parser.add_argument(
        "--mode",
        choices=sorted(state.MODE_PRESETS),
        default="baseline",
        help="Experiment preset to run",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[1, 2, 3, 4, 5],
        help="Random seeds to evaluate (default: 1 2 3 4 5)",
    )
    parser.add_argument(
        "--gens",
        type=int,
        default=30,
        help="Number of generations per seed (default: 30)",
    )
    parser.add_argument(
        "--pop-size",
        type=int,
        default=200,
        help="Population size per generation (default: 200)",
    )
    parser.add_argument(
        "--max-life",
        type=int,
        default=4500,
        help="Safety cap in frames per generation (4500 frames = score 1500)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output CSV path (default: results/<mode>.csv)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    out = args.output if args.output is not None else state.PROJECT_ROOT / "results" / f"{args.mode}.csv"
    run_benchmark(
        mode=args.mode,
        seeds=args.seeds,
        gens=args.gens,
        pop_size=args.pop_size,
        max_life=args.max_life,
        output_path=out,
    )
