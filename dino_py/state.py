from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .bird import Bird
    from .ground import Ground
    from .obstacle import Obstacle
    from .player import Player
    from .population import Population

# Paths resolved relative to the project root (parent of dino_py/).
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"

# Experiment mode & feature flags (baseline = strict 1-to-1 with original .pde).
mode: str = "baseline"
normalize_vision: bool = False
fix_init_and_fitness: bool = False
draw_disabled_gray: bool = False
quiet_evolution: bool = False

# Optional ablation / tuning parameters (defaults match original .pde).
prob_add_connection: float = 0.08
prob_add_node: float = 0.02
initial_connections: int = 0
fitness_mode: str = "score_sq"  # "score_sq" | "score_sq_duck_bonus"

MODE_PRESETS: dict[str, dict[str, Any]] = {
    "baseline": {
        "normalize_vision": False,
        "fix_init_and_fitness": False,
        "draw_disabled_gray": False,
        "prob_add_connection": 0.08,
        "prob_add_node": 0.02,
        "initial_connections": 0,
        "fitness_mode": "score_sq",
    },
    "norm": {
        "normalize_vision": True,
        "fix_init_and_fitness": False,
        "draw_disabled_gray": True,
        "prob_add_connection": 0.08,
        "prob_add_node": 0.02,
        "initial_connections": 0,
        "fitness_mode": "score_sq",
    },
    "norm_fixes": {
        "normalize_vision": True,
        "fix_init_and_fitness": True,
        "draw_disabled_gray": True,
        "prob_add_connection": 0.08,
        "prob_add_node": 0.02,
        "initial_connections": 0,
        "fitness_mode": "score_sq",
    },
    "improved": {
        "normalize_vision": True,
        "fix_init_and_fitness": True,
        "draw_disabled_gray": True,
        "prob_add_connection": 0.08,
        "prob_add_node": 0.02,
        "initial_connections": 0,
        "fitness_mode": "score_sq",
    },
}


def set_mode(new_mode: str) -> None:
    """Apply a named experiment preset without altering game physics/rules."""
    global mode, normalize_vision, fix_init_and_fitness, draw_disabled_gray
    global prob_add_connection, prob_add_node, initial_connections, fitness_mode
    if new_mode not in MODE_PRESETS:
        raise ValueError(f"Unknown mode '{new_mode}'. Choose from: {sorted(MODE_PRESETS)}")
    cfg = MODE_PRESETS[new_mode]
    mode = new_mode
    normalize_vision = cfg["normalize_vision"]
    fix_init_and_fitness = cfg["fix_init_and_fitness"]
    draw_disabled_gray = cfg["draw_disabled_gray"]
    prob_add_connection = cfg["prob_add_connection"]
    prob_add_node = cfg["prob_add_node"]
    initial_connections = cfg["initial_connections"]
    fitness_mode = cfg["fitness_mode"]


# Global NEAT state (mirrors globals in DinoGame.pde).
next_connection_no: int = 1000
pop: Population | None = None
frame_speed: int = 60

show_best_each_gen: bool = False
up_to_gen: int = 0
gen_player_temp: Player | None = None

show_nothing: bool = False

# Screen dimensions (normal window by default).
width: int = 1400
height: int = 720

# World & physics globals.
obstacles: list[Obstacle] = []
birds: list[Bird] = []
grounds: list[Ground] = []

obstacle_timer: int = 0
minimum_time_between_obstacles: int = 60
random_addition: int = 0
ground_counter: int = 0
speed: float = 10.0

ground_height: int = 250
player_xpos: int = 150

obstacle_history: list[int] = []
random_addition_history: list[int] = []

# Loaded pygame surfaces (populated by main.load_sprites()).
dino_run1: Any = None
dino_run2: Any = None
dino_jump: Any = None
dino_duck: Any = None
dino_duck1: Any = None
small_cactus: Any = None
big_cactus: Any = None
many_small_cactus: Any = None
bird: Any = None
bird1: Any = None
