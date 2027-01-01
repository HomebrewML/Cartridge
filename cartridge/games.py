"""The 17 canonical procedural C11 Atari games."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class GameSpec:
    """Static metadata and fixed reference anchors for one C11 Atari game."""

    game_id: int
    name: str
    family: str
    minimal_actions: tuple[str, ...]
    default_lives: int
    random_score: float
    ref_score: float
    description: str


# Exact alphabetical ordering matching `enum GameId` in `csrc/atari_c.h`.
# Anchors: `random_score = 0.0`, `ref_score = 1.0` (empirically calibrated to 10M-frame pure-RGB PPO).
GAME_SPECS: tuple[GameSpec, ...] = (
    GameSpec(
        0, "amidar", "maze",
        ("NOOP", "UP", "RIGHT", "LEFT", "DOWN"), 3,
        600.4, 2100.0,
        "Perimeter-painting maze with patrolling tracers and jump stun",
    ),
    GameSpec(
        1, "asterix", "arcade",
        ("NOOP", "UP", "RIGHT", "LEFT", "DOWN"), 3,
        174.2, 14500.0,
        "8-lane collector/dodger with escalating item values",
    ),
    GameSpec(
        2, "bank_heist", "maze",
        ("NOOP", "FIRE", "UP", "RIGHT", "LEFT", "DOWN", "UPRIGHT", "UPLEFT", "DOWNRIGHT", "DOWNLEFT"), 3,
        602.3, 6600.0,
        "Wrapping town maze: rob banks, drop dynamite, manage fuel",
    ),
    GameSpec(
        3, "beam_rider", "shooter",
        ("NOOP", "FIRE", "RIGHT", "LEFT", "DOWN", "RIGHTFIRE"), 3,
        4505.9, 39000.0,
        "5-sector perspective rail shooter with torpedoes and sentinel boss",
    ),
    GameSpec(
        4, "berzerk", "maze",
        ("NOOP", "FIRE", "UP", "RIGHT", "LEFT", "DOWN", "UPRIGHT", "UPLEFT", "DOWNRIGHT", "DOWNLEFT"), 3,
        160.3, 13800.0,
        "Multi-room electrified maze shooter with robots and Evil Otto",
    ),
    GameSpec(
        5, "breakout", "arcade",
        ("NOOP", "FIRE", "RIGHT", "LEFT"), 5,
        1.2, 365.0,
        "6x18 brick wall breakout with speedups and tunneling",
    ),
    GameSpec(
        6, "centipede", "shooter",
        ("NOOP", "FIRE", "UP", "RIGHT", "LEFT", "DOWN", "UPFIRE", "RIGHTFIRE", "LEFTFIRE", "DOWNFIRE"), 3,
        886.2, 31000.0,
        "16x18 grid shooter: splitting centipede, mushrooms, spider, flea",
    ),
    GameSpec(
        7, "demon_attack", "shooter",
        ("NOOP", "FIRE", "RIGHT", "LEFT", "RIGHTFIRE", "LEFTFIRE"), 4,
        827.1, 7700.0,
        "Escalating diving and splitting alien wave shooter",
    ),
    GameSpec(
        8, "gopher", "arcade",
        ("NOOP", "FIRE", "RIGHT", "LEFT"), 3,
        329.9, 59000.0,
        "3-carrot garden defense: fill holes and whack tunneling gopher",
    ),
    GameSpec(
        9, "kangaroo", "platformer",
        ("NOOP", "FIRE", "UP", "RIGHT", "LEFT", "DOWN"), 3,
        465.6, 20000.0,
        "3-floor ladder platformer: punch monkeys, dodge apples, reach baby",
    ),
    GameSpec(
        10, "ms_pacman", "maze",
        ("NOOP", "UP", "RIGHT", "LEFT", "DOWN"), 3,
        130.2, 1550.0,
        "15x17 corridor maze with pellets, power pellets, 4-AI ghosts, warp",
    ),
    GameSpec(
        11, "pong", "arcade",
        ("NOOP", "UP", "DOWN"), 21,
        -19.4, 18.0,
        "21-point paddle tennis against tracking AI opponent",
    ),
    GameSpec(
        12, "qbert", "platformer",
        ("NOOP", "UP", "RIGHT", "LEFT", "DOWN"), 4,
        123.8, 2350.0,
        "6-row 21-cube pyramid: color flipping, Coily, balls, escape discs",
    ),
    GameSpec(
        13, "road_runner", "arcade",
        ("NOOP", "UP", "RIGHT", "LEFT", "DOWN", "FIRE"), 3,
        966.8, 48500.0,
        "4-lane highway: birdseed combos, trucks, mines, Wile E. Coyote lure",
    ),
    GameSpec(
        14, "seaquest", "shooter",
        ("NOOP", "FIRE", "UP", "RIGHT", "LEFT", "DOWN", "UPFIRE", "RIGHTFIRE", "LEFTFIRE", "DOWNFIRE"), 4,
        521.3, 4600.0,
        "Underwater shooter: rescue divers and surface before oxygen runs out",
    ),
    GameSpec(
        15, "space_invaders", "shooter",
        ("NOOP", "FIRE", "RIGHT", "LEFT", "RIGHTFIRE", "LEFTFIRE"), 3,
        364.1, 2200.0,
        "6x6 marching invaders, destructible shields, bombs, mystery UFO",
    ),
    GameSpec(
        16, "yars_revenge", "shooter",
        ("NOOP", "FIRE", "UP", "RIGHT", "LEFT", "DOWN", "UPFIRE", "RIGHTFIRE", "LEFTFIRE", "DOWNFIRE"), 4,
        4534.4, 14000.0,
        "Neutral zone, destructible barrier, Zorlon Cannon, missile, swirl",
    ),
)

GAME_LIST: tuple[str, ...] = tuple(spec.name for spec in GAME_SPECS)
GAME_BY_NAME: dict[str, GameSpec] = {spec.name: spec for spec in GAME_SPECS}


def resolve_game_id(game: str | int) -> int:
    """Resolve a game name or integer ID into its canonical `game_id` (`0..16`)."""
    if isinstance(game, bool):
        raise TypeError(f"Expected game name or int ID, got bool {game!r}")
    if isinstance(game, int):
        if 0 <= game < len(GAME_SPECS):
            return game
        raise ValueError(f"Unknown game_id={game}; expected 0..{len(GAME_SPECS) - 1}")
    key = game.strip().lower().replace("-", "_")
    if key in GAME_BY_NAME:
        return GAME_BY_NAME[key].game_id
    raise ValueError(f"Unknown game '{game}'. Available: {', '.join(GAME_LIST)}")


def normalize_score(game: str, score: float) -> float:
    """Scale raw Atari return onto anchored units (`0.0 = random`, `1.0 = ref_score`)."""
    base = game.split(":", 1)[0]
    spec = GAME_BY_NAME.get(base)
    if spec is None:
        return float(score)
    span = max(abs(spec.ref_score - spec.random_score), 1.0)
    return float((score - spec.random_score) / span)
