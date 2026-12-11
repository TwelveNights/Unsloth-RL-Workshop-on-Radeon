"""Sudoku environment and helpers for the Gemma 4 GRPO Sudoku notebook.

This is the setup the notebook needs but does not teach: the Sudoku game, the
harness that plays a strategy against it, and small helpers for printing and
logging. The parts that define the RL task (prompt, reward functions, trainer)
stay in the notebook.
"""
from dataclasses import dataclass, field
from typing import Callable, List, Optional
import copy
import json
import os
import random
import re

from unsloth import check_python_modules, create_locked_down_function, execute_with_time_limit


def _is_valid_placement(board: List[List[int]], row: int, col: int, num: int) -> bool:
    """Check if placing num at (row, col) is valid."""
    # Check row
    if num in board[row]:
        return False

    # Check column
    if num in [board[r][col] for r in range(9)]:
        return False

    # Check 3x3 box
    box_row, box_col = 3 * (row // 3), 3 * (col // 3)
    for r in range(box_row, box_row + 3):
        for c in range(box_col, box_col + 3):
            if board[r][c] == num:
                return False

    return True


def _solve_sudoku(board: List[List[int]]) -> bool:
    """Solve sudoku using backtracking (for puzzle generation)."""
    for row in range(9):
        for col in range(9):
            if board[row][col] == 0:
                for num in range(1, 10):
                    if _is_valid_placement(board, row, col, num):
                        board[row][col] = num
                        if _solve_sudoku(board):
                            return True
                        board[row][col] = 0
                return False
    return True


def _generate_complete_board(rng: random.Random) -> List[List[int]]:
    """Generate a complete valid Sudoku board."""
    board = [[0 for _ in range(9)] for _ in range(9)]

    # Fill diagonal 3x3 boxes first (they don't affect each other)
    for box in range(3):
        nums = list(range(1, 10))
        rng.shuffle(nums)
        for i in range(3):
            for j in range(3):
                board[box * 3 + i][box * 3 + j] = nums[i * 3 + j]

    # Solve the rest
    _solve_sudoku(board)
    return board


@dataclass
class SudokuGame:
    difficulty: int = 40  # Number of cells to remove (20=easy, 40=medium, 50=hard)
    seed: Optional[int] = None
    _rng: random.Random = field(init=False, repr=False)
    _board: List[List[int]] = field(init=False, repr=False)
    _solution: List[List[int]] = field(init=False, repr=False)
    _initial_board: List[List[int]] = field(init=False, repr=False)
    _moves: int = field(default=0, init=False, repr=False)
    _state: str = field(default="ongoing", init=False, repr=False)

    def __post_init__(self):
        self._rng = random.Random(self.seed)

        # Generate complete board
        complete_board = _generate_complete_board(self._rng)
        self._solution = copy.deepcopy(complete_board)

        # Remove cells to create puzzle
        self._board = copy.deepcopy(complete_board)
        cells = [(r, c) for r in range(9) for c in range(9)]
        self._rng.shuffle(cells)

        for r, c in cells[:self.difficulty]:
            self._board[r][c] = 0

        self._initial_board = copy.deepcopy(self._board)
        self._update_state()

    def board(self) -> List[List[int]]:
        """Return current board state."""
        return [row[:] for row in self._board]

    def initial_board(self) -> List[List[int]]:
        """Return initial puzzle state."""
        return [row[:] for row in self._initial_board]

    def state(self) -> str:
        """Return game state: 'ongoing', 'success', or 'failed'."""
        return self._state

    def moves(self) -> int:
        """Return number of moves made."""
        return self._moves

    def place_number(self, row: int, col: int, num: int) -> bool:
        """Place a number on the board. Returns True if valid move."""
        # Validate input
        if not (0 <= row < 9 and 0 <= col < 9):
            self._state = "failed"
            return False

        if not (1 <= num <= 9):
            self._state = "failed"
            return False

        # Can't modify initial cells
        if self._initial_board[row][col] != 0:
            self._state = "failed"
            return False
        if self._board[row][col] != 0:
            self._state = "failed"
            return False
        # Check if placement is valid
        if not _is_valid_placement(self._board, row, col, num):
            self._state = "failed"
            return False

        # Place number
        self._board[row][col] = num
        self._moves += 1
        self._update_state()
        return True

    def _update_state(self) -> None:
        """Update game state based on current board."""
        # Check if puzzle is complete
        if all(self._board[r][c] != 0 for r in range(9) for c in range(9)):
            # Verify solution is correct
            if self._board == self._solution:
                self._state = "success"
            else:
                self._state = "failed"
        else:
            self._state = "ongoing"

    def pretty(self, colors: bool = True) -> str:
        """Pretty print the Sudoku board."""
        RESET = "\x1b[0m"
        INITIAL = "\x1b[38;5;45m"   # Cyan for initial numbers
        PLACED = "\x1b[38;5;196m"    # Red for placed numbers
        EMPTY = "\x1b[38;5;239m"     # Gray for empty cells

        lines = []
        lines.append("┌───────┬───────┬───────┐")

        for row in range(9):
            row_str = "│ "
            for col in range(9):
                num = self._board[row][col]

                if colors:
                    if num == 0:
                        row_str += f"{EMPTY}.{RESET}"
                    elif self._initial_board[row][col] != 0:
                        row_str += f"{INITIAL}{num}{RESET}"
                    else:
                        row_str += f"{PLACED}{num}{RESET}"
                else:
                    row_str += str(num) if num != 0 else "."

                if col % 3 == 2:
                    row_str += " │ "
                else:
                    row_str += " "

            lines.append(row_str.rstrip())

            if row == 8:
                lines.append("└───────┴───────┴───────┘")
            elif row % 3 == 2:
                lines.append("├───────┼───────┼───────┤")

        return "\n".join(lines)


def _execute_strategy(strategy: Callable, game: SudokuGame):
    """Execute a strategy function on a Sudoku game."""
    assert callable(strategy)

    max_moves = 100
    valid_moves = 0  # Track successful moves

    while game.state() == "ongoing" and valid_moves < max_moves:
        try:
            board = game.board()
            initial = game.initial_board()
            result = strategy(board, initial)

            # Validate result format
            if not isinstance(result, (tuple, list)) or len(result) != 3:
                # Invalid format = immediate fail, but return valid moves made
                return valid_moves, "failed"

            row, col, num = result

            # Validate types
            if not all(isinstance(x, int) for x in [row, col, num]):
                return valid_moves, "failed"

            # Try to place number
            success = game.place_number(row, col, num)

            if success:
                valid_moves += 1  # Count this valid move
            else:
                # Invalid move = game fails, but return valid_moves made so far
                return valid_moves, "failed"

        except TimeoutError:
            raise
        except Exception:
            if valid_moves == 0:
                raise
            return valid_moves, "failed"

    if valid_moves >= max_moves and game.state() == "ongoing":
        return valid_moves, "failed"

    return valid_moves, game.state()


# A 2-second limit keeps the session brief; a 9x9 pure-Python solver runs in milliseconds.
@execute_with_time_limit(2)
def execute_strategy(strategy: Callable, game: SudokuGame):
    """Execute strategy with a 2-second time limit."""
    return _execute_strategy(strategy, game)


def extract_function(text):
    """Extract Python function from markdown code blocks."""
    if text.count("```") >= 2:
        first = text.find("```") + 3
        second = text.find("```", first)
        fx = text[first:second].strip()
        fx = fx.removeprefix("python\n")
        fx = fx[fx.find("def"):]
        if fx.startswith("def strategy(board, initial):"):
            return fx
    return None


_ANSI_COLOR = re.compile(r"\x1b\[[0-9;]*m")


def _visible_len(text):
    """Length of text as displayed, ignoring the color codes SudokuGame.pretty() adds."""
    return len(_ANSI_COLOR.sub("", text))


def print_side_by_side(left, right, gap = "   "):
    """Print two multi-line blocks of text side by side, to save vertical space."""
    left_lines = left.split("\n")
    right_lines = right.split("\n")
    width = max(_visible_len(line) for line in left_lines)
    for i in range(max(len(left_lines), len(right_lines))):
        l = left_lines[i] if i < len(left_lines) else ""
        r = right_lines[i] if i < len(right_lines) else ""
        print(l + " " * (width - _visible_len(l)) + gap + r)


def play_strategy(function, difficulty = 40, seed = None):
    """Sandbox a model-written strategy and play one puzzle with it.

    Returns (outcome, valid_moves, game). outcome is "success" or "failed" when the
    strategy ran; "timeout" or "exception" when running it went wrong; "no_function"
    or "compile_error" when there was nothing to run (game is None then).
    """
    if function is None:
        return "no_function", 0, None
    ok, info = check_python_modules(function)
    if "error" in info:
        return "no_function", 0, None

    try:
        strategy = create_locked_down_function(function)
    except Exception:
        return "compile_error", 0, None

    game = SudokuGame(difficulty = difficulty, seed = seed)
    try:
        valid_moves, game_state = execute_strategy(strategy, game)
    except TimeoutError:
        return "timeout", 0, game
    except Exception:
        return "exception", 0, game

    if valid_moves == difficulty:
        game_state = "success"
    return game_state, valid_moves, game


SUITE_DIFFICULTIES = (40, 45, 50)

BENCHMARK_PUZZLES = (
    (25, 100), (30, 101),  # Easy
    (35, 102), (35, 103),  # Medium
    (40, 104), (40, 105),  # Medium
    (45, 106), (45, 107),  # Hard
    (50, 108), (50, 109),  # Hard
)

GREEDY_STRATEGY_CODE = """def strategy(board, initial):
    for r in range(9):
        for c in range(9):
            if board[r][c] == 0 and initial[r][c] == 0:
                used = set(board[r]) | {board[i][c] for i in range(9)}
                br, bc = 3 * (r // 3), 3 * (c // 3)
                for i in range(br, br + 3):
                    for j in range(bc, bc + 3):
                        used.add(board[i][j])
                for n in range(1, 10):
                    if n not in used:
                        return (r, c, n)
    return (0, 0, 1)"""


def _difficulty_tier(difficulty: int) -> str:
    """Group puzzle difficulties into Easy, Medium, and Hard tiers."""
    if difficulty <= 30:
        return "Easy"
    if difficulty <= 40:
        return "Medium"
    return "Hard"


def _pick_representative(results):
    """Pick the most informative puzzle result to display alongside the strategy."""
    with_games = [r for r in results if r.get("game") is not None]
    if not with_games:
        return None
    solved = [r for r in with_games if r["outcome"] == "success"]
    if solved:
        return max(solved, key = lambda r: (r["difficulty"], r["valid_moves"]))
    return max(
        with_games,
        key = lambda r: (r["valid_moves"] / max(r["difficulty"], 1), r["valid_moves"], r["difficulty"]),
    )


def _summarize_tiers(results):
    """Aggregate solved counts and per-puzzle results by difficulty tier."""
    tiers = {}
    for tier_name in ("Easy", "Medium", "Hard"):
        tier_results = [r for r in results if _difficulty_tier(r["difficulty"]) == tier_name]
        if tier_results:
            tier_moves = sum(r["valid_moves"] for r in tier_results)
            tier_empty = sum(r["difficulty"] for r in tier_results)
            tiers[tier_name] = {
                "solved": sum(1 for r in tier_results if r["outcome"] == "success"),
                "total": len(tier_results),
                "avg_pct": (tier_moves / tier_empty * 100.0) if tier_empty else 0.0,
                "results": tier_results,
            }
    return tiers


def _compile_sandboxed_strategy(function):
    """Validate and compile a model-written strategy once. Returns (status, strategy)."""
    if function is None:
        return "no_function", None
    ok, info = check_python_modules(function)
    if "error" in info:
        return "no_function", None
    if not ok:
        return "disallowed_imports", None

    try:
        strategy = create_locked_down_function(function)
    except Exception:
        return "compile_error", None
    return "ok", strategy


def _run_puzzle_list(function, puzzles, short_circuit_timeout = True):
    """Run one sandboxed strategy across a list of (difficulty, seed) puzzles."""
    puzzles = list(puzzles)
    status, strategy = _compile_sandboxed_strategy(function)
    if status != "ok":
        outcome = "compile_error" if status == "compile_error" else "no_function"
        results = [
            {"difficulty": d, "seed": s, "outcome": outcome, "valid_moves": 0, "game": None}
            for d, s in puzzles
        ]
        return {
            "status": status,
            "results": results,
            "solved": 0,
            "total": len(puzzles),
            "total_valid_moves": 0,
            "total_empty_cells": sum(d for d, _ in puzzles),
            "avg_valid_moves": 0.0,
            "avg_pct": 0.0,
            "tiers": _summarize_tiers(results),
            "representative": None,
            "representative_game": None,
        }

    results = []
    timed_out_at = None
    consecutive_zero_timeouts = 0
    for idx, (difficulty, puzzle_seed) in enumerate(puzzles):
        if short_circuit_timeout and (
            (timed_out_at is not None and difficulty >= timed_out_at)
            or consecutive_zero_timeouts >= 2
        ):
            results.append({
                "difficulty": difficulty,
                "seed": puzzle_seed,
                "outcome": "timeout",
                "valid_moves": 0,
                "game": None,
            })
            continue

        game = SudokuGame(difficulty = difficulty, seed = puzzle_seed)
        try:
            valid_moves, game_state = execute_strategy(strategy, game)
        except TimeoutError:
            outcome, valid_moves = "timeout", 0
            if game.moves() == 0:
                consecutive_zero_timeouts += 1
                if idx == 0:
                    timed_out_at = difficulty
            else:
                consecutive_zero_timeouts = 0
            if timed_out_at is None and len(puzzles) <= 4:
                timed_out_at = difficulty
        except Exception:
            outcome, valid_moves = "exception", 0
            consecutive_zero_timeouts = 0
        else:
            consecutive_zero_timeouts = 0
            outcome = "success" if valid_moves == difficulty else game_state

        results.append({
            "difficulty": difficulty,
            "seed": puzzle_seed,
            "outcome": outcome,
            "valid_moves": valid_moves,
            "game": game,
        })

    total = len(results)
    solved = sum(1 for r in results if r["outcome"] == "success")
    total_valid_moves = sum(r["valid_moves"] for r in results)
    total_empty_cells = sum(r["difficulty"] for r in results)
    avg_valid_moves = (total_valid_moves / total) if total else 0.0
    avg_pct = (total_valid_moves / total_empty_cells * 100.0) if total_empty_cells else 0.0
    rep = _pick_representative(results)
    return {
        "status": "ok",
        "results": results,
        "solved": solved,
        "total": total,
        "total_valid_moves": total_valid_moves,
        "total_empty_cells": total_empty_cells,
        "avg_valid_moves": avg_valid_moves,
        "avg_pct": avg_pct,
        "tiers": _summarize_tiers(results),
        "representative": rep,
        "representative_game": rep["game"] if rep is not None else None,
    }


def play_suite(function, difficulties = SUITE_DIFFICULTIES, seed = None):
    """Sandbox a model-written strategy and play it across multiple difficulties.

    Uses deterministic derived seeds from `seed` so every candidate in a GRPO group
    faces the exact same puzzle suite. Returns a dict with per-puzzle `results`
    (each containing difficulty, seed, outcome, valid_moves, game) plus aggregate counts.
    """
    base_seed = random.randrange(1_000_000) if seed is None else int(seed)
    puzzles = [(int(d), base_seed * 1000 + i) for i, d in enumerate(difficulties)]
    return _run_puzzle_list(function, puzzles, short_circuit_timeout = True)


def check_rewards(solved_reward, reward_per_valid_move, no_valid_moves_reward,
                  timeout_reward, exception_reward, difficulty = None,
                  difficulties = SUITE_DIFFICULTIES, max_difficulty = None):
    """Check the scores chosen for Reward 3 before training with them.

    Defaults to `SUITE_DIFFICULTIES = (40, 45, 50)` (`max_difficulty = 50`).
    Raises ValueError with a hint when a value is missing or breaks one of the
    design rules; otherwise prints what example attempts would score.
    """
    rewards = {
        "solved_reward": solved_reward,
        "reward_per_valid_move": reward_per_valid_move,
        "no_valid_moves_reward": no_valid_moves_reward,
        "timeout_reward": timeout_reward,
        "exception_reward": exception_reward,
    }
    missing = [
        name for name, value in rewards.items()
        if not isinstance(value, (int, float)) or isinstance(value, bool)
    ]
    if missing:
        raise ValueError(f"Fill in a number for: {', '.join(missing)}")

    if difficulty is not None:
        suite_diffs = (int(difficulty),) if isinstance(difficulty, (int, float)) else tuple(int(d) for d in difficulty)
    else:
        suite_diffs = tuple(int(d) for d in difficulties)
    max_difficulty = max(suite_diffs) if max_difficulty is None else int(max_difficulty)

    problems = []
    if reward_per_valid_move <= 0:
        problems.append("reward_per_valid_move should be positive, so a strategy that makes more "
                        "legal moves scores higher.")
    best_partial = (max_difficulty - 1) * reward_per_valid_move
    if solved_reward <= best_partial:
        problems.append(f"solved_reward should beat the best failed attempt on the hardest puzzle "
                        f"({max_difficulty - 1} legal moves = {best_partial:g}); otherwise finishing "
                        "the puzzle is not worth it.")
    for name in ("no_valid_moves_reward", "timeout_reward", "exception_reward"):
        if rewards[name] >= 0:
            problems.append(f"{name} should be negative, so a strategy that never makes a legal "
                            "move ranks below one that makes at least one.")
    if problems:
        raise ValueError("Reward design needs another look:\n- " + "\n- ".join(problems))

    print(f"Reward design looks good for difficulties {suite_diffs}. Example scores:")
    examples = [("Solved every puzzle", solved_reward)]
    if len(suite_diffs) > 1:
        partial_moves = [min(20, d - 1) for d in suite_diffs[1:]]
        mixed = (solved_reward + sum(m * reward_per_valid_move for m in partial_moves)) / len(suite_diffs)
        examples.append((f"Solved 1 of {len(suite_diffs)}, partial on the rest", round(mixed, 2)))
    examples.extend([
        (f"{max_difficulty - 1} legal moves, then an illegal one", best_partial),
        ("5 legal moves, then an illegal one", 5 * reward_per_valid_move),
        ("Illegal first move", no_valid_moves_reward),
        ("Timed out", timeout_reward),
        ("Raised an exception", exception_reward),
    ])
    for label, score in examples:
        print(f"  {label:<42} {score:g}")


def greedy_baseline(puzzles = BENCHMARK_PUZZLES, verbose = True):
    """Run the naive left-to-right greedy strategy on the benchmark as a score to beat."""
    summary = _run_puzzle_list(GREEDY_STRATEGY_CODE, puzzles, short_circuit_timeout = False)
    if verbose:
        tier_text = ", ".join(
            f"{name} {info['solved']}/{info['total']}"
            for name, info in summary["tiers"].items()
        )
        print(
            f"Score to beat — naive greedy scan: "
            f"{summary['solved']}/{summary['total']} solved, "
            f"{summary['avg_pct']:.1f}% legal moves "
            f"({summary['total_valid_moves']}/{summary['total_empty_cells']}; {tier_text})"
        )
    return summary


def _score_response(response, puzzles):
    """Extract, validate, and run one model response on a puzzle list without printing."""
    puzzles = list(puzzles)
    total_empty = sum(d for d, _ in puzzles)
    function = extract_function(response)
    if function is None:
        return {
            "status": "no_function",
            "solved": 0,
            "total": len(puzzles),
            "total_valid_moves": 0,
            "total_empty_cells": total_empty,
            "avg_valid_moves": 0.0,
            "avg_pct": 0.0,
            "tiers": {},
            "results": [],
            "representative": None,
            "representative_game": None,
            "function": None,
        }

    ok, info = check_python_modules(function)
    if "error" in info or not ok:
        return {
            "status": "no_function" if "error" in info else "disallowed_imports",
            "solved": 0,
            "total": len(puzzles),
            "total_valid_moves": 0,
            "total_empty_cells": total_empty,
            "avg_valid_moves": 0.0,
            "avg_pct": 0.0,
            "tiers": {},
            "results": [],
            "representative": None,
            "representative_game": None,
            "function": function,
        }

    summary = _run_puzzle_list(function, puzzles, short_circuit_timeout = True)
    summary["function"] = function
    return summary


def _pick_attempt_representative(results):
    """Pick the hardest solved puzzle, else the first failed puzzle with a board."""
    with_games = [r for r in results if r.get("game") is not None]
    if not with_games:
        return None
    solved = [r for r in with_games if r["outcome"] == "success"]
    if solved:
        return max(solved, key = lambda r: (r["difficulty"], r["valid_moves"]))
    return with_games[0]


def evaluate_response(response, puzzles = BENCHMARK_PUZZLES):
    """Extract the strategy from a model response and benchmark it on fixed puzzles.

    Prints a tier-by-tier scoreboard and one representative puzzle side-by-side with
    the extracted code, and returns the benchmark summary dict.
    """
    summary = _score_response(response, puzzles)
    function = summary["function"]

    if summary["status"] == "no_function" and function is None:
        print("No `strategy` function found in the output (prose instead of code), nothing to play.")
        return summary

    if summary["status"] in ("no_function", "disallowed_imports"):
        print("Extracted function uses disallowed imports or has syntax errors, nothing to play.")
        print(function)
        return summary

    if summary["status"] == "compile_error":
        print("Extracted function failed to compile in the sandbox, nothing to play.")
        print(function)
        return summary

    print(f"=== {summary['total']}-Puzzle Sudoku Benchmark ===")
    print(
        f"Solved: {summary['solved']}/{summary['total']}  |  "
        f"Avg legal moves: {summary['avg_pct']:.1f}% "
        f"({summary['total_valid_moves']}/{summary['total_empty_cells']})"
    )
    tier_ranges = {"Easy": "25-30", "Medium": "35-40", "Hard": "45-50"}
    for name, info in summary["tiers"].items():
        detail = ", ".join(
            f"{r['valid_moves']}/{r['difficulty']} {'ok' if r['outcome'] == 'success' else r['outcome']}"
            for r in info["results"]
        )
        span = tier_ranges.get(name, "")
        label = f"{name} ({span})" if span else name
        print(f"  {label:<14} {info['solved']}/{info['total']} solved  [{detail}]")

    rep = summary["representative"]
    if rep is not None and rep["game"] is not None:
        print(
            f"\nRepresentative puzzle (difficulty={rep['difficulty']}, seed={rep['seed']} — "
            f"{rep['valid_moves']}/{rep['difficulty']} valid moves, {rep['outcome']}):\n"
        )
        print_side_by_side(function, rep["game"].pretty())

    return summary


def evaluate_responses(responses, puzzles = BENCHMARK_PUZZLES):
    """Score a list of model completions on fixed puzzles and print reliability metrics.

    Prints a concise per-attempt summary line, aggregate reliability metrics across all
    attempts, and the best attempt's code side-by-side with one representative puzzle
    (preferring the hardest solved puzzle, else the first failed puzzle).
    """
    puzzles = list(puzzles)
    responses = list(responses)
    n = len(responses)
    total = len(puzzles)
    greedy_solved = 1 if tuple(puzzles) == BENCHMARK_PUZZLES else greedy_baseline(puzzles, verbose = False)["solved"]
    half_threshold = (total + 1) // 2

    attempts = [_score_response(resp, puzzles) for resp in responses]

    print(f"=== {total}-Puzzle Sudoku Benchmark ({n} attempt{'s' if n != 1 else ''}) ===")
    for i, attempt in enumerate(attempts, 1):
        if attempt["status"] != "ok":
            reason = {
                "no_function": "no valid strategy function",
                "disallowed_imports": "disallowed imports",
                "compile_error": "compile error",
            }.get(attempt["status"], attempt["status"])
            print(f"  Attempt {i}: 0/{total} solved (0.0% moves) — {reason}")
        else:
            tier_text = ", ".join(
                f"{name} {info['solved']}/{info['total']}"
                for name, info in attempt["tiers"].items()
            )
            notes = []
            n_exc = sum(1 for r in attempt["results"] if r["outcome"] == "exception")
            n_to = sum(1 for r in attempt["results"] if r["outcome"] == "timeout")
            if n_exc:
                notes.append(f"{n_exc} exception{'s' if n_exc != 1 else ''}")
            if n_to:
                notes.append(f"{n_to} timeout{'s' if n_to != 1 else ''}")
            note_str = f" ({', '.join(notes)})" if notes else ""
            print(
                f"  Attempt {i}: {attempt['solved']}/{total} solved "
                f"({attempt['avg_pct']:.1f}% moves, "
                f"{attempt['total_valid_moves']}/{attempt['total_empty_cells']}) "
                f"| {tier_text}{note_str}"
            )

    solved_counts = [a["solved"] for a in attempts]
    avg_solved = (sum(solved_counts) / n) if n else 0.0
    avg_moves_pct = (sum(a["avg_pct"] for a in attempts) / n) if n else 0.0
    best_solved = max(solved_counts) if solved_counts else 0
    at_least_half = sum(1 for s in solved_counts if s >= half_threshold)
    beat_greedy = sum(1 for s in solved_counts if s > greedy_solved)

    print(
        f"Average: {avg_solved:.1f}/{total} solved ({avg_moves_pct:.1f}% moves) | "
        f"{at_least_half}/{n} attempts solved >= {half_threshold}/{total} | "
        f"{beat_greedy}/{n} beat greedy ({greedy_solved}/{total})"
    )

    best_idx = None
    best = None
    if attempts:
        best_idx = max(
            range(n),
            key = lambda i: (
                attempts[i]["solved"],
                attempts[i]["avg_pct"],
                attempts[i]["status"] == "ok",
                -i,
            ),
        )
        best = attempts[best_idx]
        rep = _pick_attempt_representative(best["results"])
        if rep is not None and rep["game"] is not None and best["function"] is not None:
            print(
                f"\nBest attempt (#{best_idx + 1}, {best['solved']}/{total} solved) — "
                f"representative puzzle (difficulty={rep['difficulty']}, seed={rep['seed']} — "
                f"{rep['valid_moves']}/{rep['difficulty']} valid moves, {rep['outcome']}):\n"
            )
            print_side_by_side(best["function"], rep["game"].pretty())
        elif best["function"] is not None:
            print(f"\nBest attempt (#{best_idx + 1}, {best['status']}):\n")
            print(best["function"])
        else:
            print("\nNo runnable `strategy` function found in any attempt.")

    return {
        "solved_counts": solved_counts,
        "avg_solved": avg_solved,
        "avg_moves_pct": avg_moves_pct,
        "best_solved": best_solved,
        "n": n,
        "total": total,
        "at_least_half": at_least_half,
        "beat_greedy": beat_greedy,
        "greedy_solved": greedy_solved,
        "best_index": best_idx,
        "best": best,
        "attempts": attempts,
    }


def play_response(response, difficulty = 30, seed = 42):
    """Extract the strategy from a model response, check it for imports, and play one puzzle."""
    function = extract_function(response)
    if function is None:
        print("No `strategy` function found in the output (prose instead of code), nothing to play.")
        return
    if not check_python_modules(function)[0]:
        print("Extracted function uses disallowed imports, nothing to play.")
        print(function)
        return

    outcome, valid_moves, game = play_strategy(function, difficulty, seed)
    print(f"\nValid moves: {valid_moves}, Final state: {outcome}\n")
    if game is None:
        print(function)
    else:
        print_side_by_side(function, game.pretty())


COMPLETIONS_LOG = "outputs/completions_log.jsonl"
_completion_index = 0


def log_completion(function, valid_moves, game_state, reward, game = None,
                   suite = None, show_board = None):
    """Append a scored completion to COMPLETIONS_LOG and print a compact summary.

    In multi-puzzle suite mode (`suite` provided), prints one compact line per
    candidate and only shows the side-by-side board when `show_board=True` (or
    every 5th completion if `show_board` is omitted).
    """
    global _completion_index
    os.makedirs(os.path.dirname(COMPLETIONS_LOG), exist_ok = True)
    record = {
        "index": _completion_index,
        "function": function,
        "valid_moves": valid_moves,
        "game_state": game_state,
        "reward": reward,
    }
    if suite is not None:
        record["solved"] = suite["solved"]
        record["total"] = suite["total"]
        record["puzzles"] = [
            {
                "difficulty": r["difficulty"],
                "seed": r["seed"],
                "outcome": r["outcome"],
                "valid_moves": r["valid_moves"],
            }
            for r in suite["results"]
        ]
    with open(COMPLETIONS_LOG, "a") as f:
        f.write(json.dumps(record) + "\n")

    if suite is not None:
        if suite["status"] != "ok":
            print(f"  [#{_completion_index:03d}] {suite['status']} | reward={reward:.2f}")
        else:
            parts = ", ".join(
                f"{r['valid_moves']}/{r['difficulty']} {'ok' if r['outcome'] == 'success' else r['outcome']}"
                for r in suite["results"]
            )
            tag = "  *best*" if show_board else ""
            print(
                f"  [#{_completion_index:03d}] solved {suite['solved']}/{suite['total']} "
                f"({parts}) | reward={reward:.2f}{tag}"
            )
            should_show = show_board if show_board is not None else (_completion_index % 5 == 0)
            rep = suite.get("representative")
            board_game = game if game is not None else (rep["game"] if rep is not None else None)
            if should_show and board_game is not None and function is not None:
                if rep is not None:
                    print(
                        f"  Best board (difficulty={rep['difficulty']}, "
                        f"{rep['valid_moves']}/{rep['difficulty']} moves, {rep['outcome']}):"
                    )
                lines = function.splitlines()
                if len(lines) > 15 and _completion_index % 5 != 0:
                    display_function = "\n".join(lines[:14]) + "\n    ..."
                else:
                    display_function = function
                print_side_by_side(display_function, board_game.pretty())
    elif game is not None and show_board is not False:
        print(f"\n Valid moves: {valid_moves}, Final state: {game_state}, Reward: {reward}")
        display_function = function if _completion_index % 5 == 0 else (
            function[:200] + "..." if len(function) > 200 else function
        )
        print_side_by_side(display_function, game.pretty())
    _completion_index += 1
