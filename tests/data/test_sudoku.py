"""Sudoku training data: the symmetry augmentation, the difficulty-balanced
subset and the collator that makes the givens context."""

import pytest
import torch

from dlmkit.data import SudokuCollator, balanced_subset, sudoku_symmetry
from dlmkit.data._sudoku import UNITS, symmetry_maps
from dlmkit.evaluation import generate_sudoku, is_solution
from dlmkit.methods import mdlm_method
from dlmkit.models import MDLM, MDLMConfig

SOLUTION = (
    "534678912672195348198342567859761423426853791713924856961537284287419635345286179"
)
PUZZLE = (
    "530070000600195000098000060800060003400803001700020006060000280000419005000080079"
)


def _generator(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


# --- The symmetries --------------------------------------------------------------


@pytest.mark.parametrize("seed", range(200))
def test_every_cell_map_sends_each_unit_onto_a_unit(seed: int) -> None:
    # A grid is solved when each of its 27 units (rows, columns, boxes) holds
    # the nine digits. A cell map that sends every unit onto a unit, with a
    # permutation of the digits, therefore sends every solved grid to a solved
    # grid, whatever the grid: this is the proof, checked for each drawn map.
    cells, digits = symmetry_maps(generator=_generator(seed))
    assert sorted(cells) == list(range(81))
    assert sorted(digits) == list(range(1, 10))
    units = {frozenset(unit) for unit in UNITS}
    assert {frozenset(cells[i] for i in unit) for unit in UNITS} == units


def test_the_maps_include_transposes_and_relabellings() -> None:
    transposed = 0
    for seed in range(64):
        cells, _ = symmetry_maps(generator=_generator(seed))
        row_of_first_row = {cells[c] // 9 for c in range(9)}
        transposed += len(row_of_first_row) == 9  # the first row became a column
        assert len(row_of_first_row) in (1, 9)
    # Each map transposes with probability 1/2: 64 draws give between 16 and 48
    # transposes except with probability below 1e-4.
    assert 16 <= transposed <= 48


@pytest.mark.parametrize("seed", range(100))
def test_a_symmetry_keeps_the_puzzle_and_its_solution_together(seed: int) -> None:
    puzzle, solution = sudoku_symmetry(PUZZLE, SOLUTION, generator=_generator(seed))
    assert is_solution(puzzle, solution)
    assert puzzle.count("0") == PUZZLE.count("0")


def test_a_symmetry_moves_the_givens_with_their_cells() -> None:
    cells, digits = symmetry_maps(generator=_generator(7))
    puzzle, solution = sudoku_symmetry(PUZZLE, SOLUTION, generator=_generator(7))
    for i in range(81):
        assert solution[cells[i]] == str(digits[int(SOLUTION[i]) - 1])
        assert (puzzle[cells[i]] == "0") == (PUZZLE[i] == "0")


def test_symmetries_are_drawn_from_the_generator_and_read_dots_as_blanks() -> None:
    dotted = PUZZLE.replace("0", ".")
    first = sudoku_symmetry(dotted, SOLUTION, generator=_generator(3))
    assert first == sudoku_symmetry(PUZZLE, SOLUTION, generator=_generator(3))
    assert first != sudoku_symmetry(PUZZLE, SOLUTION, generator=_generator(4))
    torch.manual_seed(0)
    state = torch.get_rng_state()
    sudoku_symmetry(PUZZLE, SOLUTION, generator=_generator(3))
    assert torch.equal(state, torch.get_rng_state())


@pytest.mark.parametrize(
    ("puzzle", "solution", "match"),
    [
        (PUZZLE[:-1], SOLUTION, "puzzle"),
        (PUZZLE, SOLUTION[:-1] + "0", "solution"),
        ("6" + PUZZLE[1:], SOLUTION, "does not solve"),
    ],
)
def test_a_malformed_pair_is_refused(puzzle: str, solution: str, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        sudoku_symmetry(puzzle, solution, generator=_generator(0))


# --- The balanced subset ---------------------------------------------------------


def _ratings() -> list[int]:
    # 40 rows in each bucket of the edges (0, 5, 20, 50): ratings 0-4, 5-19,
    # 20-49 and 50 and above.
    return (
        [i % 5 for i in range(40)]
        + [5 + i % 15 for i in range(40)]
        + [20 + i % 30 for i in range(40)]
        + [50 + i for i in range(40)]
    )


def _bucket(rating: int) -> int:
    return sum(rating >= edge for edge in (5, 20, 50))


def test_the_subset_draws_equally_from_each_bucket() -> None:
    ratings = _ratings()
    chosen = balanced_subset(ratings, 20, generator=_generator(0))
    assert len(chosen) == len(set(chosen)) == 20
    counts = [0, 0, 0, 0]
    for index in chosen:
        counts[_bucket(ratings[index])] += 1
    assert counts == [5, 5, 5, 5]
    assert chosen == balanced_subset(ratings, 20, generator=_generator(0))
    assert chosen != balanced_subset(ratings, 20, generator=_generator(1))


def test_a_small_bucket_is_topped_up_from_the_others() -> None:
    ratings = [0] * 50 + [10] * 2 + [30] * 50 + [60] * 50
    chosen = balanced_subset(ratings, 40, generator=_generator(0))
    assert len(chosen) == len(set(chosen)) == 40
    counts = [0, 0, 0, 0]
    for index in chosen:
        counts[_bucket(ratings[index])] += 1
    assert counts[1] == 2  # all of the small bucket
    assert all(count >= 10 for i, count in enumerate(counts) if i != 1)


def test_a_count_that_does_not_divide_is_topped_up() -> None:
    chosen = balanced_subset(_ratings(), 7, generator=_generator(0))
    assert len(chosen) == len(set(chosen)) == 7


def test_excluded_rows_are_never_chosen() -> None:
    ratings = _ratings()
    held_out = balanced_subset(ratings, 40, generator=_generator(0))
    chosen = balanced_subset(ratings, 100, exclude=held_out, generator=_generator(1))
    assert not set(chosen) & set(held_out)
    assert len(chosen) == 100


@pytest.mark.parametrize(
    ("ratings", "count", "options", "error", "match"),
    [
        ([0, 1, 2], 4, {}, ValueError, "only 3"),
        ([0, -1, 2], 1, {}, ValueError, "below"),
        ([0, 1, 2], 0, {}, ValueError, "count"),
        ([0, 1, 2], 1, {"edges": (0, 5, 5)}, ValueError, "increasing"),
        ([0, 1, 2], 2, {"exclude": [0, 1]}, ValueError, "only 1"),
    ],
)
def test_invalid_subsets_are_refused(
    ratings: list[int],
    count: int,
    options: dict,
    error: type[Exception],
    match: str,
) -> None:
    with pytest.raises(error, match=match):
        balanced_subset(ratings, count, generator=_generator(0), **options)


# --- The collator ----------------------------------------------------------------


def test_the_givens_are_context_and_the_blanks_targets() -> None:
    batch = SudokuCollator()([{"puzzle": PUZZLE, "solution": SOLUTION}] * 2)
    assert set(batch) == {"input_ids", "labels"}
    expected = torch.tensor([int(ch) for ch in SOLUTION])
    assert torch.equal(batch["input_ids"], expected.expand(2, 81))
    given = torch.tensor([ch != "0" for ch in PUZZLE])
    assert (batch["labels"][:, given] == -100).all()
    assert torch.equal(batch["labels"][:, ~given], batch["input_ids"][:, ~given])


def test_digit_token_ids_name_the_tokens() -> None:
    ids = list(range(20, 29))
    batch = SudokuCollator(digit_token_ids=ids)(
        [{"puzzle": PUZZLE, "solution": SOLUTION}]
    )
    assert torch.equal(
        batch["input_ids"][0], torch.tensor([19 + int(ch) for ch in SOLUTION])
    )


def test_augmented_examples_are_solved_grids_with_their_givens() -> None:
    generator = _generator(0)
    collator = SudokuCollator(symmetry_probability=1.0, generator=generator)
    puzzles, solutions = generate_sudoku(8, blanks=50, generator=_generator(1))
    examples = [
        {"puzzle": p, "solution": s} for p, s in zip(puzzles, solutions, strict=True)
    ]
    batch = collator(examples)
    changed = 0
    for row, labels, original in zip(
        batch["input_ids"], batch["labels"], solutions, strict=True
    ):
        grid = "".join(str(int(v)) for v in row)
        puzzle = "".join(
            "0" if label != -100 else ch
            for label, ch in zip(labels.tolist(), grid, strict=True)
        )
        assert is_solution(puzzle, grid)
        assert puzzle.count("0") == 50
        changed += grid != original
    assert changed == 8


def test_without_augmentation_nothing_is_drawn() -> None:
    generator = _generator(0)
    state = generator.get_state()
    SudokuCollator(generator=generator)([{"puzzle": PUZZLE, "solution": SOLUTION}])
    assert torch.equal(state, generator.get_state())


def test_the_probability_is_drawn_per_example() -> None:
    collator = SudokuCollator(symmetry_probability=0.5, generator=_generator(0))
    batch = collator([{"puzzle": PUZZLE, "solution": SOLUTION}] * 400)
    kept = sum(
        "".join(str(int(v)) for v in row) == SOLUTION for row in batch["input_ids"]
    )
    # Kept with probability 1/2 (a symmetry is the identity with probability
    # far below 1e-6): standard deviation 10, so 4.5 deviations of slack.
    assert 155 <= kept <= 245


@pytest.mark.parametrize(
    ("options", "match"),
    [
        ({"symmetry_probability": 1.5}, "symmetry_probability"),
        ({"digit_token_ids": [1, 2, 3]}, "digit_token_ids"),
    ],
)
def test_invalid_collators_are_refused(options: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        SudokuCollator(**options)


def test_a_batch_trains_a_model_on_the_blanks_only() -> None:
    config = MDLMConfig(vocab_size=11, hidden_dim=32, n_blocks=1, n_heads=2)
    model = mdlm_method(mask_token_id=10).bind(MDLM(config))
    batch = SudokuCollator()([{"puzzle": PUZZLE, "solution": SOLUTION}])
    out = model(**batch, generator=_generator(0))
    assert out.loss is not None and torch.isfinite(out.loss)
    assert int((batch["labels"] != -100).sum()) == PUZZLE.count("0")
