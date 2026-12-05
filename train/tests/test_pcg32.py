import pytest
from slop_train.pcg32 import PCG32


def test_choice_weighted_respects_zero_weights():
    """PCG32(1); call choice_weighted([0.0, 1.0, 0.0]) 200 times; every result must be 1."""
    rng = PCG32(1)
    results = [rng.choice_weighted([0.0, 1.0, 0.0]) for _ in range(200)]
    assert all(r == 1 for r in results), f"Expected all 1s, got {set(results)}"


def test_choice_weighted_distribution():
    """PCG32(2); 10000 draws of choice_weighted([1.0, 3.0]); fraction of index 1 must be between 0.72 and 0.78."""
    rng = PCG32(2)
    results = [rng.choice_weighted([1.0, 3.0]) for _ in range(10000)]
    fraction_1 = results.count(1) / len(results)
    assert 0.72 <= fraction_1 <= 0.78, f"Fraction of index 1 is {fraction_1}, expected between 0.72 and 0.78"


def test_randint_bounds_and_coverage():
    """PCG32(3); 1000 draws of randint(5); all in range(5) and all 5 values appear."""
    rng = PCG32(3)
    results = [rng.randint(5) for _ in range(1000)]
    assert all(0 <= r < 5 for r in results), f"Found value outside [0, 5): {results}"
    assert set(results) == {0, 1, 2, 3, 4}, f"Not all values appeared: {set(results)}"


def test_randint_rejects_non_positive():
    """pytest.raises(ValueError) for randint(0)."""
    rng = PCG32(4)
    with pytest.raises(ValueError):
        rng.randint(0)


def test_random_in_unit_interval():
    """PCG32(4); 1000 draws of random(); all satisfy 0.0 <= x < 1.0."""
    rng = PCG32(4)
    results = [rng.random() for _ in range(1000)]
    assert all(0.0 <= r < 1.0 for r in results), f"Found value outside [0, 1): {results}"
