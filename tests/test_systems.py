import numpy as np
import pytest

from the_invisible.discovery.features import evaluate_monomials
from the_invisible.systems import SYSTEMS, get_system


@pytest.mark.parametrize("name", sorted(SYSTEMS))
def test_rhs_finite_and_dimension(name):
    s = get_system(name)
    x0 = s.default_initial_conditions()
    out = s.rhs(0.0, x0)
    assert out.shape == (len(s.state_names),)
    assert np.all(np.isfinite(out))


@pytest.mark.parametrize("name", sorted(SYSTEMS))
def test_rhs_matches_ground_truth(name):
    s = get_system(name)
    d = len(s.state_names)
    keys = tuple(k for k in _all_keys(d, 3))
    xi = s.ground_truth().to_dense(s.state_names, keys)
    rng = np.random.default_rng(0)
    for _ in range(5):
        x = rng.uniform(0.2, 1.5, size=d)
        pred = (evaluate_monomials(x, keys) @ xi.T).ravel()
        np.testing.assert_allclose(pred, s.rhs(0.0, x), atol=1e-10)


def _all_keys(d, degree):
    import itertools
    return [k for k in itertools.product(range(degree + 1), repeat=d) if 0 < sum(k) <= degree]


def test_sir_conserves_population():
    s = get_system("sir")
    out = s.rhs(0.0, np.array([0.7, 0.2, 0.1]))
    assert abs(out.sum()) < 1e-12


def test_unknown_system():
    with pytest.raises(ValueError):
        get_system("nope")
