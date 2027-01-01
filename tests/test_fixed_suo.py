"""Integration checks after building LaCAM3 with scripts/build_native.sh."""
from pathlib import Path

import pytest

from mapf_anytime.problem import MapfProblem
from mapf_anytime.solvers.lacam import LaCAMConfig, run_lacam


def test_scatter_deadlines():
    manifest = (Path(__file__).resolve().parents[1] / "datasets/movingai/case_studies"
                / "maze-32-32-2__low.json")
    problem = MapfProblem.from_manifest(manifest)
    for timeout, cap, expected in [(2, 20, 2), (40, 20, 20), (2, None, 1)]:
        result = run_lacam(problem, LaCAMConfig(timeout, scatter_time_limit=cap))
        assert result.status == "success", result.error
        assert expected - 0.25 < result.scatter_allowance_seconds <= expected
        assert 0 <= result.scatter_seconds <= result.trace[0].seconds + 0.001
        assert result.scatter_deadline_reached is False


@pytest.mark.parametrize("limit", [0, -1, float("inf"), float("nan")])
def test_invalid_scatter_limit(limit):
    with pytest.raises(ValueError, match="scatter_time_limit"):
        run_lacam(None, LaCAMConfig(1, scatter_time_limit=limit))
