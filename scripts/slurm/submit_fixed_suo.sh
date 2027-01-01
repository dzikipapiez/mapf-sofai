#!/usr/bin/env bash
# Submit from a fresh checkout on HTC. The prepared plan contains absolute paths.
set -euo pipefail
cd "$(dirname "$0")/../.."
run=metacognitive_experiments/movingai_fixed_suo
if [[ -e "$run" ]]; then
    echo "Run directory exists. See Francesco_instructions_2.md for resubmission." >&2
    exit 1
fi

test -s experiment-commit.txt || { echo "Missing experiment-commit.txt from transfer" >&2; exit 1; }
module purge
module --ignore_cache load Python/3.11.3-GCCcore-12.3.0
module --ignore_cache load Boost/1.82.0-GCC-12.3.0
module --ignore_cache load Eigen/3.4.0-GCCcore-12.3.0
source .venv/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

python - "$run.json" <<'PY'
import json
import sys
from pathlib import Path
from mapf_anytime.problem import MapfProblem
from mapf_anytime.solvers.lacam import _extension
from mapf_anytime.solvers.lns import BINARY
from mapf_anytime.features import analyze

config = Path(sys.argv[1])
spec = json.loads(config.read_text())
if "scatter_time_limit" not in _extension().solve_with_trace.__doc__ or not BINARY.is_file():
    raise RuntimeError("Rebuild the native solvers before submission")
listing = config.parent / spec["instance_list"]
instances = [line.strip() for line in listing.read_text().splitlines()
             if line.strip() and not line.lstrip().startswith("#")]
if len(instances) != 300:
    raise ValueError("Expected 300 MovingAI instances")
problems = []
for line in instances:
    problem = MapfProblem.from_manifest(listing.parent / line)
    problems.append(problem)
    for path in (problem.map_path, problem.scenario_path):
        if not path.is_file():
            raise FileNotFoundError(path)
analyze(min(problems, key=lambda p: p.agents))
PY

python scripts/run_experiment.py prepare "$run.json" "$run"
python - "$run/plan.json" <<'PY'
import json
import sys
from pathlib import Path

plan = json.loads(Path(sys.argv[1]).read_text())
expected = {(name, budget, rep)
            for name in ("learnable_fixed", "lacam_equal_share", "lacam_naive")
            for budget in [*range(200, 2001, 200), *range(2500, 12001, 500)]
            for rep in (1, 2, 3)}
actual = {(t["metacognitive_module"], t["parameters"]["budget"], t["repetition"])
          for t in plan["tasks"]}
if (actual != expected or len(plan["tasks"]) != 270
        or plan["config"]["scatter_time_limit"] != 20):
    raise ValueError("Unexpected experiment plan")
PY
python -m pip freeze > "$run/environment.txt"
cp experiment-commit.txt "$run/"
sbatch --array=0-269 --job-name=movingai-suo20 scripts/slurm/experiment.slurm "$run"
