#!/usr/bin/env bash
set -euo pipefail

repo=$(cd "$(dirname "$0")/../.." && pwd)
cd "$repo"

module purge
module --ignore_cache load Python/3.11.3-GCCcore-12.3.0
module --ignore_cache load Boost/1.82.0-GCC-12.3.0
module --ignore_cache load Eigen/3.4.0-GCCcore-12.3.0
source "$repo/.venv/bin/activate"

run_root="$repo/metacognitive_experiments/equal_share_arc"
for dataset in movingai pogema; do
  if [[ -e "$run_root/$dataset/plan.json" ]]; then
    echo "Existing plan at $run_root/$dataset; submit missing tasks manually." >&2
    exit 1
  fi
done
for dataset in movingai pogema; do
  config="$repo/metacognitive_experiments/equal_share_${dataset}.json"
  run="$run_root/$dataset"
  python scripts/run_experiment.py prepare "$config" "$run"
done

# Check all input paths and task counts before submitting either array.
python - "$run_root" <<'PY'
import json
import sys
from pathlib import Path
from mapf_anytime.problem import MapfProblem

for dataset in ("movingai", "pogema"):
    plan = json.loads((Path(sys.argv[1]) / dataset / "plan.json").read_text())
    if len(plan["tasks"]) != 90 or sorted(plan["sequences"]) != ["1", "2", "3"]:
        raise ValueError(f"Unexpected task or repetition count for {dataset}")
    for sequence in plan["sequences"].values():
        if len(sequence) != 300:
            raise ValueError(f"Expected 300 instances for {dataset}")
        for manifest in sequence:
            problem = MapfProblem.from_manifest(manifest)
            for path in (problem.map_path, problem.scenario_path):
                if not path.is_file():
                    raise FileNotFoundError(path)
PY

for dataset in movingai pogema; do
  run="$run_root/$dataset"
  job=$(sbatch --parsable --array=0-89 \
    --job-name="equal-share-$dataset" scripts/slurm/experiment.slurm "$run")
  echo "$dataset: $job"
done

echo "After both arrays complete, aggregate each run with scripts/run_experiment.py aggregate."
