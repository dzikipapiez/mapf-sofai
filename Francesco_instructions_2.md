# Francesco experiment 2 — MovingAI, fixed SUO

Run META (neighbourhood 4), S1 Equal-Share and S1-Only (40 s) on Oxford HTC.
All use the same 20 s Scatter cap within the S1 timeout. Use the archived
August META models as supplied. No training or POGEMA runs are needed.

## 1. Download and transfer from your machine

Use a fresh directory. Replace USERNAME and PROJECT_DIR with your HTC login
and absolute project path. Install Git, curl, zstd, shasum and rsync locally.

```bash
git clone --branch movingai-suo20-v1 https://github.com/dzikipapiez/mapf-sofai.git mapf-suo20
cd mapf-suo20
git rev-parse HEAD > experiment-commit.txt
mkdir -p release_assets
(
  set -eo pipefail
  cd release_assets
  url=https://github.com/dzikipapiez/mapf-sofai/releases/download/data-v1
  for file in experiment_instances.tar.zst movingai_meta_fixed_pretrained.tar.zst movingai_meta_fixed_pretrained.tar.zst.sha256; do
    curl -fL --retry 3 -o "$file" "$url/$file"
  done
  shasum -a 256 -c movingai_meta_fixed_pretrained.tar.zst.sha256
  echo '204726d35b27a65b10761d4d74366edad88cd3535e2bf960b0d7b4d3da00af2b  experiment_instances.tar.zst' | shasum -a 256 -c -
  zstd -dc experiment_instances.tar.zst | tar -xf - -C ..
  zstd -dc movingai_meta_fixed_pretrained.tar.zst | tar -xf -
) && rsync -av --exclude='.git/' --exclude='*.tar.zst' --exclude='datasets/pogema/' \
  ./ USERNAME@htc-login.arc.ox.ac.uk:PROJECT_DIR/mapf-suo20/
```

## 2. Build and launch on HTC

```bash
ssh USERNAME@htc-login.arc.ox.ac.uk
cd PROJECT_DIR/mapf-suo20
module purge
module --ignore_cache load Python/3.11.3-GCCcore-12.3.0
module --ignore_cache load Boost/1.82.0-GCC-12.3.0
module --ignore_cache load Eigen/3.4.0-GCCcore-12.3.0
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -e '.[build]' 'xgboost==3.2.0'
scripts/build_native.sh "$PWD/.venv/bin/python" && bash scripts/slurm/submit_fixed_suo.sh
squeue -u "$USER"
```

One array runs tasks 0–269 with one Cascade Lake CPU and 8 GB each.
The launcher refuses to overwrite an existing run. Keep the directory in place.

## 3. Collect on HTC

After the array finishes, use the same modules and virtual environment from the
repository root. Expect 81,000 rows (3 policies × 30 budgets × 3 repetitions × 300 instances).

```bash
RUN=metacognitive_experiments/movingai_fixed_suo
python scripts/run_experiment.py aggregate "$RUN" && \
  tar -czf movingai-suo20-results.tar.gz -C "$RUN" results.csv plan.json environment.txt experiment-commit.txt
```

If aggregation reports missing or failed tasks, inspect their Slurm logs.
Resubmit only the affected indices, e.g.
`sbatch --array=12,34 scripts/slurm/experiment.slurm "$RUN"`, then collect again.
If only the initial sbatch submission failed after preparation, use indices 0-269.

## 4. Copy back from your machine

```bash
rsync -av USERNAME@htc-login.arc.ox.ac.uk:PROJECT_DIR/mapf-suo20/movingai-suo20-results.tar.gz .
```

Return **movingai-suo20-results.tar.gz** to Marcel.
