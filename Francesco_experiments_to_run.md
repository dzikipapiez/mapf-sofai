# Experiments to run on Oxford HTC

| Experiment | Datasets | Budgets (s) | Tasks |
| --- | --- | --- | ---: |
| S1 Equal-Share | MovingAI, POGEMA | Original 30 budgets, 200-12000 | 90 per dataset |
| META and META+NS | POGEMA | 800, 1000, 1200, 1400, 1600, 1800, 2000 | 42 |

All runs use the original 300 instances and three repetitions. HTC jobs use
one CPU, 8 GB RAM and the Cascade Lake constraint.

## 1. Download and transfer (your own machine)

Install Git, curl, zstd and rsync if needed. Replace `USERNAME` and
`PROJECT_DIR` below with your HTC username and existing writable project
directory (absolute path).

```bash
git clone https://github.com/dzikipapiez/mapf-sofai.git
cd mapf-sofai
curl -fL -o /tmp/mapf-instances.tar.zst \
  https://github.com/dzikipapiez/mapf-sofai/releases/download/data-v1/experiment_instances.tar.zst
zstd -dc /tmp/mapf-instances.tar.zst | tar -xf -
curl -fL -o /tmp/mapf-pogema.csv.zst \
  https://github.com/dzikipapiez/mapf-sofai/releases/download/data-v1/pogema_final.csv.zst
zstd -d /tmp/mapf-pogema.csv.zst -o datasets/pogema_final.csv

rsync -av --exclude='.git/' --exclude='.venv/' --exclude='build/' \
  --exclude='build-*/' ./ \
  USERNAME@htc-login.arc.ox.ac.uk:PROJECT_DIR/mapf_anytime/
```

These are the only two required assets from the `data-v1` release (about
291 MB compressed). Build the environment on HTC.

## 2. Build (on HTC)

```bash
ssh USERNAME@htc-login.arc.ox.ac.uk
cd PROJECT_DIR/mapf_anytime
module purge
module --ignore_cache load Python/3.11.3-GCCcore-12.3.0
module --ignore_cache load Boost/1.82.0-GCC-12.3.0
module --ignore_cache load Eigen/3.4.0-GCCcore-12.3.0
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -e '.[build]' 'xgboost==3.2.0'
scripts/build_native.sh "$PWD/.venv/bin/python"
```

## 3. Submit the experiments (on HTC)

Equal-share S1 on both datasets (two arrays of 90 tasks):

```bash
bash scripts/slurm/submit_equal_share.sh
```

META and META+NS on POGEMA (train models, then submit 42 tasks):

```bash
CONFIG=metacognitive_experiments/pogema_learned_rerun.json
RUN=metacognitive_experiments/pogema_learned_rerun
sbatch --clusters=htc --wait scripts/slurm/prepare_experiment.slurm "$CONFIG" "$RUN" && \
  sbatch --array=0-41 scripts/slurm/experiment.slurm "$RUN"
```

Monitor jobs with `squeue -u "$USER"`. The learned policies are retrained
using the original training settings and held-out evaluation instances.

## 4. Collect results

After all jobs finish, run from the HTC repository root with the modules and
`.venv` active:

```bash
for run in equal_share_arc/movingai equal_share_arc/pogema pogema_learned_rerun; do
  python scripts/run_experiment.py aggregate "metacognitive_experiments/$run"
done
```

Expect 27,000 rows for each equal-share dataset and 12,600 rows for the POGEMA
learned rerun, with no missing tasks. If tasks failed, resubmit their indices
using `sbatch --array=12,34 scripts/slurm/experiment.slurm RUN_DIRECTORY`
(replace the indices and run directory), then aggregate again.

From your own machine, copy back the three result files:

```bash
REMOTE=USERNAME@htc-login.arc.ox.ac.uk:PROJECT_DIR/mapf_anytime/metacognitive_experiments
rsync -av "$REMOTE/equal_share_arc/movingai/results.csv" equal_share_movingai_results.csv
rsync -av "$REMOTE/equal_share_arc/pogema/results.csv" equal_share_pogema_results.csv
rsync -av "$REMOTE/pogema_learned_rerun/results.csv" pogema_learned_rerun_results.csv
```
