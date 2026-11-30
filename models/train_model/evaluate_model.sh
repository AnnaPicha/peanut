#!/bin/bash
# Submit the test-set evaluation of trained runs as Slurm jobs (one job per run).
#
#   ./evaluate_model.sh wps|wps_equiv|md17 [v1|v2|v3]
#
# For every run folder created by train_model.sh, best_model.pt is evaluated on the test
# split and the metrics are written to eval_<run folder>/energy_metrics_epoch_0.csv
# (rows MSE / MAE / RMSE; energy per atom, forces per Cartesian component).
#
# The model is built from config.yaml in the repository root (rbf_gamma = 10). The
# config_data.json files stored in the run folders of the paper runs list rbf_gamma = 1.0,
# which was NOT used during training (hard-coded 10.0 at the time).
# Adapt the #SBATCH lines and env_name below to your cluster.

experiment=$1
version=${2:-v1}
env_name="peanut"
cutoff_long=8.0
extra_args=""

case "$experiment" in
  wps)       database="a_wpS"; prefix="peanut";       num_epochs=500;  cutoffs="0.0 2.0 2.5 3.0 3.5 4.0"; solutes="a_wpS" ;;
  wps_equiv) database="a_wpS"; prefix="peanut_equiv"; num_epochs=500;  cutoffs="2.0 2.5 3.0 3.5 4.0";     solutes="a_wpS"
             extra_args="--n_long_layers 0" ;;
  md17)      database="md17";  prefix="peanut";       num_epochs=1000; cutoffs="0.0 2.0 2.5 3.0"
             solutes="aspirin benzene ethanol malonaldehyde naphthalene salicylic_acid toluene uracil" ;;
  *) echo "usage: ./evaluate_model.sh wps|wps_equiv|md17 [v1|v2|v3]"; exit 1 ;;
esac

cd "$(dirname "$0")"

for solute in $solutes; do
  if [ "$database" = "a_wpS" ]; then
    name="a_wpS_${version}"
  else
    name="md17_${solute}_${version}"
  fi

  for cutoff_short in $cutoffs; do
    run_dir="${prefix}_${name}_${cutoff_long//./_}_${cutoff_short//./_}"
    checkpoint="${run_dir}/${num_epochs}epochs_bs8_training/best_model.pt"
    if [ ! -f "$checkpoint" ]; then
      echo "Skipping ${run_dir}: no ${checkpoint} (train it first)"
      continue
    fi
    eval_dir="eval_${run_dir}"
    mkdir -p "$eval_dir"
    cat > "$eval_dir/eval.slurm" <<EOL
#!/bin/bash
#SBATCH --job-name=eval_${run_dir}
#SBATCH --output=eval.out
#SBATCH --error=eval.err
#SBATCH --gres=gpu:1
##SBATCH -p <partition>

eval "\$(conda shell.bash hook)"
conda activate ${env_name}

python ../../../src/peanut/model_train/make_model.py --evaluate_model True \\
  --config_file ../../../config.yaml --model_path ../${checkpoint} \\
  --database ${database} --md17_solute ${solute} --dataset_size 1250 --version ${version} \\
  --cutoff_long ${cutoff_long} --cutoff_short ${cutoff_short} \\
  --output_log_file eval ${extra_args}
EOL
    (cd "$eval_dir" && sbatch eval.slurm) && echo "Job submitted: $eval_dir"
  done
done
