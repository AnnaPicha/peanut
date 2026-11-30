#!/bin/bash
# Train the PEANUT models of the paper.
#
#   ./train_model.sh wps        [v1|v2|v3]   hybrid + scalar-only on WPS   (cutoff_short 0.0-4.0, 500 epochs)
#   ./train_model.sh wps_equiv  [v1|v2|v3]   equivariant-only on WPS       (cutoff_short 2.0-4.0, 500 epochs)
#   ./train_model.sh md17       [v1|v2|v3]   hybrid + scalar-only on MD17  (cutoff_short 0.0-3.0, 1000 epochs, 8 molecules)
#
# Each run gets its own folder in this directory, e.g. peanut_a_wpS_v1_8_0_3_0/ or
# peanut_md17_aspirin_v1_8_0_3_0/ (<dataset>_<version>_<cutoff_long>_<cutoff_short>);
# equivariant-only runs are prefixed peanut_equiv_.
#
# Run this script on the login node; do not submit it with sbatch itself.
# Set USE_SLURM=1 to submit every run as its own job (adapt the #SBATCH lines below);
# the job activates the conda env $CONDA_ENV (default: peanut).
# Without USE_SLURM the runs are executed one after the other in the current shell.

set -e
experiment=${1:?usage: ./train_model.sh wps|wps_equiv|md17 [version]}
version=${2:-v1}

config="../../../config.yaml"
cutoff_long=8.0
dataset_size=1250
extra_args=""

case "$experiment" in
  wps)       database="a_wpS"; prefix="peanut";      num_epochs=500;  cutoffs="0.0 2.0 2.5 3.0 3.5 4.0"; solutes="a_wpS" ;;
  wps_equiv) database="a_wpS"; prefix="peanut_equiv"; num_epochs=500;  cutoffs="2.0 2.5 3.0 3.5 4.0"
             solutes="a_wpS"; extra_args="--n_long_layers 0" ;;
  md17)      database="md17";  prefix="peanut";      num_epochs=1000; cutoffs="0.0 2.0 2.5 3.0"
             solutes="aspirin benzene ethanol malonaldehyde naphthalene salicylic_acid toluene uracil" ;;
  *) echo "unknown experiment: $experiment"; exit 1 ;;
esac

cd "$(dirname "$0")"

for solute in $solutes; do
  for cutoff_short in $cutoffs; do
    cutoff_comb="${cutoff_long//./_}_${cutoff_short//./_}"
    if [ "$database" = "a_wpS" ]; then
      name="${database}_${version}"
    else
      name="${database}_${solute}_${version}"
    fi
    run_dir="${prefix}_${name}_${cutoff_comb}"
    job_name="${run_dir}"
    mkdir -p "$run_dir"

    cmd="python ../../../src/peanut/model_train/make_model.py \
--cutoff_long ${cutoff_long} --cutoff_short ${cutoff_short} --output_log_file training \
--config_file ${config} --num_epochs ${num_epochs} --database ${database} --version ${version} \
--md17_solute ${solute} --dataset_size ${dataset_size} ${extra_args}"

    if [ "${USE_SLURM:-0}" = "1" ]; then
      cat > "${run_dir}/${job_name}.slurm" <<EOL
#!/bin/bash
#SBATCH --job-name=${job_name}
#SBATCH --output=${job_name}.out
#SBATCH --error=${job_name}.err
#SBATCH --gres=gpu:1

eval "\$(conda shell.bash hook)"
conda activate ${CONDA_ENV:-peanut}

${cmd}
EOL
      (cd "$run_dir" && sbatch "${job_name}.slurm")
    else
      echo ">>> $run_dir"
      (cd "$run_dir" && eval "$cmd" > "${job_name}.out" 2> "${job_name}.err")
    fi
  done
done
