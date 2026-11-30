#!/bin/bash
# Submit the training runs of the paper as Slurm jobs (one job per run).
#
#   ./train_model.sh wps|wps_equiv|md17 [v1|v2|v3]
#
#   wps        hybrid + scalar-only on WPS    (cutoff_short 0.0-4.0, 500 epochs)
#   wps_equiv  equivariant-only on WPS        (cutoff_short 2.0-4.0, 500 epochs)
#   md17       hybrid + scalar-only on MD17   (cutoff_short 0.0-3.0, 1000 epochs, 8 molecules)
#
# Each run gets its own folder peanut[_equiv]_<dataset>_<version>_<cutoff_long>_<cutoff_short>/
# containing the job script train.slurm and, once trained, <epochs>epochs_bs8_training/.
# Adapt the #SBATCH lines and env_name below to your cluster.
# Without Slurm, run the python command from train.slurm directly in the run folder.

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
  *) echo "usage: ./train_model.sh wps|wps_equiv|md17 [v1|v2|v3]"; exit 1 ;;
esac

cd "$(dirname "$0")"

for solute in $solutes; do
  if [ "$database" = "a_wpS" ]; then
    name="a_wpS_${version}";            split="../../data/a_wpS_train_${version}.pt"
  else
    name="md17_${solute}_${version}";   split="../../data/MD17_1250_${version}_${solute}_train.pt"
  fi
  if [ ! -f "$split" ]; then
    echo "Missing ${split#../../} - run prepare_data.py and get_splits.py first (see README)."
    exit 1
  fi

  for cutoff_short in $cutoffs; do
    run_dir="${prefix}_${name}_${cutoff_long//./_}_${cutoff_short//./_}"
    mkdir -p "$run_dir"
    cat > "$run_dir/train.slurm" <<EOL
#!/bin/bash
#SBATCH --job-name=${run_dir}
#SBATCH --output=train.out
#SBATCH --error=train.err
#SBATCH --gres=gpu:1
##SBATCH -p <partition>

eval "\$(conda shell.bash hook)"
conda activate ${env_name}

python ../../../src/peanut/model_train/make_model.py --config_file ../../../config.yaml \\
  --database ${database} --md17_solute ${solute} --dataset_size 1250 --version ${version} \\
  --cutoff_long ${cutoff_long} --cutoff_short ${cutoff_short} --num_epochs ${num_epochs} \\
  --output_log_file training ${extra_args}
EOL
    (cd "$run_dir" && sbatch train.slurm) && echo "Job submitted: $run_dir"
  done
done
