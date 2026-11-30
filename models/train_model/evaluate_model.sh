#!/bin/bash
# Evaluate trained PEANUT models on the test split.
#
#   ./evaluate_model.sh wps|wps_equiv|md17 [v1|v2|v3]
#
# The model is built from ../../config.yaml (+ the cutoffs given here), i.e. with
# rbf_gamma = 10. The config_data.json stored in the run folders of the paper runs
# lists rbf_gamma = 1.0, which was NOT used during training (hard-coded 10.0 at the time).
#
# For every run folder created by train_model.sh, the best checkpoint is evaluated
# and the metrics are written to eval_<run folder>/energy_metrics_epoch_0.csv
# (rows MSE / MAE / RMSE; energy per atom, forces per Cartesian component).

set -e
experiment=${1:?usage: ./evaluate_model.sh wps|wps_equiv|md17 [version]}
version=${2:-v1}

model="peanut_e3nn_mult_equivariant_tp_multschnet"
checkpoint="best_model_peanutmodel_e3nn_multequivariant_tp_multschnet.pt"
cutoff_long=8.0
dataset_size=1250
extra_args=""

case "$experiment" in
  wps)       database="a_wpS"; prefix="FINAL";      num_epochs=500;  cutoffs="0.0 2.0 2.5 3.0 3.5 4.0"; solutes="a_wpS" ;;
  wps_equiv) database="a_wpS"; prefix="FINALEQUIV"; num_epochs=500;  cutoffs="2.0 2.5 3.0 3.5 4.0";     solutes="a_wpS"; extra_args="--n_long_layers 0" ;;
  md17)      database="md17";  prefix="FINAL";      num_epochs=1000; cutoffs="0.0 2.0 2.5 3.0"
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
      name="${database}_${solute}_${version}_${dataset_size}"
    fi
    run_dir="${prefix}_${model}_${name}_${cutoff_comb}"
    train_dir="../${run_dir}/${num_epochs}epochs_bs8_training"
    out_dir="eval_${run_dir}"
    mkdir -p "$out_dir"
    echo ">>> $out_dir"
    (cd "$out_dir" && python ../../../src/peanut/model_train/make_model.py --evaluate_model True \
      --model_type ${model} --output_log_file eval_${model} \
      --config_file ../../../config.yaml --model_path ${train_dir}/${checkpoint} \
      --cutoff_long ${cutoff_long} --cutoff_short ${cutoff_short} --database ${database} \
      --md17_solute ${solute} --dataset_size ${dataset_size} --version ${version} ${extra_args} \
      > eval_${model}.out 2> eval_${model}.err)
  done
done
