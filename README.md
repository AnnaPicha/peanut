<p align="center">
  <img src="https://github.com/user-attachments/assets/df36443e-af81-4ff5-acbb-35521bc64a5f" alt="PEANUT Logo" width="96" height="96">
</p>

# PEANUT – Hybrid Equivariant–Scalar Message Passing

Code for **A Hybrid Equivariant–Scalar Message Passing Framework for Geometric Molecular Graphs**  
Anna Katharina Picha, Stefan Boresch, Nils Morten Kriege, Esther Heid

NeurIPS 2026 workshops:
- [Representations for Physical Sciences](https://representations-physical-sciences.github.io/workshop-2026/) – [paper](https://representations-physical-sciences.github.io/workshop-2026/papers/paper-26.html)
- [ML4Molecules: Agentic Systems for Molecular Sciences](https://moleculediscovery.github.io/workshop2026/) – [OpenReview](https://openreview.net/forum?id=VD6juA681Z)

Pre-print:
- [arXiv](https://arxiv.org/abs/2612.01844)

PEANUT is a machine-learned interatomic potential that uses equivariant message passing
(e3nn) only within a short cutoff `r_short` and cheap scalar, distance-based message passing
up to `r_cut`. `r_short = 0` gives the scalar-only, `n_long_layers = 0` the equivariant-only baseline.

## Installation

```bash
git clone https://github.com/AnnaPicha/peanut.git && cd peanut
conda env create -f environment.yml    # or: mamba env create -f environment.yml
conda activate peanut
```

## Data

- **WPS**: subset of [SPICE v2](https://github.com/openmm/spice-dataset) (Solvated PubChem +
  Water Clusters, 13,909 configurations; see Appendix C.1 of the paper), included as `data/a_wpS.hdf5`.
- **MD17**: downloaded automatically via `torch_geometric`.

```bash
cd src/peanut/data_preparation
python prepare_data.py       # WPS: hdf5 -> data/a_wpS.pt
python get_splits.py all     # wps | md17 | all: splits v1-v3 of the paper (WPS 80/10/10, MD17 1000/125/125)
```

## Configuration

Model and training hyperparameters (feature sizes, number of equivariant / scalar updates,
radial basis, loss weights, learning rate, epochs, ...) are set in [`config.yaml`](config.yaml);
its defaults are the settings used in the paper. Cutoffs, dataset and split version can be
overridden on the command line (see the scripts below).

## Training and evaluation

The scripts submit one Slurm job per run; adapt the `#SBATCH` lines and the conda env name
at the top of the scripts to your cluster. Without Slurm, run the `python` command from the
generated `train.slurm` / `eval.slurm` directly in the run folder.

```bash
cd models/train_model
./train_model.sh wps v1          # hybrid + scalar-only on WPS (also: wps_equiv, md17; versions v1-v3)
./evaluate_model.sh wps v1       # after training: test-set MAEs -> eval_<run>/energy_metrics_epoch_0.csv
python ../../results/collect_results.py                  # paper tables -> results/
cd ../inference_test && python inference_benchmark.py   # inference times
```

## Citation

```bibtex
@inproceedings{picha2026peanut_rps,
  title     = {A Hybrid Equivariant--Scalar Message Passing Framework for Geometric Molecular Graphs},
  author    = {Picha, Anna Katharina and Boresch, Stefan and Kriege, Nils Morten and Heid, Esther},
  booktitle = {NeurIPS 2026 Workshop on Representations for Physical Sciences},
  year      = {2026}
}

@inproceedings{picha2026peanut_ml4mol,
  title     = {A Hybrid Equivariant--Scalar Message Passing Framework for Geometric Molecular Graphs},
  author    = {Picha, Anna Katharina and Boresch, Stefan and Kriege, Nils Morten and Heid, Esther},
  booktitle = {NeurIPS 2026 Workshop ML4Molecules: Agentic Systems for Molecular Sciences},
  year      = {2026}
}
```

## License

MIT, see [LICENSE](LICENSE).
