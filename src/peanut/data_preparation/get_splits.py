"""
Create the train/validation/test splits used in the paper.

WPS (SPICE subset, `data/a_wpS.pt`, see prepare_data.py):
    80/10/10 split of all 13,909 configurations, three versions v1-v3.
MD17 (via torch_geometric, downloaded to `data/data/MD17`):
    1,250 random configurations per molecule, split 1000/125/125, three versions v1-v3.

The seeds below reproduce the split files used for the paper exactly.

Usage:
    python get_splits.py wps
    python get_splits.py md17 [--molecules aspirin benzene ...]
    python get_splits.py all [--out_dir DIR]
"""

import argparse
import os
import random

import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
DATA_DIR = os.path.join(REPO_ROOT, "data")

WPS_SEEDS = {"v1": 123, "v2": 42, "v3": 500}

MD17_SEEDS = {
    "aspirin":        {"v1": 123, "v2": 66,  "v3": 42},
    "benzene":        {"v1": 123, "v2": 66,  "v3": 42},
    "ethanol":        {"v1": 123, "v2": 66,  "v3": 42},
    "malonaldehyde":  {"v1": 42,  "v2": 123, "v3": 66},
    "naphthalene":    {"v1": 123, "v2": 66,  "v3": 50},
    "salicylic_acid": {"v1": 120, "v2": 50,  "v3": 400},
    "toluene":        {"v1": 120, "v2": 42,  "v3": 50},
    "uracil":         {"v1": 123, "v2": 66,  "v3": 42},
}
MD17_N_SAMPLES = 1250
SPLIT = (0.8, 0.1, 0.1)


def make_wps_splits(version, out_dir=DATA_DIR):
    data = torch.load(os.path.join(DATA_DIR, "a_wpS.pt"), weights_only=False)
    n = len(data)

    random.seed(WPS_SEEDS[version])
    indices = list(range(n))
    random.shuffle(indices)

    n_train = int(SPLIT[0] * n)
    n_valid = int(SPLIT[1] * n)
    parts = {
        "train": indices[:n_train],
        "valid": indices[n_train:n_train + n_valid],
        "test": indices[n_train + n_valid:],
    }
    for name, idx in parts.items():
        out = os.path.join(out_dir, f"a_wpS_{name}_{version}.pt")
        torch.save([data[i] for i in idx], out)
        print(f"WPS {version}: {len(idx):5d} -> {out}")


def make_md17_splits(molecule, version, out_dir=DATA_DIR):
    from torch_geometric.datasets import MD17

    name = "salicylic acid" if molecule == "salicylic_acid" else molecule
    dataset = MD17(root=os.path.join(DATA_DIR, "data", "MD17"), name=name)

    torch.manual_seed(MD17_SEEDS[molecule][version])
    subset = torch.randperm(len(dataset))[:MD17_N_SAMPLES]

    n_train = int(SPLIT[0] * len(subset))
    n_valid = int(SPLIT[1] * len(subset))
    parts = {
        "train": subset[:n_train],
        "valid": subset[n_train:n_train + n_valid],
        "test": subset[n_train + n_valid:],
    }
    for split_name, idx in parts.items():
        out = os.path.join(out_dir, f"MD17_{MD17_N_SAMPLES}_{version}_{molecule}_{split_name}.pt")
        torch.save([dataset[i] for i in idx], out)
        print(f"MD17 {molecule} {version}: {len(idx):5d} -> {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", choices=["wps", "md17", "all"])
    parser.add_argument("--versions", nargs="+", default=["v1", "v2", "v3"])
    parser.add_argument("--molecules", nargs="+", default=list(MD17_SEEDS))
    parser.add_argument("--out_dir", default=DATA_DIR)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    for v in args.versions:
        if args.dataset in ("wps", "all"):
            make_wps_splits(v, args.out_dir)
        if args.dataset in ("md17", "all"):
            for mol in args.molecules:
                make_md17_splits(mol, v, args.out_dir)
