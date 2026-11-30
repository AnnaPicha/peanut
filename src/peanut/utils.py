"""Config loading and batching helpers."""

import os

import torch
import yaml


def recursive_update(d, u):
    """Recursively update dict d with values from u."""
    for k, v in u.items():
        if isinstance(v, dict) and k in d and isinstance(d[k], dict):
            recursive_update(d[k], v)
        else:
            d[k] = v
    return d


def get_model_config(overrides=None, config_path=None):
    module_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.abspath(os.path.join(module_dir, "..", ".."))
    if config_path is None:
        config_path = os.path.join(project_root, "config.yaml")
    else:
        config_path = os.path.abspath(config_path)

    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    if overrides:
        recursive_update(config, overrides)

    return config


def collate_molecules(batch):
    """
    Custom collate function to handle molecules of variable size.
    Merges all atoms into a single batch with a `batch` index tensor.
    """
    pos_list, y_list, forces_list, elements_list, batch_index = [], [], [], [], []

    atom_offset = 0
    for i, data in enumerate(batch):
        n_atoms = data["pos"].shape[0]

        pos_list.append(data["pos"])
        forces_list.append(data["force"])
        elements_list.append(data["z"])
        y_list.append(data["energy"].unsqueeze(0))  # energies: one per molecule

        # keep track of which molecule each atom belongs to
        batch_index.append(torch.full((n_atoms,), i, dtype=torch.long))

        atom_offset += n_atoms

    return {
        "pos": torch.cat(pos_list, dim=0),  # (total_atoms, 3)
        "force": torch.cat(forces_list, dim=0),  # (total_atoms, 3)
        "z": torch.cat(elements_list, dim=0),
        "batch": torch.cat(batch_index, dim=0),  # (total_atoms,)
        "energy": torch.cat(y_list, dim=0),  # (batch_size,)
    }
