from torch.utils.data import Dataset
import torch


class MoleculeEnergyDataset(Dataset):
    """
    Dataset class for molecules with energy and forces.
    Each molecule is represented as a dictionary with:
    - "pos": Tensor of shape (N, 3) with atomic positions
    - "elements": Tensor of shape (N,) with atomic numbers or indices
    - "forces": Tensor of shape (N, 3) with atomic forces
    - "y": Tensor with the total energy of the molecule
    Args:
        raw_list (list): List of molecule dictionaries.
        element_to_idx (dict): Mapping from element symbols to indices.
    """

    def __init__(self, raw_list, element_to_idx):
        self.data = raw_list
        self.element_to_idx = element_to_idx

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        mol = self.data[idx]
        symbols = mol["symbols"]
        positions = mol["positions"]
        energy = mol["energy"]
        forces = mol["forces"]

        # turn symbols into numerical indices
        element_indices = torch.tensor(
            [self.element_to_idx[s] for s in symbols], dtype=torch.long
        )

        sample = {
            "pos": torch.tensor(positions, dtype=torch.float32),
            "z": element_indices,
            "force": torch.tensor(forces, dtype=torch.float32),
            "energy": torch.tensor(energy, dtype=torch.float32),
        }
        return sample
