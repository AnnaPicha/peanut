"""
Convert a SPICE-style hdf5 file into the PyTorch format used for training:
hdf5 -> extended xyz (data/<name>.xyz) -> list of dicts (data/<name>.pt).
Only neutral molecules containing H, C, N, O, F, P, S, Cl, Br, I are kept.
"""

import numpy as np
import h5py
from ase.data import chemical_symbols
from ase import Atoms, units
from ase.io import read, write
import os
import tqdm
from rdkit import Chem
import torch


def format_data_xyz(repo_root: str, dataset: str):
    """
    This function reads a dataset from HDF5 format and converts it to extxyz/xyz format.
    It filters molecules to only include those with allowed elements and neutral charge.
    The hdf5 dataset is expected to be in the data/ directory of the repo.

    The units of the original hdf5 dataset are assumed to be:
    - positions in Bohr
    - energies in Hartree
    - forces in Hartree/Bohr
    After transformation (units used by ASE):
    - positions are in Angstrom
    - energies in eV
    - forces in eV/Å.

    Args:
        repo_root (str): Root directory of the repository.
        dataset (str): Name of the dataset (without path or extension).
    It saves the resulting extxyz/xyz file in the data/ directory of the repo.
    """

    data_file = os.path.join(repo_root, "data", f"{dataset}.hdf5")
    xyz_file = os.path.join(repo_root, "data", f"{dataset}.xyz")

    data = h5py.File(data_file, "r")

    allowed_symbols = {"H", "C", "N", "O", "F", "P", "S", "Cl", "Br", "I"}

    for key in tqdm.tqdm(data.keys()):

        Z = data[key]["atomic_numbers"][:]
        symbols = [chemical_symbols[int(z)] for z in Z]
        symbols_set = set(symbols)

        is_valid = symbols_set.issubset(allowed_symbols)
        # only use molecules with allowed symbols
        if is_valid:
            try:
                # use RDKit to check for formal charges
                mol = Chem.MolFromSmiles(data[key]["smiles"][0].decode("utf-8"))
                charges = [atom.GetFormalCharge() for atom in mol.GetAtoms()]
                # only use neutral molecules -- the peanut model is currently only trained on neutral molecules
                if np.sum(charges) == 0:
                    for i in range(len(data[key]["conformations"])):
                        pos_bohr = data[key]["conformations"][i]  # Bohr
                        E_hartree_total = data[key]["dft_total_energy"][i]  # Hartree
                        E_hartree = data[key]["formation_energy"][i]  # Hartree
                        grad_hartree_per_bohr = data[key]["dft_total_gradient"][
                            i
                        ]  # Hartree/Bohr

                        pos_ang = pos_bohr * units.Bohr
                        E_eV = E_hartree * units.Hartree
                        E_ev_total = E_hartree_total * units.Hartree
                        forces_eV_per_A = -grad_hartree_per_bohr * (
                            units.Hartree / units.Bohr
                        )  # must be negative!!!!!!!

                        # use ASE to write extxyz/xyz files with Atoms objects
                        atoms = Atoms(symbols=symbols, positions=pos_ang)
                        atoms.info["energy"] = E_eV
                        atoms.info["total_energy"] = E_ev_total
                        atoms.arrays["forces"] = forces_eV_per_A
                        atoms.write(f"{xyz_file}", append=True)
            except:
                print(
                    f"Could not process {key} with SMILES {data[key]['smiles'][0].decode('utf-8')}"
                )


def xyz_to_pt(repo_root: str, xyz_file_name: str, output_file=None):
    """
    This function converts an extxyz/xyz file to a PyTorch .pt file.
    Args:
        repo_root (str): Root directory of the repository.
        xyz_file_name (str): Name of the xyz/extxyz file (without path or extension).
        output_file (str): Path for the saved .pt file. Default: data/{xyz_file_name}.pt in the repo root.
    """

    xyz_file = os.path.join(repo_root, "data", f"{xyz_file_name}.xyz")

    if output_file is None:
        output_file = os.path.join(repo_root, "data", f"{xyz_file_name}.pt")

    dataset = []

    try:
        frames = read(xyz_file, index=":")  # read all frames
    except Exception as e:
        print(f"Error reading the xyz file: {e}")
        return

    for atoms in frames:
        # ASE stores energy / forces from extxyz files in a calculator, older readers in info / arrays
        results = atoms.calc.results if atoms.calc is not None else {}
        energy = atoms.info.get("energy", results.get("energy"))
        total_energy = atoms.info.get("total_energy", None)
        forces = atoms.arrays.get("forces", results.get("forces"))

        if energy is not None and forces is not None:
            energy = float(energy)
            total_energy = float(total_energy) if total_energy is not None else None
            data = {
                "symbols": atoms.get_chemical_symbols(),
                "positions": atoms.get_positions(),
                "energy": energy,
                "total_energy": total_energy,
                "forces": forces,
            }
            dataset.append(data)
        else:
            print(
                f"Skipping molecule: missing energy or forces. Info keys: {atoms.info.keys()}, Arrays: {atoms.arrays.keys()}"
            )

    torch.save(dataset, output_file)
    print(f"Saved {len(dataset)} molecules to {output_file}")


def format_data_from_hdf5(dataset: str):
    """
    This function formats data from HDF5 to PyTorch .pt format.
    It first converts the HDF5 dataset to extxyz/xyz format and then to .pt format.
    Args:
        dataset (str): Name of the dataset (without path or extension).
    """

    # get root directory of the repo and data paths
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../"))
    xyz_file = os.path.join(repo_root, "data", f"{dataset}.xyz")
    pt_file = os.path.join(repo_root, "data", f"{dataset}.pt")

    # Check if files already exist to avoid overwriting
    if os.path.exists(xyz_file) or os.path.exists(pt_file):
        print("#" * 100)
        raise FileExistsError(
            f"ERROR: '{xyz_file}' or '{pt_file}' already exists! Aborting."
        )

    # Step 1: Convert HDF5 to extxyz/xyz
    format_data_xyz(repo_root=repo_root, dataset=dataset)
    # Step 2: Convert extxyz/xyz to .pt
    xyz_to_pt(repo_root=repo_root, xyz_file_name=dataset)


if __name__ == "__main__":
    format_data_from_hdf5(dataset="a_wpS")
