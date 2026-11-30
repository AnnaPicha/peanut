"""
Build the WPS dataset (data/a_wpS.xyz and data/a_wpS.pt) from data/a_wpS.hdf5,
a subset of SPICE v2 (Solvated PubChem + Water Clusters).
Positions are converted to Angstrom, energies (formation energies) to eV and forces to eV/Angstrom.

Usage: python prepare_data.py   (then run get_splits.py wps)
"""

from peanut.model_train import format_data

if __name__ == "__main__":
    format_data.format_data_from_hdf5(dataset="a_wpS")
