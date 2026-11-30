"""
Collect the test-set metrics of all paper runs into the tables of the paper.

Reads models/train_model/eval_{FINAL,FINALEQUIV}_*/energy_metrics_epoch_0.csv
(written by models/train_model/evaluate_model.sh) and writes

    wps_results.csv   Table 4: energy MAE [eV/atom], force MAE [eV/A], mean/std over v1-v3
    md17_results.csv  Tables 5/6: energy MAE of the total energy [kcal/mol],
                      force MAE [kcal/mol/A], mean/std over v1-v3

Note: as in the paper, the std over the three splits is the sample std (ddof=1)
for WPS and the population std (ddof=0) for MD17.
"""

import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "..", "models", "train_model")
MODEL = "peanut_e3nn_mult_equivariant_tp_multschnet"
VERSIONS = ["v1", "v2", "v3"]

# number of atoms per MD17 molecule (energy MAE is stored per atom)
MD17_ATOMS = {"aspirin": 21, "benzene": 12, "ethanol": 9, "malonaldehyde": 9,
              "naphthalene": 18, "salicylic_acid": 16, "toluene": 15, "uracil": 12}


def read_mae(eval_dir):
    df = pd.read_csv(os.path.join(RUNS, eval_dir, "energy_metrics_epoch_0.csv"), index_col=0)
    return df.loc["MAE", "Value_Energy"], df.loc["MAE", "Value_Force"]


def wps_table():
    rows = []
    for model, prefix, cutoffs in [("hybrid", "FINAL", ["0_0", "2_0", "2_5", "3_0", "3_5", "4_0"]),
                                   ("equivariant_only", "FINALEQUIV", ["2_0", "2_5", "3_0", "3_5", "4_0"])]:
        for c in cutoffs:
            maes = [read_mae(f"eval_{prefix}_{MODEL}_a_wpS_{v}_8_0_{c}") for v in VERSIONS]
            e, f = pd.Series([m[0] for m in maes]), pd.Series([m[1] for m in maes])
            rows.append({
                "model": "scalar_only" if c == "0_0" else model,
                "cutoffs": f"[{c.replace('_', '.')}, 8.0]",
                "energy_mae_mean": e.mean(), "energy_mae_std": e.std(ddof=1),
                "force_mae_mean": f.mean(), "force_mae_std": f.std(ddof=1),
            })
    return pd.DataFrame(rows)


def md17_table():
    rows = []
    for mol, n_atoms in MD17_ATOMS.items():
        for c in ["0_0", "2_0", "2_5", "3_0"]:
            maes = [read_mae(f"eval_FINAL_{MODEL}_md17_{mol}_{v}_1250_8_0_{c}") for v in VERSIONS]
            e = pd.Series([m[0] * n_atoms for m in maes])
            f = pd.Series([m[1] for m in maes])
            rows.append({
                "molecule": mol, "cutoffs": f"[{c.replace('_', '.')}, 8.0]",
                "energy_mae_mean": e.mean(), "energy_mae_std": e.std(ddof=0),
                "force_mae_mean": f.mean(), "force_mae_std": f.std(ddof=0),
            })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    pd.set_option("display.width", 140)
    for name, table in [("wps_results.csv", wps_table()), ("md17_results.csv", md17_table())]:
        table.to_csv(os.path.join(HERE, name), index=False, float_format="%.6f")
        print(f"== {name}\n{table.round(3).to_string(index=False)}\n")
