"""
Inference-time benchmark (Figure 1c of the paper).

For every model variant in model_variants.yaml, one fixed batch (the first
`batch_size` structures of the WPS v1 training split) is evaluated `n_iters`
times (energy + forces via autograd) after `warmup` warm-up iterations.
Mean times per evaluation are written to a TSV file.

Usage:
    python inference_benchmark.py [--variants model_variants.yaml] [--device cuda] \
        [--batch_size 8] [--n_iters 10000] [--warmup 10000] [--output benchmark_results.tsv]
"""

import argparse
import csv
import os
import statistics
import time

import torch
import yaml
from torch.utils.data import DataLoader

from peanut.building_blocks.model import PeanutModel_E3NN_MultEquivariant_TP_MultSchnet
from peanut.model_train.data_loader import MoleculeEnergyDataset
from peanut.utils import collate_molecules, get_model_config

torch.serialization.add_safe_globals([slice])
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def load_batch(batch_size, device):
    data_raw = torch.load(os.path.join(SCRIPT_DIR, "../../data/a_wpS_train_v1.pt"), weights_only=False)
    elements = sorted({s for mol in data_raw for s in mol["symbols"]})
    dataset = MoleculeEnergyDataset(data_raw, {el: i for i, el in enumerate(elements)})
    data = next(iter(DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_molecules)))
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in data.items()}


def time_energy_and_forces(model, data, device):
    data["pos"].requires_grad_(True)
    sync = torch.cuda.synchronize if device.type == "cuda" else (lambda: None)

    sync()
    t0 = time.perf_counter()
    energy = model(data)
    sync()
    t1 = time.perf_counter()
    torch.autograd.grad(energy.sum(), data["pos"], create_graph=False, retain_graph=False)
    sync()
    t2 = time.perf_counter()
    return t1 - t0, t2 - t1, t2 - t0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variants", default=os.path.join(SCRIPT_DIR, "model_variants.yaml"))
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--n_iters", type=int, default=10000)
    parser.add_argument("--warmup", type=int, default=10000)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", default="benchmark_results.tsv")
    args = parser.parse_args()

    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    print(f"device={device} batch_size={args.batch_size} n_iters={args.n_iters} warmup={args.warmup}")

    variant_dir = os.path.dirname(os.path.abspath(args.variants))
    with open(args.variants) as f:
        variants = yaml.safe_load(f)

    data = load_batch(args.batch_size, device)
    rows = []
    for name, v in variants.items():
        config = get_model_config(overrides={  # ../../config.yaml + variant-specific settings
            "specs": {"cutoff_short": v["cutoff_short"], "cutoff_long": v["cutoff_long"]},
            "peanut_model": {"n_long_layers": v["n_long_layers"]},
        })
        model = PeanutModel_E3NN_MultEquivariant_TP_MultSchnet(config_data=config).to(device)
        checkpoint = torch.load(os.path.join(variant_dir, v["model_path"]), map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()

        for _ in range(args.warmup):
            time_energy_and_forces(model, data, device)
        times = [time_energy_and_forces(model, data, device) for _ in range(args.n_iters)]
        e, f, t = (statistics.mean(x) * 1e3 for x in zip(*times))
        print(f"{name:24s} energy {e:7.3f} ms  forces {f:7.3f} ms  total {t:7.3f} ms")

        rows.append({
            "name": name, "cutoff_short": v["cutoff_short"], "cutoff_long": v["cutoff_long"],
            "device": str(device), "batch_size": args.batch_size, "n_iters": args.n_iters,
            "mean_ms_ENERGY": e, "mean_ms_FORCE": f, "mean_ms_TOTAL": t,
        })
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    with open(args.output, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote results to {args.output}")


if __name__ == "__main__":
    main()
