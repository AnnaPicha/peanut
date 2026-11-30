"""
PEANUT training / evaluation script.

Training:
    python make_model.py --config_file config.yaml --cutoff_long 8.0 --cutoff_short 3.0 \
        --database md17 --md17_solute aspirin --dataset_size 1250 --version v1 --num_epochs 1000

Evaluation of a trained model on the test split:
    python make_model.py --evaluate_model True --model_path <run>/best_model_*.pt \
        --config_file <run>/config_data.json [same data arguments as above]

Command-line arguments override the values in the config file. Training writes a
folder `<num_epochs>epochs_bs<batch_size>_<log_file>/` into the current directory
containing the config, the best/current checkpoints, loss curves and plots.
"""

import pandas as pd

import torch
from torch.utils.data import random_split, DataLoader

from peanut.building_blocks.model import (
     PeanutModel_E3NN_MultEquivariant_TP_MultSchnet 
)
from peanut.model_train.data_loader import MoleculeEnergyDataset
from peanut.utils import collate_molecules, get_model_config
from peanut.model_train.save_training_losses import (
    save_loss_data,
    get_scatter_plots_forces_energies,
    get_loss_metrices_barplot,
)

from tqdm import tqdm
import logging, sys, os
from datetime import datetime
import json
import argparse
import time



###########################################################################################################################################
###########################################################################################################################################
###########################################################################################################################################
"""
    Command line argument parsing for hyperparameter overrides
"""


parser = argparse.ArgumentParser()
parser.add_argument(
    "--model_type", type=str, help="Type of model to train", required=False
)
parser.add_argument(
    "--cutoff_long", type=str, help="Long-range cutoff distance", required=False
)
parser.add_argument(
    "--cutoff_short", type=str, help="Short-range cutoff distance", required=False
)
parser.add_argument(
    "--n_long_layers", type=int, help="Number of scalar updates (0 = equivariant-only model)", required=False
)


parser.add_argument(
    "--output_log_file", type=str, help="Name for log file", required=False
)
parser.add_argument(
    "--num_epochs", type=int, help="Number of epochs to train", required=False
)

parser.add_argument(
    "--config_file", type=str, help="Path to config file", required=False
    )

parser.add_argument(
    "--model_path", type=str, help="Path to the model file", required=False
    )

parser.add_argument(
    "--evaluate_model", type=str, help="For evaluation on testset", required=False
    )
parser.add_argument(
    "--database", type=str, help="Dataset base", required=False
    )
parser.add_argument(
    "--version", type=str, help="Dataset version", required=False
    )
parser.add_argument(
    "--md17_solute", type=str, help="For MD17, solute", required=False
    )
parser.add_argument(
    "--dataset_size", type=str, help="Size of MD17 dataset", required=False
    )


args = parser.parse_args()

overrides = {}
if args.model_type:
    overrides.setdefault("model", {})["model_type"] = args.model_type

if args.cutoff_long:
    overrides.setdefault("specs", {})["cutoff_long"] = float(args.cutoff_long)

if args.cutoff_short:
    overrides.setdefault("specs", {})["cutoff_short"] = float(args.cutoff_short)

if args.n_long_layers is not None:
    overrides.setdefault("peanut_model", {})["n_long_layers"] = args.n_long_layers

if args.database:
    overrides.setdefault("data", {})["dataset_name"] = args.database

if args.version:
    overrides.setdefault("data", {})["version"] = args.version

if args.md17_solute:
    overrides.setdefault("data", {})["md17_solute"] = args.md17_solute
if args.dataset_size:
    overrides.setdefault("data", {})["dataset_size"] = args.dataset_size

if args.output_log_file:
    overrides.setdefault("training", {})["log_file"] = args.output_log_file
if args.num_epochs:
    overrides.setdefault("training", {})["num_epochs"] = args.num_epochs

if args.evaluate_model is not None:
    evaluates_model = True
    model_path = args.model_path
else:
    evaluates_model = False
    model_path = None

###########################################################################################################################################
###########################################################################################################################################
###########################################################################################################################################

""" 
    Load configuration and set up logging 
"""

global config_data
config_data = get_model_config(overrides=overrides, config_path=args.config_file)
seed = config_data["data"]["random_seed"]
file_name = config_data["training"]["log_file"]
output_log_file = f"{file_name}.log"

global model_type
model_type = config_data["model"]["model_type"]

torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.FileHandler(output_log_file), logging.StreamHandler(sys.stdout)],
)

logfile = open(output_log_file, "a")


def tqdm_out(*args, **kwargs):
    return tqdm(*args, **kwargs, file=logfile, ncols=100, leave=True, dynamic_ncols=False)


###########################################################################################################################################
###########################################################################################################################################
###########################################################################################################################################

""" 
    Additional helper functions
"""


def get_lambdas(epoch, num_epochs):
    """Dynamic weighting between energy and force loss."""
    if epoch < num_epochs * config_data["loss"]["change_weights_at_fraction"]:
        return config_data["loss"]["lambda_e"][0], config_data["loss"]["lambda_f"][0]
    else:
        return config_data["loss"]["lambda_e"][1], config_data["loss"]["lambda_f"][1]


###########################################################################################################################################
###########################################################################################################################################
###########################################################################################################################################

"""
    Model training function
"""


def train(
    model,
    device: torch.device,
    train_loader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer = None,
    epoch: int = 1,
    lambda_e: float = 0.1,
    lambda_f: float = 1.0,
    loss_function_energy: str = "MSE",
    loss_function_forces: str = "MSE",
    total_loss_normalization: bool = False,
    energy_offset: float = 0.0
):
    """
    Train the model for one epoch.
    Args:
        model: The neural network model to train.
        device: The device (CPU/GPU) to use for training.
        train_loader: DataLoader for the training dataset.
        optimizer: Optimizer for updating model parameters.
        epoch: Current epoch number.
        lambda_e: Weight for energy loss.
        lambda_f: Weight for force loss.
        loss_function_energy: Loss function type for energy ("MSE" or "MAE").
        loss_function_forces: Loss function type for forces ("MSE" or "MAE").

    Returns:
        avg_energy_loss: Average energy loss for the epoch.
        avg_force_loss: Average force loss for the epoch.
        avg_total_loss: Average total loss for the epoch.

    One forward pass of the model is performed for each batch in the training data.
    The model output (energy of the molecule(s) in the given batch) is compared to the true energy using the specified loss function.
    The forces are computed as the negative gradient of the energy with respect to atomic positions.
        - This is done using PyTorch's autograd functionality.
        - Background: Classical mechanics states that forces are the negative gradient of potential energy.
    The total loss is a weighted sum of the energy loss and force loss.
    """

    if loss_function_energy.upper() == "MSE":
        energy_loss_func = torch.nn.functional.mse_loss
    elif loss_function_energy.upper() == "MAE":
        energy_loss_func = torch.nn.functional.l1_loss
    else:
        raise NotImplementedError(
            f"Energy loss function '{loss_function_energy}' not implemented."
        )

    if loss_function_forces.upper() == "MSE":
        force_loss_func = torch.nn.functional.mse_loss
    elif loss_function_forces.upper() == "MAE":
        force_loss_func = torch.nn.functional.l1_loss
    else:
        raise NotImplementedError(
            f"Force loss function '{loss_function_forces}' not implemented."
        )

    logging.info("-----------------------------------------------------")
    logging.info(
        f"Used loss functions - Energy: {loss_function_energy}, Forces: {loss_function_forces}"
    )

    model.train()
    running_energy_loss, running_force_loss, running_total_loss = 0.0, 0.0, 0.0

    pbar = tqdm_out(
        enumerate(train_loader), total=len(train_loader), desc=f"Epoch {epoch}"
    )
    for batch_idx, data in pbar:
        num_atoms_in_batch = data["pos"].shape[0]
        for key in data:
            if torch.is_tensor(data[key]):
                if data[key].shape[0] == 1:
                    data[key] = data[key].squeeze(0)
                data[key] = data[key].to(device)

        
    
        optimizer.zero_grad()

        data["pos"].requires_grad_(True)
        E_pred = model(data)
        E_true = data["energy"].to(device) - energy_offset

        F_pred = -torch.autograd.grad(
            outputs=E_pred.sum(),
            inputs=data["pos"],
            create_graph=True,
            retain_graph=True,
        )[0]
        F_true = data["force"].to(device)

        # the energy loss is computed per atom by normalizing with number of atoms in the batch
        energy_loss = energy_loss_func(E_pred.squeeze(), E_true) / num_atoms_in_batch
        # print(f"Energy loss (per atom): {energy_loss.item():.6f}")
        # the force loss is computed component-wise per atom per coordinate (over x,y,z) and then averaged
        force_loss = force_loss_func(F_pred, F_true, reduction='mean') 
        # print(f"Force loss (per component): {force_loss.item():.6f}")

        # energy loss per atom
        # force loss per atom per coordinate
        if total_loss_normalization:
            loss = lambda_e / (lambda_e + lambda_f) * energy_loss + lambda_f / (lambda_e + lambda_f) * force_loss
        else:
            loss = lambda_e * energy_loss + lambda_f * force_loss

        loss.backward()

        optimizer.step()

        running_energy_loss += energy_loss.item()
        running_force_loss += force_loss.item()
        running_total_loss += loss.item()

        pbar.set_postfix(
            {"E_loss": f"{energy_loss.item():.4f}", "F_loss": f"{force_loss.item():.4f}", "Total": f"{loss.item():.4f}"}
        )
        


    avg_energy_loss = running_energy_loss / len(train_loader)
    avg_force_loss = running_force_loss / len(train_loader)
    avg_total_loss = running_total_loss / len(train_loader)

    logging.info(
        f"Epoch {epoch} finished | E_loss={avg_energy_loss:.6f}, "
        f"F_loss={avg_force_loss:.6f}, Total={avg_total_loss:.6f}"
    )
    return avg_energy_loss, avg_force_loss, avg_total_loss


###########################################################################################################################################
###########################################################################################################################################
###########################################################################################################################################

"""
    Model evaluation function
"""


def evaluate(
    model: torch.nn.Module,
    device: torch.device,
    loader: torch.utils.data.DataLoader,
    epoch: int = 1,
    plotting: bool = False,
    ELEMENT_TO_IDX = None,
    energy_offset: float = 0.0
):
    """
    Evaluate the model on a validation/test set.
    Args:
        model: The neural network model to evaluate.
        device: The device (CPU/GPU) to use for evaluation.
        loader: DataLoader for the evaluation dataset.
        epoch: Current epoch number (for logging/plotting purposes).
        plotting: Whether to generate scatter plots of predictions vs true values and bar plots of loss metrics.

    Returns:
        loss: A list containing total energy loss MSE, total force loss MSE,
              total energy loss MAE, total force loss MAE,
              total energy loss RMSE, total force loss RMSE.
    """

    model.eval()
    (
        total_energy_loss_mse,
        total_force_loss_mse,
        total_energy_loss_mae,
        total_force_loss_mae,
        total_energy_loss_rmse,
        total_force_loss_rmse,
    ) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    energy_trues, energy_preds = [], []
    force_trues_flat, force_preds_flat = [], []

    ##########################################################################
    ###### Loop over evaluation dataset ######
    ###### Make model prediction and force calculation for each batch ########
    ##########################################################################
    for data in loader:
        num_atoms_in_batch = data["pos"].shape[0]
        for key in data:
            if torch.is_tensor(data[key]):
                data[key] = data[key].to(device)

        data["pos"].requires_grad_(True)
        E_pred = model(data).squeeze()
        E_true = data["energy"].to(device)

        E_true -= energy_offset

        F_pred = -torch.autograd.grad(
            outputs=E_pred.sum(),
            inputs=data["pos"],
            create_graph=True,
            retain_graph=True,
        )[0]
        F_true = data["force"].to(device)




        #################################################################################
        ###### Compute different loss metrics ######
        ###### Losses are logged and stored for later analysis ########
        #################################################################################

        energy_loss_mse = torch.nn.functional.mse_loss(E_pred, E_true) / num_atoms_in_batch
        force_loss_mse = torch.nn.functional.mse_loss(F_pred, F_true, reduction='mean')

        energy_loss_mae = torch.nn.functional.l1_loss(E_pred, E_true) / num_atoms_in_batch
        force_loss_mae = torch.nn.functional.l1_loss(F_pred, F_true, reduction='mean')

        energy_loss_rmse = torch.sqrt(energy_loss_mse)
        force_loss_rmse = torch.sqrt(force_loss_mse)

        total_energy_loss_mse += energy_loss_mse.item()
        total_force_loss_mse += force_loss_mse.item()

        total_energy_loss_mae += energy_loss_mae.item()
        total_force_loss_mae += force_loss_mae.item()

        total_energy_loss_rmse += energy_loss_rmse.item()
        total_force_loss_rmse += force_loss_rmse.item()

        n_atoms = data["pos"].shape[0]

        ####################################################################################
        ###### Store true and predicted energies and forces for plotting ########
        ###### Compare atom-wise energy contributions to avoid scaling issues with different molecule sizes ########
        ####################################################################################
        energy_trues.append((E_true.detach().cpu().numpy() / n_atoms).item())
        energy_preds.append((E_pred.detach().cpu().numpy() / n_atoms).item())

        force_trues_flat.extend((F_true.detach().cpu()).view(-1).numpy())
        force_preds_flat.extend((F_pred.detach().cpu()).view(-1).numpy())

    ############################################################################
    ###### Compute average losses over the entire evaluation dataset ########
    ############################################################################
    avg_energy_loss_mse = total_energy_loss_mse / len(loader)
    avg_force_loss_mse = total_force_loss_mse / len(loader)
    avg_energy_loss_mae = total_energy_loss_mae / len(loader)
    avg_force_loss_mae = total_force_loss_mae / len(loader)
    avg_energy_loss_rmse = total_energy_loss_rmse / len(loader)
    avg_force_loss_rmse = total_force_loss_rmse / len(loader)

    logging.info(f"Validation Energy Loss MSE: {avg_energy_loss_mse:.6f}")
    logging.info(f"Validation Force Loss MSE: {avg_force_loss_mse:.6f}")
    logging.info(f"Validation Energy Loss MAE: {avg_energy_loss_mae:.6f}")
    logging.info(f"Validation Force Loss MAE: {avg_force_loss_mae:.6f}")
    logging.info(f"Validation Energy Loss RMSE: {avg_energy_loss_rmse:.6f}")
    logging.info(f"Validation Force Loss RMSE: {avg_force_loss_rmse:.6f}")

    ############################################################################
    if plotting:
        get_scatter_plots_forces_energies(
            model_type,
            energy_trues,
            energy_preds,
            force_trues_flat,
            force_preds_flat,
            epoch,
        )
        get_loss_metrices_barplot(
            model_type,
            avg_energy_loss_mse,
            avg_force_loss_mse,
            avg_energy_loss_mae,
            avg_force_loss_mae,
            avg_energy_loss_rmse,
            avg_force_loss_rmse,
            epoch,
        )

    loss = [
        avg_energy_loss_mse,
        avg_force_loss_mse,
        avg_energy_loss_mae,
        avg_force_loss_mae,
        avg_energy_loss_rmse,
        avg_force_loss_rmse,
    ]

    return loss


###########################################################################################################################################
###########################################################################################################################################
###########################################################################################################################################

"""
    Main function to set up and train the PEANUT model.
"""


def make_model():
    """
    Set up data, model and optimizer from `config_data` and train the PEANUT model.

    The best model (lowest weighted validation loss) is saved as
    best_model_<class>.pt; every `evaluation_interval` epochs the current model is
    checkpointed and the best model is evaluated on the validation split.
    Training stops early if all validation losses stagnate.
    """

    ################################################################################
    ############# Start timer ##############
    ################################################################################
    start_time = time.perf_counter()

    ################################################################################
    ############# Extract training parameters from config_data ##############
    ################################################################################
    batch_size = config_data["training"]["batch_size"]
    num_epochs = config_data["training"]["num_epochs"]
    lr = float(config_data["training"]["learning_rate"])
    device_set = config_data["training"]["device"]
    evaluate_every = config_data["training"]["evaluation_interval"]
    loss_function_energy = config_data["training"]["loss_function_energy"]
    loss_function_forces = config_data["training"]["loss_function_forces"]
    loss_metric_validation = config_data["training"]["loss_function_validation"]
    early_stopping_threshold = float(
        config_data["training"]["early_stopping_threshold"]
    )
    early_stopping_patience = config_data["training"]["early_stopping_patience"]
    learning_rate_patience = config_data["training"]["learning_rate_patience"]
    learning_rate_reduce_factor = config_data["training"]["learning_rate_reduce_factor"]
    optimizer_name = config_data["training"]["optimizer"]

    dataset_name = config_data["data"]["dataset_name"]
    version = config_data["data"]["version"]
    md17_solute = config_data["data"]["md17_solute"]
    data_path = config_data["data"]["dataset_path"]
    dataset_size = config_data["data"]["dataset_size"]
    split = config_data["data"]["split"]
    shuffle_training_data = bool(config_data["data"]["shuffle"])
    use_fixed_split = bool(config_data["data"]["use_fixed_split"])
    total_loss_normalization = bool(config_data["training"]["total_loss_normalization"])

    cutoff_long = config_data["specs"]["cutoff_long"]
    cutoff_short = config_data["specs"]["cutoff_short"]

    

    ################################################################################
    ############# Create training directory and save config ##############
    ################################################################################

    timestamp_ = datetime.now().strftime("%Y%m%d_%H%M%S")
    script_dir = os.path.dirname(os.path.abspath(__file__))  # folder of this script
    if overrides:
        folder_name = f"{num_epochs}epochs_bs{batch_size}_{file_name}"
    else:
        folder_name = f"{num_epochs}epochs_bs{batch_size}_{timestamp_}"
    training_dir = os.path.join(folder_name)
    os.makedirs(training_dir, exist_ok=True)
    os.chdir(training_dir)

    with open("config_data.json", "w") as f:
        json.dump(config_data, f, indent=4)

    logging.info(f"Training directory created at: {training_dir}")

    ################################################################################
    ############# Load dataset and create DataLoaders ##############
    ################################################################################
    if dataset_name.lower() == "md17":


        logging.info(f"Use MD17 dataset with solute {md17_solute}.")
        
        md17_solute = config_data["data"]["md17_solute"]
        
        data_path_train = os.path.join(script_dir, f"../../../data/MD17_{dataset_size}_{version}_{md17_solute}_train.pt")
        data_path_valid = os.path.join(script_dir, f"../../../data/MD17_{dataset_size}_{version}_{md17_solute}_valid.pt")
        data_path_test = os.path.join(script_dir, f"../../../data/MD17_{dataset_size}_{version}_{md17_solute}_test.pt")

        md17_offsets = pd.read_csv(os.path.join(script_dir, f"../../../data/md17_offsets/max_offsets.csv"))
        energy_offset = md17_offsets.loc[md17_offsets['solute'] == md17_solute, 'max_offset'].values[0]

        train_dataset = torch.load(data_path_train, weights_only=False)
        test_dataset   = torch.load(data_path_valid, weights_only=False)
        
        logging.info(f"Load dataset for solute {md17_solute}.")

        logging.info(f"Training set size: {len(train_dataset)} molecules.")
        logging.info(f"Validation set size: {len(test_dataset)} molecules.")



    elif dataset_name.lower() == "a_wps":
        energy_offset = 0.0
        if use_fixed_split:
            logging.info("Using FIXED train/valid/test splits from disk.")
            data_path_train = os.path.join(script_dir, f"../../../{data_path}_train_{version}.pt")
            data_path_valid = os.path.join(script_dir, f"../../../{data_path}_valid_{version}.pt")
            data_raw_train = torch.load(data_path_train, weights_only=False)
            data_raw_valid = torch.load(data_path_valid, weights_only=False)

            ELEMENTS = sorted({s for mol in data_raw_train for s in mol["symbols"]})
            ELEMENT_TO_IDX = {el: i for i, el in enumerate(ELEMENTS)}
            logging.info(f"Element mapping: {ELEMENT_TO_IDX}")
            train_dataset = MoleculeEnergyDataset(data_raw_train, ELEMENT_TO_IDX)
            test_dataset = MoleculeEnergyDataset(data_raw_valid, ELEMENT_TO_IDX)

            logging.info(f"Training set size: {len(train_dataset)} molecules.")
            logging.info(f"Validation set size: {len(test_dataset)} molecules.")

        else:
            data_path_full = os.path.join(script_dir, f"../../../{data_path}.pt")
            data_raw = torch.load(data_path_full, weights_only=False)

            ELEMENTS = sorted({s for mol in data_raw for s in mol["symbols"]})
            ELEMENT_TO_IDX = {el: i for i, el in enumerate(ELEMENTS)}
            logging.info(f"Element mapping: {ELEMENT_TO_IDX}")

            dataset = MoleculeEnergyDataset(data_raw, ELEMENT_TO_IDX)

            if shuffle_training_data:
                logging.info(f"Random shuffling enabled.")
                train_size = int(split[0] * len(dataset))
                test_size = len(dataset) - train_size
                train_dataset, test_dataset = random_split(dataset, [train_size, test_size])
            else:
                logging.info(
                    f"Data shuffling is disabled. Using first part of dataset for training and the rest for testing."
                )
                train_size = int(split[0] * len(dataset))
                test_size = len(dataset) - train_size
                train_dataset = torch.utils.data.Subset(dataset, range(0, train_size))
                test_dataset = torch.utils.data.Subset(
                    dataset, range(train_size, train_size + test_size)
                )

            logging.info(f"Split ratios: Train={split[0]}, Test={split[1]}")
            logging.info(f"Total dataset size: {len(dataset)} molecules.")
            logging.info(f"Training set size: {int(split[0] * len(dataset))} molecules.")

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_molecules
    )
    test_loader = DataLoader(test_dataset, batch_size=1, collate_fn=collate_molecules)

    ################################################################################
    ############# Set device (CPU/GPU) ##############
    ################################################################################

    if device_set == "cuda" and torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    ################################################################################
    #############   Model, Optimizer and Scheduler Initialization   ##############
    ################################################################################
    logging.info(f"Initializing model and optimizer for model {model_type}...")
    if model_type.lower() == "peanut_e3nn_mult_equivariant_tp_multschnet":
        modelClass = PeanutModel_E3NN_MultEquivariant_TP_MultSchnet
    else:
        raise NotImplementedError(f"Model type '{model_type}' not implemented.")

    model = modelClass(config_data=config_data).to(device)

    if optimizer_name.lower() == "adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    elif optimizer_name.lower() == "sgd":
        optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    else:
        raise NotImplementedError(f"Optimizer '{optimizer_name}' not implemented.")

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",  # minimize loss
        factor=learning_rate_reduce_factor,  # reduce LR by half
        patience=learning_rate_patience,  # if there is no improvement for learning_rate_patience epochs, reduce LR
        min_lr=1e-8,
    )

    logging.info(
        f"Training {model.__class__.__name__} for {num_epochs} epochs on {device} using batch size {batch_size}, learning rate {lr}, long cutoff {cutoff_long} and short cutoff {cutoff_short}."
    )
    logging.info(
        f"Model has {sum(p.numel() for p in model.parameters())/1e6:.2f}M parameters"
    )

    ##############################################################################################################
    #############   Training Loop   ##################################################
    ##############################################################################################################
    best_loss = float("inf")
    energy_train_losses, force_train_losses, total_train_losses = [], [], []
    (
        total_validation_mse_losses,
        total_validation_mae_losses,
        total_validation_rmse_losses,
    ) = ([], [], [])

    (
        energy_vali_loss_per_epoch_mse,
        force_vali_loss_per_epoch_mse,
        total_vali_loss_per_epoch_mse,
    ) = ([], [], [])
    (
        energy_vali_loss_per_epoch_mae,
        force_vali_loss_per_epoch_mae,
        total_vali_loss_per_epoch_mae,
    ) = ([], [], [])
    (
        energy_vali_loss_per_epoch_rmse,
        force_vali_loss_per_epoch_rmse,
        total_vali_loss_per_epoch_rmse,
    ) = ([], [], [])

    

    for epoch in range(1, num_epochs + 1):

        lambda_e, lambda_f = get_lambdas(epoch, num_epochs)
        logging.info("-----------------------------------------------------")
        logging.info(f"Epoch {epoch}: λ_E={lambda_e}, λ_F={lambda_f}")

        avg_e, avg_f, avg_total = train(
            model=model,
            device=device,
            train_loader=train_loader,
            optimizer=optimizer,
            epoch=epoch,
            lambda_e=lambda_e,
            lambda_f=lambda_f,
            loss_function_energy=loss_function_energy,
            loss_function_forces=loss_function_forces,
            total_loss_normalization=total_loss_normalization,
            energy_offset = energy_offset
        )

        energy_train_losses.append(avg_e)  # using the loss metric from training loop
        force_train_losses.append(avg_f)  # using the loss metric from training loop
        total_train_losses.append(avg_total)  # weighted total loss from training loop

        scheduler.step(avg_total)

        #######################################################################################
        ########## Evaluate on validation set ##########
        #######################################################################################
        logging.info(f"Evaluating model on validation set after epoch {epoch}...")
        if dataset_name.lower() == "md17":
            ELEMENT_TO_IDX = None
        loss = evaluate(model, device, test_loader, epoch, plotting=False, ELEMENT_TO_IDX = ELEMENT_TO_IDX, energy_offset = energy_offset)
        (
            avg_energy_loss_mse,
            avg_force_loss_mse,
            avg_energy_loss_mae,
            avg_force_loss_mae,
            avg_energy_loss_rmse,
            avg_force_loss_rmse,
        ) = (loss[0], loss[1], loss[2], loss[3], loss[4], loss[5])

        # FIXME: add lambda weighting to validation losses?
        energy_vali_loss_per_epoch_mse.append(avg_energy_loss_mse)
        force_vali_loss_per_epoch_mse.append(avg_force_loss_mse)
        if total_loss_normalization:
            mse_loss = lambda_e / (lambda_e + lambda_f) * avg_energy_loss_mse + lambda_f / (lambda_e + lambda_f) * avg_force_loss_mse
        else:
            mse_loss = lambda_e * avg_energy_loss_mse + lambda_f * avg_force_loss_mse
        total_vali_loss_per_epoch_mse.append(mse_loss)

        energy_vali_loss_per_epoch_mae.append(avg_energy_loss_mae)
        force_vali_loss_per_epoch_mae.append(avg_force_loss_mae)
        if total_loss_normalization:
            mae_loss = lambda_e / (lambda_e + lambda_f) * avg_energy_loss_mae + lambda_f / (lambda_e + lambda_f) * avg_force_loss_mae
        else:
            mae_loss = lambda_e * avg_energy_loss_mae + lambda_f * avg_force_loss_mae
        total_vali_loss_per_epoch_mae.append(mae_loss)

        energy_vali_loss_per_epoch_rmse.append(avg_energy_loss_rmse)
        force_vali_loss_per_epoch_rmse.append(avg_force_loss_rmse)
        if total_loss_normalization:
            rmse_loss = lambda_e / (lambda_e + lambda_f) * avg_energy_loss_rmse + lambda_f / (lambda_e + lambda_f) * avg_force_loss_rmse
        else:
            rmse_loss = lambda_e * avg_energy_loss_rmse + lambda_f * avg_force_loss_rmse
        total_vali_loss_per_epoch_rmse.append(rmse_loss)

        total_validation_mse_losses.append(mse_loss)  
        total_validation_mae_losses.append(mae_loss)
        total_validation_rmse_losses.append(rmse_loss)

        all_losses = [
            total_validation_mse_losses,
            total_validation_mae_losses,
            total_validation_rmse_losses,
        ]
        if loss_metric_validation.upper() == "MSE":
            energy_vali_loss = avg_energy_loss_mse
            force_vali_loss = avg_force_loss_mse
            validation_loss = mse_loss
        elif loss_metric_validation.upper() == "MAE":
            energy_vali_loss = avg_energy_loss_mae
            force_vali_loss = avg_force_loss_mae
            validation_loss = mae_loss
        elif loss_metric_validation.upper() == "RMSE":
            energy_vali_loss = avg_energy_loss_rmse
            force_vali_loss = avg_force_loss_rmse
            validation_loss = rmse_loss
        else:
            raise NotImplementedError(
                f"Validation loss metric '{loss_metric_validation}' not implemented."
            )
        
        logging.info(f"Epoch {epoch} Training Energy Loss ({loss_function_energy.upper()}): {avg_e:.6f}")
        logging.info(f"Epoch {epoch} Training Force Loss ({loss_function_forces.upper()}): {avg_f:.6f}")
        logging.info(f"Epoch {epoch} Total weighted Training Loss: {avg_total:.6f}")
        
        logging.info(f"Epoch {epoch} Validation Energy Loss ({loss_metric_validation.upper()}): {energy_vali_loss:.6f}")
        logging.info(f"Epoch {epoch} Validation Force Loss ({loss_metric_validation.upper()}): {force_vali_loss:.6f}")
        logging.info(f"Epoch {epoch} Total weighted Validation Loss ({loss_metric_validation.upper()}): {validation_loss:.6f}")
        end = time.perf_counter()
        duration = end - start_time
        logging.info(f"Elapsed time since training start: {duration:.2f} seconds")

        #######################################################################################
        ########## Save best model ##########
        #######################################################################################
        if validation_loss < best_loss:
            best_loss = validation_loss
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "loss": validation_loss,
                },
                f"best_model_{modelClass.__name__.lower()}.pt",
            )
            logging.info(f"✅ New best model saved at epoch {epoch}")

        if epoch % evaluate_every == 0 or epoch == num_epochs:
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "loss": avg_total,
                },
                f"current_model_{modelClass.__name__.lower()}.pt",
            )
            logging.info(f"Checkpoint saved at epoch {epoch}")

            # 🔍 Evaluate best model on test set
            logging.info(f"🔎 Evaluating best model on test set after epoch {epoch}...")

            best_checkpoint = torch.load(
                f"best_model_{modelClass.__name__.lower()}.pt", map_location=device
            )
            best_model = modelClass(config_data=config_data).to(device)
            best_model.load_state_dict(best_checkpoint["model_state_dict"])
            if dataset_name.lower() == "md17":
                ELEMENT_TO_IDX = None
            evaluate(best_model, device, test_loader, epoch, plotting=True, ELEMENT_TO_IDX=ELEMENT_TO_IDX, energy_offset = energy_offset)

        if epoch == num_epochs:
            logging.info(
                f"🎯 Training complete. Best total validation loss: {best_loss:.6f}"
            )
            end = time.perf_counter()
            duration = end - start_time
            logging.info(
                f"Training finished in {duration/60:.2f} minutes ({duration:.1f} seconds)"
            )

        #######################################################################################
        ########## early stopping based on all validation losses ##########
        #######################################################################################
        # FIXME: Use weighted combination of energy and force losses for early stopping?
        # Currently, the energy losses are higher in magnitude than force losses, so early stopping is dominated by energy loss trends.
        if epoch > early_stopping_patience:
            for losses in all_losses:
                recent_losses = losses[-early_stopping_patience:]
                if all(
                    abs(recent_losses[i] - recent_losses[i - 1])
                    < early_stopping_threshold
                    for i in range(1, len(recent_losses))
                ):
                    logging.info(
                        f"Early stopping triggered at epoch {epoch} due to minimal improvement in total loss."
                    )
                    end = time.perf_counter()
                    duration = end - start_time
                    logging.info(
                        f"Training finished in {duration/60:.2f} minutes ({duration:.1f} seconds)"
                    )
                    break
        #######################################################################################
        #######################################################################################

    ###############################################################################################
    ############# Save training and validation losses to CSV and plot curves ######################
    ###############################################################################################

    logging.info(
        "Saving training and validation losses to CSV files and plotting curves..."
    )
    # FIXME: currently, the total validation loss but the average training loss is saved
    # this might lead to confusion when making direct comparisons
    # e.g. comparison of plots of training and validation losses is not meaningful
    # this needs to be standardized
    save_loss_data(
        model_type,
        num_epochs,
        energy_train_losses,
        force_train_losses,
        total_train_losses,
        energy_vali_loss_per_epoch_mse,
        force_vali_loss_per_epoch_mse,
        total_vali_loss_per_epoch_mse,
        energy_vali_loss_per_epoch_mae,
        force_vali_loss_per_epoch_mae,
        total_vali_loss_per_epoch_mae,
        energy_vali_loss_per_epoch_rmse,
        force_vali_loss_per_epoch_rmse,
        total_vali_loss_per_epoch_rmse,
        loss_metric_validation,
    )


########################################################################################################################################################################
########################################### main function call #########################################################################################################
########################################################################################################################################################################

if __name__ == "__main__":
    
    """ 
    Main function to either train a new model or evaluate a saved model based on command line arguments. 

    If the --evaluate_model flag is provided, the script loads a saved model from the specified path and evaluates it on a test dataset.
    If the flag is not provided, the script initiates the model training process.
    Args:
        --evaluate_model: Flag to indicate evaluation mode.
        --model_path: Path to the saved model file for evaluation.
        --config_path: Path to the configuration file (YAML or JSON) containing model and training parameters.
    """
    
    if evaluates_model:
        logging.info("Evaluating saved model...")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        script_dir = os.path.dirname(os.path.abspath(__file__))  # folder of this script
        dataset_name = config_data["data"]["dataset_name"]
        version = config_data["data"]["version"]

        if dataset_name.lower() == "md17":
            ELEMENT_TO_IDX = None

            
            md17_solute = config_data["data"]["md17_solute"]
            data_path = config_data["data"]["dataset_path"]
            dataset_size = config_data["data"]["dataset_size"]


            data_path_test = os.path.join(script_dir, f"../../../data/MD17_{dataset_size}_{version}_{md17_solute}_test.pt")
            test_dataset  = torch.load(data_path_test, weights_only=False)

            md17_offsets = pd.read_csv(os.path.join(script_dir, f"../../../data/md17_offsets/max_offsets.csv"))
            energy_offset = md17_offsets.loc[md17_offsets['solute'] == md17_solute, 'max_offset'].values[0]

            

        elif dataset_name.lower() == "a_wps":

            data_path = config_data["data"]["dataset_path"]
            data_raw = torch.load(os.path.join(script_dir, f"../../../{data_path}_test_{version}.pt"), weights_only=False)

            ELEMENTS = sorted({s for mol in data_raw for s in mol["symbols"]})
            ELEMENT_TO_IDX = {el: i for i, el in enumerate(ELEMENTS)}

            test_dataset = MoleculeEnergyDataset(data_raw, ELEMENT_TO_IDX)
            

            energy_offset = 0.0

        test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, collate_fn=collate_molecules)


        
        if model_type.lower() == "peanut_e3nn_mult_equivariant_tp_multschnet":
            modelClass = PeanutModel_E3NN_MultEquivariant_TP_MultSchnet
        else:
            raise NotImplementedError(f"Model type '{model_type}' not implemented.")
        model = modelClass(config_data=config_data).to(device)

 
        checkpoint = torch.load(model_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])

        
        evaluate(model, device, test_loader, 0, plotting=True, ELEMENT_TO_IDX=ELEMENT_TO_IDX, energy_offset=energy_offset)
    else:
        make_model()