"""
This module contains functions to save training and validation losses to CSV files and plot loss curves
"""

import matplotlib.pyplot as plt
import csv


#########################################################################################################################################
################################################ plotting functions #####################################################################
#########################################################################################################################################


def get_scatter_plots_forces_energies(
    model_type, energy_trues, energy_preds, force_trues_flat, force_preds_flat, epoch
):
    # Scatterplots
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    axes[0].scatter(energy_trues, energy_preds, alpha=0.5)
    axes[0].plot(
        [min(energy_trues), max(energy_trues)],
        [min(energy_trues), max(energy_trues)],
        "r--",
    )
    axes[0].set_xlabel("True Energy (per atom)")
    axes[0].set_ylabel("Predicted Energy (per atom)")
    axes[0].set_title("Energy Predictions")

    min_val = min(min(force_trues_flat), min(force_preds_flat))
    max_val = max(max(force_trues_flat), max(force_preds_flat))
    axes[1].scatter(force_trues_flat, force_preds_flat, alpha=0.3, s=10)
    axes[1].plot([min_val, max_val], [min_val, max_val], "r--")
    axes[1].set_xlabel("True Force Components")
    axes[1].set_ylabel("Predicted Force Components")
    axes[1].set_title("Force Predictions")

    plt.tight_layout()
    plt.savefig(f"energy_force_scatter_{model_type}_{epoch}epochs.png")
    plt.close()


def get_loss_metrices_barplot(
    model_type,
    avg_energy_loss_mse,
    avg_force_loss_mse,
    avg_energy_loss_mae,
    avg_force_loss_mae,
    avg_energy_loss_rmse,
    avg_force_loss_rmse,
    epoch,
):
    # --- Additional Bar Plots for MSE / MAE / RMSE ---
    fig2, axes2 = plt.subplots(1, 2, figsize=(12, 6))

    # ----- ENERGY BARPLOT -----
    metrics_energy = [avg_energy_loss_mse, avg_energy_loss_mae, avg_energy_loss_rmse]
    metrics_force = [avg_force_loss_mse, avg_force_loss_mae, avg_force_loss_rmse]
    labels = ["MSE", "MAE", "RMSE"]

    with open(f"energy_metrics_epoch_{epoch}.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Metric", "Value_Energy", "Value_Force"])
        for name, value_e, value_f in zip(labels, metrics_energy, metrics_force):
            writer.writerow([name, value_e, value_f])

    bars_energy = axes2[0].bar(labels, metrics_energy)
    axes2[0].set_ylabel("Error")
    axes2[0].set_title("Energy Errors")
    axes2[0].grid(axis="y", linestyle="--", alpha=0.5)

    # Add labels
    for bar in bars_energy:
        height = bar.get_height()
        axes2[0].annotate(
            f"{height:.2f}",
            xy=(
                bar.get_x() + bar.get_width() / 2,
                height / 2,
            ),  # midpoint of the bar in Y
            ha="center",
            va="center",
            color="white",  # on top of the bar
            rotation=90,
            fontsize=16,
            fontweight="bold",
        )

    # ----- FORCE BARPLOT -----

    bars_force = axes2[1].bar(labels, metrics_force)
    axes2[1].set_ylabel("Error")
    axes2[1].set_title("Force Errors")
    axes2[1].grid(axis="y", linestyle="--", alpha=0.5)

    # Add labels
    for bar in bars_force:
        height = bar.get_height()
        axes2[1].annotate(
            f"{height:.2f}",
            xy=(
                bar.get_x() + bar.get_width() / 2,
                height / 2,
            ),  # midpoint of the bar in Y
            ha="center",
            va="center",
            color="white",  # on top of the bar
            rotation=90,
            fontsize=16,
            fontweight="bold",
        )

    plt.tight_layout()
    plt.savefig(f"energy_force_validation_loss_{model_type}_{epoch}epochs.png")
    plt.close()



def plot_loss_curves(
    model_type,
    energy_losses,
    force_losses,
    total_losses,
    num_epochs,
    loss_metric=None,
    loss_type="training",
):
    plot_start = 1

    plt.figure(figsize=(10, 5))
    plt.plot(
        range(plot_start + 1, num_epochs + 1),
        energy_losses[plot_start:],
        label="Energy Loss",
    )
    plt.plot(
        range(plot_start + 1, num_epochs + 1),
        force_losses[plot_start:],
        label="Force Loss",
    )
    plt.plot(
        range(plot_start + 1, num_epochs + 1),
        total_losses[plot_start:],
        label="Total weighted Loss",
        linestyle="--",
    )
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(f"{loss_type.capitalize()} Losses for {model_type} Model")
    plt.legend()
    plt.grid(True)
    plt.savefig(f"{model_type}_{loss_type}_{loss_metric}_loss_over_epochs.png")
    plt.close()



def save_loss_data(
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
):
    """
    Saves training and validation losses to CSV files and generates loss plots.
    """

    # -----------------------------
    # Helper to write any CSV file
    # -----------------------------
    def write_csv(csv_path, header, rows):
        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            writer.writerows(rows)

    # -----------------------------
    # Training losses
    # -----------------------------
    csv_path = f"training_losses_{model_type.lower()}.csv"
    training_rows = [
        [
            epoch,
            energy_train_losses[epoch - 1],
            force_train_losses[epoch - 1],
            total_train_losses[epoch - 1],
        ]
        for epoch in range(1, num_epochs + 1)
    ]
    write_csv(
        csv_path,
        ["epoch", "energy_train_loss", "force_train_loss", "total_train_loss"],
        training_rows,
    )

    # -----------------------------
    # Validation losses (MSE)
    # -----------------------------
    csv_path = f"validation_losses_mse_{model_type.lower()}.csv"
    mse_rows = [
        [
            epoch,
            energy_vali_loss_per_epoch_mse[epoch - 1],
            force_vali_loss_per_epoch_mse[epoch - 1],
            total_vali_loss_per_epoch_mse[epoch - 1],
        ]
        for epoch in range(1, num_epochs + 1)
    ]
    write_csv(
        csv_path,
        [
            "epoch",
            "energy_validation_loss_mse",
            "force_validation_loss_mse",
            "total_validation_loss_mse",
        ],
        mse_rows,
    )

    # -----------------------------
    # Validation losses (MAE)
    # -----------------------------
    csv_path = f"validation_losses_mae_{model_type.lower()}.csv"
    mae_rows = [
        [
            epoch,
            energy_vali_loss_per_epoch_mae[epoch - 1],
            force_vali_loss_per_epoch_mae[epoch - 1],
            total_vali_loss_per_epoch_mae[epoch - 1],
        ]
        for epoch in range(1, num_epochs + 1)
    ]
    write_csv(
        csv_path,
        [
            "epoch",
            "energy_validation_loss_mae",
            "force_validation_loss_mae",
            "total_validation_loss_mae",
        ],
        mae_rows,
    )

    # -----------------------------
    # Validation losses (RMSE)
    # -----------------------------
    csv_path = f"validation_losses_rmse_{model_type.lower()}.csv"
    rmse_rows = [
        [
            epoch,
            energy_vali_loss_per_epoch_rmse[epoch - 1],
            force_vali_loss_per_epoch_rmse[epoch - 1],
            total_vali_loss_per_epoch_rmse[epoch - 1],
        ]
        for epoch in range(1, num_epochs + 1)
    ]
    write_csv(
        csv_path,
        [
            "epoch",
            "energy_validation_loss_rmse",
            "force_validation_loss_rmse",
            "total_validation_loss_rmse",
        ],
        rmse_rows,
    )

    # -----------------------------
    # Plot curves
    # -----------------------------
    plot_loss_curves(
        model_type,
        energy_train_losses,
        force_train_losses,
        total_train_losses,
        num_epochs,
        loss_metric=None,
        loss_type="training",
    )

    metric = loss_metric_validation.upper()
    if metric == "MSE":
        plot_loss_curves(
            model_type,
            energy_vali_loss_per_epoch_mse,
            force_vali_loss_per_epoch_mse,
            total_vali_loss_per_epoch_mse,
            num_epochs,
            loss_metric="MSE",
            loss_type="validation",
        )
    elif metric == "MAE":
        plot_loss_curves(
            model_type,
            energy_vali_loss_per_epoch_mae,
            force_vali_loss_per_epoch_mae,
            total_vali_loss_per_epoch_mae,
            num_epochs,
            loss_metric="MAE",
            loss_type="validation",
        )
    elif metric == "RMSE":
        plot_loss_curves(
            model_type,
            energy_vali_loss_per_epoch_rmse,
            force_vali_loss_per_epoch_rmse,
            total_vali_loss_per_epoch_rmse,
            num_epochs,
            loss_metric="RMSE",
            loss_type="validation",
        )


#########################################################################################################################################
############################ end save loss data to csv file #############################################################################
