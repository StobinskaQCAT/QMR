import argparse
import matplotlib.pyplot as plt
import numpy as np
import pickle
from typing import List
import yaml
import copy

from Reservoir import Reservoir
from DataLoader import DataLoader
from utils import nmse, linear_prediction


def parse_args():
    parser = argparse.ArgumentParser(description="Arguments for the run")

    # parser.add_argument("--config_file", type=str, help="Path to the config file")
    parser.add_argument("--output_dir", type=str, help="Path of the output directory")
    args = parser.parse_args()
    return args


def main():
    """
    Main function to execute the quantum reservoir experiment.

    This function parses command-line arguments to get the output directory,
    loads the configuration file, and executes the reservoir experiment
    by training and testing the model on generated data. It also performs
    linear regression, plots the results, and saves relevant data and plots
    to the specified output directory.

    The main steps include:
    - Parsing arguments to get the output directory path.
    - Loading the configuration from 'config.yaml' in the output directory.
    - Extracting experiment parameters from the configuration.
    - Initializing the DataLoader and Reservoir objects.
    - Collecting training and testing data over multiple reservoir runs.
    - Training the reservoir model and making predictions.
    - Performing linear regression for comparison.
    - Plotting the true and predicted values, as well as reservoir state information.
    - Saving the output history, reservoir states, and other data to files.
    """

    inputs = parse_args()

    # load the config file
    output_dir: str = inputs.output_dir
    config_file = f"{output_dir}/config.yaml"

    print("Reading the config file.")

    with open(config_file, "r") as file:
        config = yaml.safe_load(file)

    experiment = config["data_config"]["experiment"]
    run_num = config["data_config"]["run_num"]
    data_length = config["data_config"]["data_length"]
    split_ratio = config["data_config"]["split_ratio"]
    forecast_length = config["data_config"]["forecast_length"]

    if "_" in experiment and "narma" not in experiment:
        lag = np.abs(int(experiment.split("_")[-1]))
    else:
        lag = 0

    print(f"Preparing the data loader for {experiment} task.")

    dl = DataLoader(experiment)

    x_train_all = []
    x_test_all = []
    y_train_true = []
    y_test_true = []
    y_train_predicted = []
    y_test_predicted = []

    # gather the statistics from few different reservoirs
    for repetition in range(run_num):
        print()
        print(f"Repetition {repetition}")

        (x_train, y_train), (x_test, y_test), y_forecast = dl(
            data_length, split_ratio, forecast_length
        )

        # print(f"x_train: {x_train[:5]}")

        print("Initializing the reservoir.")
        r = Reservoir(config_file=config_file)

        # print(r.circuit.memristor_params)
        # print(r.output_history)
        # print(r.memristor_history)
        # print(r.linear_layer)

        print("Warming up the reservoir.")
        r.warmup(x_train[: r.warmup_time])

        #######################
        # TRAINING AND TESTING
        #######################

        x_train_all.append(copy.deepcopy(x_train))
        x_test_all.append(copy.deepcopy(x_test))
        y_train_true.append(copy.deepcopy(y_train[r.warmup_time :]))
        y_test_true.append(copy.deepcopy(y_test))

        print("Training the reservoir.")
        y_train_predicted.append(
            copy.deepcopy(
                r.predict(
                    inputs=x_train[r.warmup_time :],
                    train=True,
                    targets=y_train[r.warmup_time :],
                )
            )
        )

        # print(y_train_predicted[-1].shape)

        # print(y_train_predicted[-1].shape)

        print("Testing the reservoir.")
        y_test_predicted.append(copy.deepcopy(r.predict(inputs=x_test, train=False)))

        # print(y_test_predicted[-1].shape)

        print("Forecasting the reservoir.")
        r.forecast(x_test[-1], N=forecast_length)

        ######################
        # LINEAR REGRESSION (LR)
        ######################

        print("Performing linear regression.")
        y_lr_predicted, lr_nmse = linear_prediction(
            x_train[r.warmup_time :], x_test, y_train[r.warmup_time :], y_test
        )

        ######################
        # PLOTTING
        ######################

        print("Plotting the results.")

        fig, ax = plt.subplots(3, 1, figsize=(10, 5))

        ############
        # upper plot
        ############

        ax[0].plot(
            [*y_train, *y_test, *y_forecast],
            c="tab:blue",
            label="Truth",
            alpha=0.5,
            ls="solid",
        )
        ax[0].plot(
            range(
                r.warmup_time,
                len(r.prediction()) + r.warmup_time - forecast_length,
            ),
            r.prediction()[:-forecast_length],
            c="tab:orange",
            label="Prediction",
            alpha=0.5,
            ls="solid",
            lw=1,
            marker=".",
            markeredgecolor="none",
            markersize=7,
        )

        ax[0].plot(
            range(
                len(r.prediction()) + r.warmup_time - forecast_length,
                len(r.prediction()) + r.warmup_time,
            ),
            r.prediction()[-forecast_length:],
            c="tab:green",
            label="Forecast",
            alpha=0.5,
            ls="solid",
            lw=1,
            marker=".",
            markeredgecolor="none",
            markersize=7,
        )

        ax[0].axvline(
            int(data_length * split_ratio) - lag, c="tab:red", ls="--", alpha=0.5
        )
        ax[0].axvline(r.warmup_time, c="tab:red", ls="--", alpha=0.5)
        ax[0].axvline(data_length - lag, c="tab:red", ls="--", alpha=0.5)

        # ax[0].set_xlim(900, 1100)

        ax[1].plot(
            [*y_train, *y_test, *y_forecast], c="tab:blue", alpha=0.5, ls="solid"
        )
        ax[1].plot(
            range(r.warmup_time, len(r.prediction()) - forecast_length + r.warmup_time),
            y_lr_predicted,
            c="tab:purple",
            label="LR Prediction",
            alpha=0.5,
            ls="solid",
            lw=1,
            marker=".",
            markeredgecolor="none",
            markersize=7,
        )
        ax[1].axvline(
            int(data_length * split_ratio) - lag, c="tab:red", ls="--", alpha=0.5
        )
        ax[1].axvline(r.warmup_time, c="tab:red", ls="--", alpha=0.5)
        ax[1].axvline(data_length - lag, c="tab:red", ls="--", alpha=0.5)

        # ax[1].set_xlim(0, 500)

        ############
        # lower plot
        ############

        y = np.array([*y_train, *y_test])

        # print(y[r.warmup_time :].shape, r.prediction().shape)
        # print((y[r.warmup_time :] - r.prediction()[:, 0]).shape)

        hist_range = (
            min(
                *(y[r.warmup_time :] - r.prediction()[:-forecast_length, 0]),
                *(y[r.warmup_time :] - y_lr_predicted[:, 0]),
            ),
            max(
                *(y[r.warmup_time :] - r.prediction()[:-forecast_length, 0]),
                *(y[r.warmup_time :] - y_lr_predicted[:, 0]),
            ),
        )
        ax[2].hist(
            y[r.warmup_time :] - r.prediction()[:-forecast_length, 0],
            color="tab:orange",
            alpha=0.5,
            bins=np.linspace(*hist_range, num=50, endpoint=True),
        )
        ax[2].hist(
            y[r.warmup_time :] - y_lr_predicted[:, 0],
            color="tab:purple",
            alpha=0.5,
            bins=np.linspace(*hist_range, num=50, endpoint=True),
        )

        # # plt.xlim(500, 600)

        # nmse_baseline = nmse(
        #     np.array([*y_train_true[-1], *y_test_true[-1]]),
        #     np.mean([*y_train_true[-1], *y_test_true[-1]], keepdims=True),
        # )

        ax[0].set_xticks([])

        ax[0].set_title(
            f"MSE_train = {nmse(y_train_true[-1], y_train_predicted[-1]):.3e}, "
            + f"MSE_test = {nmse(y_test_true[-1], y_test_predicted[-1]):.3e}, "
            + f"MSE_LR = {lr_nmse:.3e}"
        )
        ax[0].set_ylabel("Data value")
        ax[1].set_ylabel("Data value")
        ax[2].set_ylabel("Value count")

        ax[2].set_xlabel("Prediction error")

        handles, labels = [], []
        for i in range(3):
            handle, label = ax[i].get_legend_handles_labels()
            handles.extend(handle)
            labels.extend(label)
        ax[2].legend(handles, labels, loc="upper right", ncol=4, fancybox=True)

        plt.tight_layout()
        plt.savefig(f"{output_dir}/prediction_{repetition}.png", dpi=300)
        plt.clf()

        ################
        # OUTPUT HISTORY
        ################

        fig, ax = plt.subplots(2, 1, figsize=(8, 4))

        ax[0].plot(r.output_history, alpha=0.5)
        # plt.xlim(-1, 50)
        # plt.legend()

        for k in range(r.circuit.memristors_series):
            for l in range(r.circuit.memristors_paralel):
                ax[1].plot(
                    # np.arange(-r.warmup_time, data_length - 2 * data_lag),
                    np.array(np.arcsin(np.sqrt(r.memristor_history)) * 2)[:, k, l],
                    label="Reservoir" if (k == 0 and l == 0) else None,
                    ls="solid",
                    color="tab:green" if k == 0 else "tab:red",
                    alpha=0.2,
                )
        ax[1].axvline(
            int(data_length * split_ratio) - lag, c="tab:red", ls="--", alpha=0.5
        )
        ax[1].axvline(r.warmup_time, c="tab:red", ls="--", alpha=0.5)
        ax[1].axvline(data_length - lag, c="tab:red", ls="--", alpha=0.5)

        plt.tight_layout()
        plt.savefig(f"{output_dir}/output_history_{repetition}.png", dpi=300)

        plt.clf()

        ###############
        # SCATTER PLOT
        ###############

        fig, ax = plt.subplots(1, 2, sharey=True, figsize=(10, 5))

        x_min = min(
            min(r.prediction()[:-forecast_length]),
            min([*y_train, *y_test][r.warmup_time :]),
            min(y_lr_predicted[:]),
        )

        x_max = max(
            max(r.prediction()[:-forecast_length]),
            max([*y_train, *y_test][r.warmup_time :]),
            max(y_lr_predicted[:]),
        )
        xx = np.linspace(x_min * 0.95, x_max * 1.1, 100)

        ax[0].plot(
            xx,
            xx,
            c="black",
            label="Truth",
            ls="solid",
            alpha=0.5,
        )

        ax[1].plot(
            xx,
            xx,
            c="black",
            ls="solid",
            alpha=0.5,
        )

        ax[0].scatter(
            [*y_train, *y_test][r.warmup_time :],
            r.prediction()[:-forecast_length],
            c="tab:orange",
            label="Memristor",
            alpha=0.6,
            marker=".",
            edgecolors="none",
            s=20,
        )
        ax[1].scatter(
            [*y_train, *y_test][r.warmup_time :],
            y_lr_predicted[:],
            c="tab:purple",
            label="LR",
            alpha=0.6,
            marker=".",
            edgecolors="none",
            s=20,
        )

        ax[0].plot(
            [*y_train, *y_test][r.warmup_time :],
            r.prediction()[:-forecast_length],
            c="tab:orange",
            alpha=0.2,
            ls="solid",
            lw=1,
        )

        ax[1].plot(
            [*y_train, *y_test][r.warmup_time :],
            y_lr_predicted[:],
            c="tab:purple",
            alpha=0.2,
            ls="solid",
            lw=1,
        )

        ax[0].set_xlabel("True value")
        ax[1].set_xlabel("True value")

        ax[0].set_ylabel("Predicted value")

        fig.legend(loc="lower right", bbox_to_anchor=(0.9, 0.1))

        plt.tight_layout()

        plt.savefig(f"{output_dir}/correlation_1.png", dpi=300)

        plt.clf()

        ###########
        # SCATTER 2
        ###########

        fig, ax = plt.subplots(1, 4, sharey=True, figsize=(15, 5), sharex=True)

        ax[0].scatter(
            [*y_train, *y_test][r.warmup_time : -1],
            [*y_train, *y_test][r.warmup_time + 1 :],
            c="tab:blue",
            label="Truth",
            alpha=0.6,
            marker=".",
            edgecolors="none",
            s=20,
        )

        ax[1].scatter(
            r.prediction()[: -1 - forecast_length],
            r.prediction()[1:-forecast_length],
            c="tab:orange",
            label="Memristor",
            alpha=0.6,
            marker=".",
            edgecolors="none",
            s=20,
        )

        ax[2].scatter(
            r.prediction()[-forecast_length:-1],
            r.prediction()[1 - forecast_length :],
            c="tab:green",
            label="Forecast",
            alpha=0.6,
            marker=".",
            edgecolors="none",
            s=20,
        )

        ax[3].scatter(
            y_lr_predicted[:-1],
            y_lr_predicted[1:],
            c="tab:purple",
            label="LR",
            alpha=0.6,
            marker=".",
            edgecolors="none",
            s=20,
        )

        ax[0].set_xlabel("$x_{t}$")
        ax[1].set_xlabel("$x_{t}$")
        ax[2].set_xlabel("$x_{t}$")
        ax[3].set_xlabel("$x_{t}$")

        ax[0].set_ylabel("$x_{t+1}$")

        ax[0].legend()
        ax[1].legend()
        ax[2].legend()
        ax[3].legend()

        # fig.legend(loc="lower right", bbox_to_anchor=(0.9, 0.1))

        plt.tight_layout()

        plt.savefig(f"{output_dir}/correlation_2.png", dpi=300)
        plt.clf()

        ###########
        # SCATTER 3
        ###########

        def multiple_correlation(data, name):
            N = 3
            fig, ax = plt.subplots(N, N, figsize=(12, 10), sharex=True, sharey=True)

            colors_0 = np.linspace(0, 1, len(data))

            ax[0, 0].scatter(
                data[:],
                data[:],
                c=colors_0,
                cmap="viridis",
                marker="o",
                s=2,
                # alpha=0.1,
                edgecolors="none",
            )

            for lag in range(1, N**2):
                colors = np.linspace(0, 1, len(data) - lag)

                ax[lag // N, lag % N].scatter(
                    data[:-lag],
                    data[lag:],
                    c=colors,
                    cmap="viridis",
                    marker="o",
                    s=2,
                    edgecolors="none",
                )

            fig.subplots_adjust(right=0.8)
            cbar_ax = fig.add_axes([0.85, 0.15, 0.05, 0.7])
            fig.colorbar(
                ax[0, 0].collections[0],
                cax=cbar_ax,
            )

            plt.savefig(
                f"{output_dir}/correlation_3_{name}.png", dpi=300, bbox_inches="tight"
            )
            plt.clf()

        # multiple_correlation([*y_train, *y_test], "true")

        # multiple_correlation(r.prediction(), "mem")

        # multiple_correlation(y_lr_predicted, "lr")

        ###########

        with open(f"{output_dir}/sim_counts.pkl", "wb") as pickle_file:
            pickle.dump(r.output_history, pickle_file)

        with open(f"{output_dir}/sim_phases.pkl", "wb") as pickle_file:
            pickle.dump(np.arcsin(np.sqrt(r.memristor_history)) * 2, pickle_file)

        # print(r.linear_layer)

        #############
        # SAVING
        #############

        print("Saving the results.")

        with open(f"{output_dir}/data.pkl", "wb") as pickle_file:
            pickle.dump(
                [
                    r.output_history,
                    x_train_all,
                    x_test_all,
                    y_train_true,
                    y_train_predicted,
                    y_test_true,
                    y_test_predicted,
                ],
                pickle_file,
            )


if __name__ == "__main__":
    main()
