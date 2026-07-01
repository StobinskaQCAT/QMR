from typing import Tuple
from scipy.special import jv
from scipy import signal
import numpy as np
import pandas as pd
import contextlib
from reservoirpy.datasets import mackey_glass, santafe_laser
from tasks import *


class DataLoader:
    """
    Prepare the data for training and testing.

    The DataLoader class is a versatile tool for generating and preparing various types of data
    for training and testing. It is designed to be used with the Reservoir class for training an
    RNN.

    The class provides methods for generating signals such as sinusoidal, sawtooth, bessel, and
    quadratic signals. It also provides methods for splitting the generated signal into training
    and test datasets.

    The class can be used to prepare data for both regression and classification tasks.

    TODO: add a Lagrange polynomials for IPC calculation; this can help
    https://stackoverflow.com/questions/28965734/general-bars-and-stars
    """

    def __init__(self, data_type: str) -> None:
        """
        Initialize the DataLoader with a specific data type.

        Parameters
        ----------
        data_type : str
            The type of data to be prepared.

        Returns
        -------
        None
        """
        self.data_type = data_type  # Store the data type for data preparation

    def __call__(
        self, length: int, split: float = 0.5, forecast_length: int = 100
    ) -> Tuple[
        Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray], np.ndarray
    ]:
        """
        Load the data and split it into training and test datasets.

        Parameters
        ----------
        length : int
            Length of the signal.
        split : float, optional
            Proportion of data to be used for training, by default 0.5.

        Returns
        -------
        Tuple[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray], np.ndarray]:
            A tuple containing training, test and forecast data, respectively.
        """

        if self.data_type == "quadratic_long":
            # Quadratic task
            return generate_quadratic_data(length, split, forecast_length)

        elif self.data_type.startswith("narma_"):
            # Narma task
            depth = int(self.data_type.split("_")[-1])
            if depth == 2:
                return second_order_task(length, split, forecast_length)
            else:
                return generate_narma_data(length, depth, split, forecast_length)

        else:
            # Get the lag from the name of the experiment
            # Positive lag means we want to predict the past
            # Negative lag means we want to predict the future
            lag = int(self.data_type.split("_")[-1])

            # Other tasks (simples)
            return self.signal_prep(length, split, lag, forecast_length)

    def signal_prep(
        self,
        length: int,
        split: float,
        lag: int = 0,
        forecast_length: int = 100,
        periods_number: int = 10,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Prepare the training and test dataset

        Parameters
        ----------
        length : int
            Length of the signal
        split : float
            Split between train and test
        forecast_length : int, optional
            Length of the forecast. Defaults to 100.
        periods_number : int, optional
            Number of periods in the signal. Defaults to 10.

        Returns
        -------
        Tuple[np.ndarray, np.ndarray]
            Train, test and forecast data
        """
        t = np.linspace(0, periods_number * np.pi, length + forecast_length)

        if self.data_type.startswith("sin-square"):
            # Sinusoidal signal squared
            sig = np.sin(t) ** 2
        elif self.data_type.startswith("sine"):
            # Sinusoidal signal
            sig = np.sin(10 * t) + 1
        elif self.data_type.startswith("sawtooth"):
            # Sawtooth signal
            sig = np.abs(signal.sawtooth(t, 0.5))
        elif self.data_type.startswith("bessel"):
            # Bessel function squared
            sig = jv(1, t) ** 2
        elif self.data_type.startswith("quadratic"):
            # Quadratic signal
            sig = t**2
        elif self.data_type.startswith("crazy-sine"):
            # Crazy sine signal
            sig = (np.sin(t) ** 2) * (2 - t) ** 2
        elif self.data_type.startswith("random"):
            # Random signal
            sig = np.random.rand(length + forecast_length)
        elif self.data_type.startswith("mackey-glass"):
            # Mackey-Glass signal
            sig = np.reshape(
                mackey_glass(
                    length + forecast_length,
                    tau=16,
                    a=0.2,
                    b=0.1,
                    n=10,
                    x0=1.2,
                    h=1.0,
                    seed=np.random.randint(0, 1000),
                    # seed=42,
                ),
                -1,
            )
            # sig = np.loadtxt("../data/MG_input.txt", dtype=float)
            # sig = np.array(sig)[:400]
        elif self.data_type.startswith("santafe_laser"):
            # santafe-laser signal
            start_point = np.random.randint(0, 10000 - length - forecast_length)
            # start_point = 1000
            sig = np.reshape(santafe_laser(), -1)[
                start_point : start_point + length + forecast_length
            ]
            # sig = np.loadtxt("../data/SF_input.txt", dtype=float)
        else:
            raise ValueError("This experiment is not supported yet")

        # Normalize the signal between 0 and 1
        sig = sig / np.max(sig)
        # sig = (sig - np.min(sig)) / (np.max(sig) - np.min(sig))  # normalize

        # Invert the signal
        # sig = 1-sig

        # Split the signal into train and test
        train = int(length * split)

        # Shift the signal by the lag
        if lag > 0:
            return (
                (sig[lag:train], sig[: train - lag]),
                (
                    sig[train:length],
                    sig[train - lag : length - lag],
                ),
                sig[length - lag :],
            )
        elif lag < 0:
            return (
                (sig[: train + lag], sig[-lag:train]),
                (
                    sig[train + lag : length + lag],
                    sig[train:length],
                ),
                sig[length:],
            )

        elif lag == 0:
            return (
                (sig[:train], sig[:train]),
                (sig[train:length], sig[train:length]),
                sig[length:],
            )
