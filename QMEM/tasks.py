# Definition of tasks used for the experiments

import numpy as np
from typing import Tuple
import contextlib


@contextlib.contextmanager
def temp_seed(seed):
    """Set the seed for reproducibility"""
    state = np.random.get_state()
    np.random.seed(seed)
    try:
        yield
    finally:
        np.random.set_state(state)


def second_order_task(
    length: int, split: float = 0.5, forecast_length: int = 100, seed: int | None = None
) -> Tuple[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray], np.ndarray]:
    """
    Generate data for the second-order NARMA task.

    Args:
        length (int): Length of the signal.
        split (float, optional): Split between train and test. Defaults to 0.5.
        forecast_length (int, optional): Length of the forecast. Defaults to 100.
        seed (int, optional): Seed for the random number generator. Defaults to None.

    Returns:
        Tuple[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray], np.ndarray]:
            Train and test input data (u) and output data (y) with forecast
    """
    washout = 0
    initial_conditions = [0.25, 0.25]

    if seed is not None:
        with temp_seed(seed):
            u = np.random.rand(length + washout + forecast_length) / 2
    else:
        u = np.random.rand(length + washout + forecast_length) / 2

    u = np.loadtxt("../data/NARMA_input.txt", dtype=float)

    y = initial_conditions[:]

    for ut in u:
        y.append(0.4 * y[-1] + 0.4 * y[-1] * y[-2] + 0.6 * ut**3 + 0.1)

    y = np.array(y[2 + washout :])

    train_length = int(length * split)

    return (
        (u[washout : train_length + washout], y[:train_length]),
        (
            u[train_length + washout : length + washout],
            y[train_length:length],
        ),
        y[length : length + forecast_length],
    )


def generate_narma_data(
    length: int,
    depth: int,
    split: float = 0.5,
    forecast_length: int = 100,
    seed: int | None = None,
) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray], np.ndarray]:
    """
    Generate NARMA data with given depth and split.

    Args:
        length (int): length of the signal
        depth (int): depth of the model
        split (float, optional): split between train and test. Defaults to 0.5.
        forecast_length (int, optional): length of the forecast. Defaults to 100.
        seed (int, optional): seed for the random number generator. Defaults to None.

    Returns:
        tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray], np.ndarray]:
            train and test input data (u) and output data (y)
    """
    washout = 10

    if seed is not None:
        np.random.seed(seed)

    inputs = np.random.rand(length + washout + forecast_length) / 2
    outputs = np.random.rand(depth) / 2
    outputs = outputs.tolist()

    for t, input_ in enumerate(inputs):
        outputs.append(
            0.3 * outputs[-1]
            + 0.05 * outputs[-1] * np.sum(outputs[-1:-depth:-1])
            + 1.5 * input_ * inputs[t - depth + 1]
            + 0.1
        )

    outputs = np.array(outputs[depth + washout :])

    train_len = int(length * split)

    return (
        (inputs[washout : train_len + washout], outputs[:train_len]),
        (inputs[train_len + washout : length + washout], outputs[train_len:length]),
        outputs[length : length + forecast_length],
    )


def generate_quadratic_data(
    length: int, split: float = 0.5, forecast_length: int = 100
) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray], np.ndarray]:
    """
    Generate a quadratic function and split it into train and test data

    Args:
        length (int): Length of the signal
        split (float): Split between train and test. Defaults to 0.5.
        forecast_length (int): Length of the forecast. Defaults to 100.

    Returns:
        tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray], np.ndarray]:
            Train and test input data (x) and output data (y) and forecast
    """
    x_values = np.linspace(0, 1, length + forecast_length)
    train_split = int(length * split)
    x_train, x_test = x_values[:train_split], x_values[train_split:length]
    y_train, y_test = x_train**2, x_test**2
    y_forecast = x_values[length : length + forecast_length] ** 2
    return (x_train, y_train), (x_test, y_test), y_forecast


# archived function
# def sunspots(length: int) -> np.ndarray:
#     df = pd.read_csv("data/monthly-sunspots.csv")

#     spots = df["Sunspots"].to_numpy()
#     spots /= np.max(spots)

#     return spots[:length]
