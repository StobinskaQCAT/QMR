from typing import List, Tuple
import numpy as np
from itertools import product


def make_virtual_nodes(
    x: List[List[float]] | np.ndarray, t: int, add_bias=False
) -> List[List[float]] | np.ndarray:
    """
    Extend the original reservoir x by appending previous
    T reservoirs states.
    Idea from [Jonh Moon, Wen Ma, Jong Hoon Shin, et al., 2019]
    |x_1|
    |x_2|                 |   x_2 x_1   |
    |.  |    ----->       |   x_3 x_2   |
    |.  |    ----->       |      .      |
    |.  |                 |      .      |
    |x_n|                 | x_n x_{n-1} |

    :param x: original vector
    :param t: how much x should be extended
    :param add_bias: whether to add bias term
    """

    if t == 0:
        return x
    else:
        y = []

        for i in range(t - 1, len(x)):
            tmp = []
            for j in range(i, i - t, -1):
                tmp.extend(x[j])
            if add_bias:
                tmp.append(1)
            y.append(tmp)

        return np.array(y)


def linear_regression(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """
    Return an optimal vector of linear regression between x and y; method based
    on Moore-Penrose inverse of a matrix; eventually it can be
    too slow if the system is too big
    TODO: write an analog version but with one layer neural network
    """

    x_T = np.moveaxis(x, -1, -2)  # transpose the input data
    y = np.expand_dims(np.transpose(y), -1)  # change target from row to column

    # regularization strength
    lam = 0

    # print(np.array(x_T).shape)
    # print(np.array(y).shape)

    vec = np.matmul(
        np.matmul(
            np.linalg.pinv(
                np.matmul(x_T, x).astype("float") + lam * np.eye(x.shape[1])
            ),
            x_T,
        ),
        y,
    )

    # print(vec.shape)
    # print("\n")

    return vec


def nmse(y_true: np.ndarray, y_predicted: np.ndarray) -> float:
    """
    Calculate the normalized mean squared error between the true data_from_the_file
    and predicted data; used in other papers like
    [AF Atiya, AG Parlos, 2000] or [Du C, Cai F, et al., 2017]
    """

    # get rid of additional dimensions
    y_true = np.squeeze(y_true)
    y_predicted = np.squeeze(y_predicted)

    return np.mean((y_true - y_predicted) ** 2, axis=0)  # / np.mean(y_true ** 2)


def linear_prediction(
    x_train: np.ndarray,
    x_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    virtual_nodes=1,
    eps=0,
) -> Tuple[float, float]:
    """
    Get the linear prediction of the test data given the training data. Using
    only the input data $s_k$, and optionally virual nodes can be added
    """

    # x_train = x_train + eps * (2 * np.random.random(*x_train.shape) - 1) * x_train
    # x_test = x_test + eps * (2 * np.random.random(*x_test.shape) - 1) * x_test

    # create a matrix with elements used in linear prediction
    # simple way - x and 1
    # fair way - x, \sqrt{1-x^2}, 1
    lr_matrix = np.stack(
        [
            x_train,
            np.sqrt(1.0 - x_train.astype("float") ** 2),
            # np.sqrt(x_train.astype('float')),
            np.ones(x_train.shape),
        ],
        axis=0,
    ).transpose()
    lr_matrix = make_virtual_nodes(lr_matrix, virtual_nodes)
    w = linear_regression(lr_matrix, y_train)  # optimal vector for train data

    # analyse the
    all_x = np.array([*x_train, *x_test])
    all_lr_matrix = np.stack(
        [
            all_x,
            np.sqrt(1.0 - all_x.astype("float") ** 2),
            # np.sqrt(all_x.astype('float')),
            np.ones(all_x.shape),
        ]
    ).transpose()
    all_lr_matrix = make_virtual_nodes(all_lr_matrix, virtual_nodes)

    y_lr_predicted = np.matmul(all_lr_matrix, w)

    lr_nmse = nmse(y_test.T, y_lr_predicted[..., -len(y_test) :, :])
    # lr_nmse = nmse(y_train,
    #                y_lr_predicted[..., :len(y_train), :].transpose())

    return y_lr_predicted, lr_nmse


def generate_sequences(paralel, series, skip_connection=False):
    """
    Generate all sequences of length 2n consisting of non-negative integers,
    where the sum of the elements in each sequence is at most n. It represents all
    the possible outputs of the memristor network.

    Args:
        n (int): The input integer determining the length of the sequences and the sum constraint.

    Returns:
        list of tuples: A list of all valid sequences.
    """

    # Get the number of individual modules
    n = paralel

    if n < 0:
        raise ValueError("n must be a non-negative integer.")

    # Generate all possible sequences of length 2n with elements in range [0, n]
    all_sequences = product(range(n + 1), repeat=(2 + skip_connection) * n)

    # Filter sequences to ensure the sum of elements is at most n
    valid_sequences = [seq for seq in all_sequences if sum(seq) <= n]

    return valid_sequences
