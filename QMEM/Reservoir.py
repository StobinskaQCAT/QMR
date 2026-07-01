from typing import List, Any
import yaml
import copy

import numpy as np
from numpy import ndarray, dtype, floating
from numpy._typing import _64Bit
from strawberryfields import Program, Engine
from strawberryfields.ops import Ket, BSgate, Rgate

from utils import make_virtual_nodes, linear_regression, generate_sequences

from Circuit import Circuit


class Reservoir:
    """
    Quantum Reservoir algorithm with memristor
    """

    def __init__(self, config_file="config.yaml") -> None:
        """
        Initialize the Reservoir object with specified parameters.

        Args:
            num_of_modes (int): Number of modes in the circuit; should be divisible by 3.
            multiplexing (int): Number of multiplexing used.
            warmup_time (int): The warmup time before the train data is analyzed.
            interferometers_epsilon (float): The randomness level of the interferometers.
            update_rule (int): Rule for updating the memristor values.
            enc (int): The type of amplitude encoding.
            state_preparation (array): Parameters of the preparation process.
            state_tomography (array): Parameters of the tomography process.

        Returns:
            None
        """
        self.circuit = Circuit(config_file=config_file)

        with open(config_file, "r") as file:
            config = yaml.safe_load(file)

        # Initialize attributes based on the provided arguments
        self.multiplexing = config["reservoir_config"]["multiplexing"]
        self.warmup_time = config["reservoir_config"]["warmup_time"]
        self.skip_every = config["circuit_config"]["skip_every"]
        self.skip_connection = self.skip_every != 0

        # Initialize history arrays
        self.output_history = []
        self.memristor_history = [copy.deepcopy(self.circuit.memristor_params)]

        # Define possible outcomes based on the number of modes
        self.possible_outcomes = generate_sequences(
            self.circuit.memristors_paralel, self.circuit.memristors_series, self.skip_connection
        )

        # Initialize the linear layer
        self.linear_layer = np.zeros(self.circuit.num_of_modes * self.multiplexing)

    def run(self, input_data: float) -> List[float]:
        """
        Run one layer of the circuit

        Parameters
        ----------
        input_data : float
            Input data, i.e. in which modes one photon state is injected

        Returns
        -------
        list of float
            The mean photon at the end in every mode
        """

        # Run a circuit with input data
        result = self.circuit.run(input_data)

        # Compute the probabilities of coincidences
        fock_probs = result.state.all_fock_probs()
        probabilities = []
        for outcome in self.possible_outcomes:
            # TODO: how to add some randomness here
            probabilities.append(np.sum(fock_probs[*outcome]))

        return probabilities

    def warmup(self, warmup_data=None) -> None:
        """
        Perform a warmup phase by feeding random data to the reservoir to fade all memories.

        Parameters
        ----------
        warmup_data : array_like, optional
            Input data for warmup. If None, random data is generated.

        Returns
        -------
        None
        """

        # Generate random warmup data if not provided
        if warmup_data is None:
            warmup_data = np.random.rand(self.warmup_time) / 2

        # Iterate through warmup data
        for idx, data_point in enumerate(warmup_data):
            # Process the data point through the reservoir
            self.output_history.append(self.run(data_point))
            # Record the current memristor parameters
            self.memristor_history.append(self.circuit.memristor_params.copy())
            print(f"Warmup {idx + 1}/{len(warmup_data)}", end="\r")

    def predict(
        self, inputs: np.ndarray, train: bool = False, targets: np.ndarray = None
    ) -> np.ndarray:
        """
        Train or test the reservoir on the given task.

        Parameters
        ----------
        inputs : np.ndarray
            Input data to the reservoir.
        train : bool, optional
            If True, use data for training; otherwise, use for testing.
        targets : np.ndarray, optional
            Expected output from the reservoir when training.

        Returns
        -------
        np.ndarray
            The predicted output or NMSE of the prediction.
        """

        # Trim the output history to match the shape for linear regression
        trim = len(self.output_history) - self.multiplexing + 1

        # Iterate over each input data point
        for idx, input_ in enumerate(inputs):
            # Process the input through the reservoir
            output = self.run(input_)
            self.output_history.append(output)

            # Record the current state of memristor parameters
            self.memristor_history.append(self.circuit.memristor_params.copy())

            if train:
                print(f"Training {idx + 1}/{len(inputs)}", end="\r")
            else:
                print(f"Testing {idx + 1}/{len(inputs)}", end="\r")

        output_history_np = np.array(self.output_history)
        memristor_history_np = np.array(self.memristor_history).reshape(
            -1, self.circuit.memristors_paralel * self.circuit.memristors_series
        )[1:, :]

        # Extend the output history with virtual nodes for multiplexing
        extended_outputs = make_virtual_nodes(
            np.hstack((output_history_np, memristor_history_np)), self.multiplexing
        )

        # Trim the extended outputs to match the shape for linear regression
        trimmed_outputs = extended_outputs[trim:, :]

        # print(f"trimmed_outputs: {trimmed_outputs[:5]}")

        # If training, perform linear regression to obtain the linear layer
        if train:
            self.linear_layer = linear_regression(x=trimmed_outputs, y=targets)

        # Return the predicted output by multiplying with the linear layer
        return trimmed_outputs @ self.linear_layer

    def prediction(self) -> np.ndarray:
        """
        Use trained matrix to output the prediction for all train and test data

        Parameters
        ----------

        Returns
        -------
        prediction for train and test data
        """
        # for matching the shape of the ground truth matrix
        trim = self.warmup_time - self.multiplexing + 1

        output_history_np = np.array(self.output_history)
        memristor_history_np = np.array(self.memristor_history).reshape(
            -1, self.circuit.memristors_paralel * self.circuit.memristors_series
        )[1:, :]

        # Extend the output history with virtual nodes for multiplexing
        extended_outputs = make_virtual_nodes(
            np.hstack((output_history_np, memristor_history_np)), self.multiplexing
        )

        # Extend the output history with virtual nodes for multiplexing
        extended_outputs = make_virtual_nodes(
            np.hstack((output_history_np, memristor_history_np)), self.multiplexing
        )

        # Trim the extended outputs to match the shape for linear regression
        trimmed_outputs = extended_outputs[trim:, :]

        return trimmed_outputs @ self.linear_layer

    def forecast(self, initial_point: float, N: int = 10) -> np.ndarray:
        """
        Forecast the reservoir on the given task


        Parameters
        ----------
        initial_point : float
            starting point for the forecasting
        N : int, optional
            number of steps to forecast, default is 10

        Returns
        -------
        NMSE of the prediction
        """

        # mark the warmup data
        warmup_mark = len(self.output_history)
        # trim the output to fit ground truth
        trim = warmup_mark - self.multiplexing + 1

        datum = initial_point

        # process and remember all the data
        for i in range(N):
            datum = np.clip(datum, 0, 1)
            new_datum = self.run(datum)
            self.output_history.append(new_datum)

            self.memristor_history.append([*self.circuit.memristor_params])

            print("Forecast: {:.0f}%\r".format(i / N * 100), end="")

            output_history_np = np.array(self.output_history)[-1, :]
            memristor_history_np = np.array(self.memristor_history).reshape(
                -1, self.circuit.memristors_paralel * self.circuit.memristors_series
            )[1:, :][-1, :]

            # Extend the output history with virtual nodes for multiplexing
            extended_outputs = make_virtual_nodes(
                [np.hstack((output_history_np, memristor_history_np))],
                self.multiplexing,
            )

            # Trim the extended outputs to match the shape for linear regression
            trimmed_outputs = extended_outputs[:, :]

            datum = (extended_outputs @ self.linear_layer)[0, 0]
