from typing import List, Any
import yaml
import copy

import numpy as np
from numpy import ndarray, dtype, floating, float_
from numpy._typing import _64Bit
import strawberryfields as sf
from strawberryfields import Program, Engine
from strawberryfields.ops import Ket, BSgate, Rgate, Dgate, Fock


class Circuit:
    """
    Circuit for the quantum reservoir with memristor
    """

    def __init__(self, config_file="config.yaml") -> None:
        """
        Read configuration from the file and set parameters
        """
        with open(config_file, "r") as file:
            config = yaml.safe_load(file)

        # Save parameters
        # self.num_of_modes = config["circuit_config"]["num_of_modes"]
        # self.cutoff = config["circuit_config"]["cutoff"]
        self.skip_every = config["circuit_config"]["skip_every"]
        self.skip_reflectivity = config["circuit_config"]["skip_reflectivity"]
        self.skip_connection = self.skip_every != 0

        self.memristors_paralel = config["circuit_config"]["memristors_paralel"]
        self.memristors_series = config["circuit_config"]["memristors_series"]
        self.num_of_modes = (
            3 * self.memristors_paralel
            + self.memristors_series
            - 1
            + self.skip_connection
        )
        self.cutoff = 1 + self.memristors_paralel

        self.interferometer_eps = config["circuit_config"]["interferometer_eps"]
        self.imperfect_pnr_param = config["circuit_config"]["imperfect_pnr_param"]

        self.update_rule = config["circuit_config"]["update_rule"]
        self.encoding_type = config["circuit_config"]["encoding_type"]
        self.averages_length = config["circuit_config"]["averages_length"]

        self.state_preparation_params = config["circuit_config"][
            "state_preperation_params"
        ]
        self.state_tomography_params = config["circuit_config"][
            "state_tomography_params"
        ]

        # Initialize parameters with independent copies
        self.interferometer_params = copy.deepcopy(self.init_weights())
        self.memristor_params = copy.deepcopy(self.init_memristor())

        # Initialize memristor history safely
        self.memristor_history = np.zeros(
            (self.memristors_series, self.memristors_paralel), float
        )

        # Ensure no unintended overwrites
        # If you want to force `imperfect_pnr_param = 0`, leave this line:
        # self.imperfect_pnr_param = 0

        self.init_program()

    def init_program(self):
        # Initialize the circuit
        """
        Initialize the quantum circuit program with specified parameters.

        This function sets up the quantum circuit program by defining free parameters
        for encoding input data and memristor settings. It configures the quantum modes
        for the circuit, applies encoding, state preparation, interferometer operations,
        memristors, state tomography, and an imperfect photon number resolver.
        Additionally, it initializes the simulation engine with the specified cutoff dimension.

        Returns
        -------
        None
        """

        self.program = Program(self.num_of_modes)

        # Define free parameters for encoding and memristor
        self.input_data_ = self.program.params("input_data")
        self.memristor_params_ = [
            [
                self.program.params(f"mem_{i},{j}")
                for i in range(self.memristors_paralel)
            ]
            for j in range(self.memristors_series)
        ]

        # Define the program
        with self.program.context as qmodes:

            # Encoding the input data in the quantum state
            self.encoding(self.input_data_, qmodes)

            # Apply state preparation interferometer
            self.state_preparation(qmodes)

            # Apply interferometer
            self.interferometer(0, qmodes)

            for ith in range(self.memristors_series):
                # Apply memristors with free parameters
                self.memristor(self.memristor_params_, qmodes, ith)

            # Apply interferometer
            self.interferometer(0, qmodes)

            # Apply state tomography
            self.state_tomography(qmodes)

            # Apply imperfect photon number resolver
            self.imperfect_pnr(qmodes)

        # Somehow this part is CRUCIAL for the program
        # to run several repetitions.
        self.program = self.program.optimize()

    def run(self, input_data: float) -> List[float]:
        """
        Run one layer of the circuit.

        This function runs a single layer of the quantum reservoir circuit,
        consisting of encoding the input data in the quantum state, applying
        optional interferometers, applying the memristors array, and applying
        optional interferometers.

        Parameters
        ----------
        input_data : float
            Input data, i.e. the mode in which the one photon state is injected

        Returns
        -------
        sf.result
            Result of the simulation in SF format
        """

        # Bind parameters to the program
        param_dict = {self.input_data_: input_data}
        param_dict.update(
            {
                self.memristor_params_[i][j]: self.memristor_params[i][j]
                for i in range(self.memristors_series)
                for j in range(self.memristors_paralel)
            }
        )

        # Initialize the engine every time
        # Otherwise it does not work properly
        engine = sf.Engine("fock", backend_options={"cutoff_dim": self.cutoff})

        # Run the program with new parameters
        self.program.bind_params(param_dict)
        result = engine.run(self.program)

        # Store the mean number of photons in the memristors arms
        mean_photon = []
        for i in range(2, self.num_of_modes, 3 + self.memristors_series):
            mean_photon_tmp = []
            for j in range(self.memristors_series):
                m, _ = result.state.mean_photon(i + j)
                # if we want the noiseless world then use this
                mean_photon_tmp.append(m)
                # if we want some error then use line below
                # memristor_mean_photon.append(np.random.normal(m, d))
            mean_photon.append(mean_photon_tmp)

        # Update the memristors
        self.update_memristors(np.array(mean_photon).transpose())

        engine.reset()

        return result

    def encoding(self, input_data: List[sf.parameters], qmodes: List[int]) -> None:
        """
        Encoding layer acting on N modes.

        Parameters
        ----------
        input_data : List[sf.Parameter]
            Input data for all modes.
        qmodes : List[int]
            List of qmodes.

        Returns
        -------
        None
        """

        def encode_data(beta: sf.parameters, dim: int = None) -> np.ndarray:
            """
            Encodes the data in the dual railing
            |0> -> |1>|0>
            |1> -> |0>|1>
            in the superposition amplitudes
            |Psi> = alpha |0> + beta |1>
            depending on the particular choice.

            Parameters
            ----------
            beta : sf.Parameter
                Amplitude of the encoding.
            dim : int
                Cutoff dimension of the state.

            Returns
            -------
            np.ndarray
                The encoding matrix.
            """
            k = np.zeros((dim, dim))
            k = k.tolist()

            match self.encoding_type:
                case 1:
                    # Encoding type 1 (squared)
                    # |0> -> |1>|0>
                    # |1> -> |0>|1>
                    k[1][0] = sf.math.sqrt(1 - beta**2)
                    k[0][1] = sf.math.sqrt(beta**2)
                case 2:
                    # Encoding type 2
                    # |0> -> |1>|0>
                    # |1> -> |0>|1>
                    k[1][0] = sf.math.sqrt(1 - beta)
                    k[0][1] = sf.math.sqrt(beta)
                case 3:
                    # Encoding type 3 (squared)
                    # |1> -> |0>|1>
                    # |0> -> |1>|0>
                    k[0][1] = sf.math.sqrt(1 - beta**2)
                    k[1][0] = sf.math.sqrt(beta**2)
                case 4:
                    # Encoding type 4
                    # |1> -> |0>|1>
                    # |0> -> |1>|0>
                    k[0][1] = sf.math.sqrt(1 - beta)
                    k[1][0] = sf.math.sqrt(beta)
                case 5:
                    k = np.zeros((dim, dim, dim, dim))
                    k = k.tolist()
                    # Encoding type 5
                    # |0> -> |1>|0>
                    # |1> -> |0>|1>
                    k[1][0][0][1] = sf.math.sqrt(1 - beta**2)
                    k[0][1][1][0] = sf.math.sqrt(beta**2)

            return np.array(k)

        if self.encoding_type != 5 and self.encoding_type != 6:
            # Input the same datum into every third modes.
            for i in range(len(qmodes) // 3):
                Ket(encode_data(input_data, dim=self.cutoff)) | (
                    qmodes[3 * i],
                    qmodes[3 * i + 1],
                )

        # elif self.encoding_type == 5:
        #     # Input the same datum into every third modes.
        #     Ket(encode_data(input_data, dim=self.cutoff)) | (
        #         qmodes[0],
        #         qmodes[1],
        #         qmodes[3],
        #         qmodes[4],
        #     )

        # elif self.encoding_type == 6:
        #     Dgate(input_data) | qmodes[0]
        #     Dgate(input_data) | qmodes[1]

    def state_preparation(self, qmodes: List[int]) -> None:
        """
        Prepare the quantum state using a Mach-Zehnder Interferometer (MZI) with
        specified parameters.

        Parameters
        ----------
        qmodes : List[int]
            List of quantum modes on which the state preparation is performed.

        Returns
        -------
        None
        """

        # Check if state preparation parameters are set
        if self.state_preparation_params is None:
            return

        # Loop over each group of three quantum modes
        for idx in range(len(qmodes) // 3):
            BSgate(np.pi / 4, np.pi / 2) | (qmodes[3 * idx], qmodes[3 * idx + 1])
            Rgate(self.state_preparation_params[idx][0]) | qmodes[3 * idx + 1]
            BSgate(np.pi / 4, np.pi / 2) | (qmodes[3 * idx], qmodes[3 * idx + 1])
            Rgate(self.state_preparation_params[idx][1]) | qmodes[3 * idx + 1]

    def memristor(
        self, memristor_params: List[sf.parameters], qmodes: List[int], ith: int
    ) -> None:
        """
        Implementation of quantum memristor - non-linear element.
        Details about converting from reflectivity to angle
        are here: https://arxiv.org/pdf/2211.03359.pdf

        Parameters
        ----------
        memristor_params : List[sf.parameters]
            Memristor parameters
        qmodes : List[int]
            List of all qmodes.
        ith: int
            The index of the memristor

        Returns
        -------
        None
        """

        angles = [
            2 * sf.math.asin(sf.math.sqrt(memristor_params[ith][j]))
            for j in range(self.memristors_paralel)
        ]

        skip_angle = 2 * sf.math.asin(sf.math.sqrt(self.skip_reflectivity))

        for idx, angle in enumerate(angles):
            # Apply skip connections (Martin idea)
            # works only for 1 parallel memristor
            # apply only when 'skip_connection' is True and
            # apply each 'skip_every' memristor
            if self.skip_connection == 1 and ith % self.skip_every == 0:
                BSgate(np.pi / 4, np.pi / 2) | (
                    qmodes[1],
                    qmodes[3 + self.memristors_series - 1],
                )
                Rgate(np.pi / 4) | qmodes[3 + self.memristors_series - 1]
                BSgate(np.pi / 4, np.pi / 2) | (
                    qmodes[1],
                    qmodes[3 + self.memristors_series - 1],
                )
            # Apply the Mach-Zender to every 2nd and (3+ith)th mode.
            BSgate(np.pi / 4, np.pi / 2) | (
                qmodes[3 * idx + 1],
                qmodes[3 * idx + 2 + ith],
            )
            Rgate(angle) | qmodes[3 * idx + 2 + ith]
            BSgate(np.pi / 4, np.pi / 2) | (
                qmodes[3 * idx + 1],
                qmodes[3 * idx + 2 + ith],
            )

    def update_memristors(self, avg_photons: np.ndarray) -> None:
        """
        Update the memristor based on the measurements.

        There are 6 different update rules implemented:
        0. No update
        1. Update rule as in the paper
        2. Simple update rule
        3. Update with last value
        4. Proper moving average
        5. Weird moving average (not really an exponential moving average)
        6. Accumulator moving average

        Parameters
        ----------
        avg_photons : np.ndarray
            avg photons numbers in all memristors' legs

        Returns
        -------
        None
        """

        match self.update_rule:
            # no update
            case 0 | -1:
                pass

            # paper update
            case 1:
                self.memristor_params += self.averages_length * (
                    avg_photons - 1 / (self.num_of_modes - 1)
                )
                # print("Paper update")

            # naive update
            case 2:
                self.memristor_params += self.averages_length * (
                    avg_photons - 1 / self.num_of_modes
                )
                # print("Naive update")

            # just put new value equal last point
            case 3:
                self.memristor_params = avg_photons
                # print("Last point update")

            # proper moving average
            case 4:
                pass
                # self.memristor_history = np.vstack((self.memristor_history, n_out))

                # if len(self.memristor_history) > self.averages_length:
                #     self.memristor_params = np.mean(
                #         self.memristor_history[-self.averages_length :], axis=0
                #     )
                # else:
                #     self.memristor_params = np.mean(self.memristor_history, axis=0)
                # print("Proper moving average update")

            # weird moving average (not really an exponential moving avg???)
            # https://stackoverflow.com/questions/12636613/
            case 5:
                self.memristor_params -= self.memristor_params / self.averages_length
                self.memristor_params += avg_photons / self.averages_length
                # print("Weird moving average update")

            # accumulator moving average
            case 6:
                alpha = 0.1
                self.memristor_params = (alpha * avg_photons) + (
                    1.0 - alpha
                ) * self.memristor_params
                # print("Accumulator moving average update")

        # avoid impossible values
        self.memristor_params = np.clip(self.memristor_params, 0.001, 0.999)

    def interferometer(self, interferometer_number: int, qmodes: List[int]) -> None:
        """
        Parameterised interferometer acting on ``N`` modes.
        Taken from https://strawberryfields.ai/photonics/demos/run_quantum_neural_network.html

        Parameters
        ----------
        interferometer_number : int
            Interferometer's number
        qmodes : List[int]
            List of qumodes

        Returns
        -------
        None
        """

        if self.interferometer_eps == 0:
            # If interferometer epsilon is set, then the interferometer is non-ideal
            # and has random parameters
            return

        n = 0  # Keep track of free parameters

        # Apply the rectangular beamsplitter array
        # The array depth is N
        for _ in range(self.num_of_modes - 1):
            for q1, q2 in zip(qmodes[:-1], qmodes[1:]):
                # Use beamsplitter which have no phase but variable transmissivity
                BSgate(
                    np.pi / 4, self.interferometer_params[interferometer_number][n]
                ) | (q1, q2)
                n += 1

    def init_weights(self) -> float | ndarray[Any, dtype[floating[_64Bit] | float_]]:
        """
        Initialize an numpy array containing uniformly-distributed random transmitters
        for an ``N`` mode rectangular mesh of beam splitters.

        Returns
        -------
        np.array(float), of shape (2, N(N-1)/2), where first row are
            weights for first interferometer and second row for second interferometer.
        """
        # number of all beamsplitters in one interferometer
        beamsplitters_num = self.num_of_modes * (self.num_of_modes - 1)

        return np.random.normal(
            np.pi / 2, self.interferometer_eps, (2, beamsplitters_num)
        )

    def init_memristor(self) -> np.ndarray:
        """
        Initialize memristor parameters based on the update rule.

        Parameters
        ----------
        num_of_modes : int
            Number of modes in the circuit

        Returns
        -------
        np.ndarray
            Initial memristor parameters
        """
        if self.update_rule != -1:
            return (np.ones((self.memristors_series, self.memristors_paralel))) / 2
        else:
            return np.zeros((self.memristors_series, self.memristors_paralel))

    def state_tomography(self, qmodes: List[int]) -> None:
        """
        Implementation of a state tomography consisting of just a MZI with
        (so far) random parameter.

        The state tomography is a sequence of MZIs with random parameters.
        The MZI is a beamsplitter followed by two phase shifters and then
        a beamsplitter with the same transmission as the first one.

        Parameters
        ----------
        qmodes : List[int]
            list of all qmodes

        Returns
        -------
        None
        """

        if self.state_tomography_params is None:
            # If state tomography parameters are not set, then skip the state tomography
            return

        for idx, (theta_1, theta_2) in enumerate(self.state_tomography_params):
            Rgate(theta_2) | qmodes[3 * idx + 1]
            BSgate(np.pi / 4, np.pi / 2) | (qmodes[3 * idx], qmodes[3 * idx + 1])
            Rgate(theta_1) | qmodes[3 * idx + 1]
            BSgate(np.pi / 4, np.pi / 2) | (qmodes[3 * idx], qmodes[3 * idx + 1])

    def imperfect_pnr(self, q: List[int]) -> None:
        """
        Implementation of imperfect PNR with beamsplitters before the measurement.

        Parameters
        ----------
        q : List[int]
            list of all qmodes

        Returns
        -------
        None
        """

        if self.imperfect_pnr_param == 0:
            return

        pass

        # for i,q_i in enumerate(q):
        #     Rgate(self.state_tomography_params[i][1]) | q[3 * i + 1]
        #     BSgate(np.pi / 4, np.pi / 2) | (q[3 * i], q[3 * i + 1])
        #     Rgate(self.state_tomography_params[i][0]) | q[3 * i + 1]
        #     BSgate(np.pi / 4, np.pi / 2) | (q[3 * i], q[3 * i + 1])
