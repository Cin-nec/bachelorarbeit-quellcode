import time

from src import model
from src.szenarios.basisfall_szenario import BasisfallSzenario
import numpy as np
import tensorflow as tf

from src.trainer import Trainer


class TrainingsaufwandsmessungSzenario(BasisfallSzenario):
    """
    Repräsentiert das Szenario 4 - Trainingsaufwand
    """

    def __init__(self, t_span, vec_0, epochs):
        super().__init__(t_span, vec_0, epochs)

    def solve_trainingstime_feedforward(self):
        """
        Szenario 4 - Trainingsaufwand - Feedforward-Netzwerk
        """
        # Trainingsdaten
        pendel_data_train = self.generator.generate_pendel_data(self.t_span, self.vec_0, t_eval=np.linspace(0, 3, 100))

        knn_time_list = []
        shortest_time = float("inf")
        shortest_run = 0

        for i in range(self.train_iterations):

            # Trainingsdaten für das Feedforward-Modell
            x_train = np.array(pendel_data_train.t).reshape(-1, 1)
            y_train = pendel_data_train.y[0].reshape(-1, 1)

            # Feedforward-Modell
            feedforward_model = model.PendelFNN()

            # Hyperparameter
            batch_size = len(x_train)

            feedforward_model.compile(optimizer='adam', loss='mean_squared_error')

            start_time = time.perf_counter()
            # Training des Feedforward-Modells:
            history = feedforward_model.fit(x_train, y_train, batch_size, self.epochs, verbose=0)
            end_time = time.perf_counter()

            time_diff = end_time - start_time

            # Ergebnisse hinzufügen
            knn_time_list.append(time_diff)

            if (time_diff < shortest_time):
                shortest_time = time_diff
                shortest_run = i + 1

        time_mean = np.mean(np.array(knn_time_list), axis=0)
        time_standard_dev = np.std(np.array(knn_time_list), axis=0)

        dif_short_to_long = max(knn_time_list) - shortest_time

        with open("data/data_szen_four.txt", "a") as file:
            file.write("Kürzester KNN Durchlauf: " + str(shortest_run) + "\n")
            file.write("Time: " + str(shortest_time) + "\n")
            file.write("\n")
            file.write("KNN Zeiten - Mittelwert: " + str(time_mean) + "\n")
            file.write("KNN Zeiten - Standardabweichung: " + str(time_standard_dev) + "\n")
            file.write("\n")
            file.write("KNN-Dif-Short-Long: " + str(dif_short_to_long) + "\n")
            file.write("\n")
            file.write("KNN-Alle-Zeiten: " + "\n")
            file.write(" ".join(map(str, knn_time_list)) + "\n")
            file.write("-" * 40 + "\n")

    def solve_trainingstime_pinn(self):
        """
        Szenario 4 - Trainingsaufwand - Physics-Informed Neural Network
        """
        # Trainingsdaten
        pendel_data_train = self.generator.generate_pendel_data(self.t_span, self.vec_0, t_eval=np.linspace(0, 3, 100))

        pinn_time_list = []
        shortest_time = float("inf")
        shortest_run = 0

        for i in range(self.train_iterations):

            # Trainingsdaten für das PINN
            x_train = np.array(pendel_data_train.t).reshape(-1, 1)
            y_train = pendel_data_train.y[0].reshape(-1, 1)

            # PINN - Konfiguration
            pinn_model = model.PendelFNN()

            theta_data = y_train
            t_phys = np.linspace(0, 3, 1000).reshape(-1, 1)
            t_initial = self.vec_0

            # Training des PINN
            trainer = Trainer()

            t_test_tensor = tf.cast(self.x_test, tf.float32)

            # Training des PINN:
            start_time = time.perf_counter()
            trainer.train_pinn(x_train, theta_data, t_phys, t_initial, pinn_model, epochs=self.epochs)
            end_time = time.perf_counter()

            time_diff = end_time - start_time

            # Ergebnisse hinzufügen
            pinn_time_list.append(time_diff)

            if (time_diff < shortest_time):
                shortest_time = time_diff
                shortest_run = i + 1

        time_mean = np.mean(np.array(pinn_time_list), axis=0)
        time_standard_dev = np.std(np.array(pinn_time_list), axis=0)

        dif_short_to_long = max(pinn_time_list) - shortest_time

        with open("data/data_szen_four.txt", "a") as file:
            file.write("Kürzester PINN Durchlauf: " + str(shortest_run) + "\n")
            file.write("Time: " + str(shortest_time) + "\n")
            file.write("\n")
            file.write("PINN Zeiten - Mittelwert: " + str(time_mean) + "\n")
            file.write("PINN Zeiten - Standardabweichung: " + str(time_standard_dev) + "\n")
            file.write("\n")
            file.write("PINN-Dif-Short-Long: " + str(dif_short_to_long) + "\n")
            file.write("\n")
            file.write("PINN-Alle-Zeiten: " + "\n")
            file.write(" ".join(map(str, pinn_time_list)) + "\n")
            file.write("-" * 40 + "\n")