from src import data_visualization, data_generation, model
import numpy as np
import tensorflow as tf

from src.szenarios.Datenklassen.mittelwert_ergebnis import MittelwertErgebnis
from src.trainer import Trainer

class SzenarioCreator:
    def __init__(self, t_span, vec_0, epochs):
        # Datenvisualisierung
        self.visualizer = data_visualization.DataVisualizer()

        # Datengenerierung
        self.generator = data_generation.PendelDataGenerator()

        # Hyperparameter - Zeitspanne & Startzustand
        self.t_span = t_span
        self.vec_0 = vec_0

        # Hyperparameter - Pendel: Fadenlänge, Ortsfaktor, Masse
        self.l = 1
        self.g = 9.81
        self.m = 1

        # Testdaten generieren
        pendel_data_test = self.generator.generate_pendel_data(t_span, vec_0, t_eval=np.linspace(0, 3, 100))
        self.x_test = np.array(pendel_data_test.t).reshape(-1, 1)
        self.y_test = pendel_data_test.y[0].reshape(-1, 1)

        self.dy_test = pendel_data_test.y[1].reshape(-1, 1)

        self.train_iterations = 5

        self.epochs = epochs

    def root_mean_squared_error(self, data_list, prediction_list):
        """
        Funktion um den Root Mean Squared Error zu berechnen
        :param data_list: Ausgangswerte
        :param prediction_list: Vorhergesagte Werte
        :return:
        """
        return np.sqrt(np.mean(np.square((data_list - prediction_list))))

    def train_feedforward(self, x_train, y_train):
        """
        Trainiert das Feedforward-Netzwerk
        :param x_train: Zeitkoordinate der Trainingspunkte
        :param y_train: Auslenkung der Trainingspunkte
        :return:
        """
        # Feedforward-Modell
        feedforward_model = model.PendelFNN()

        # Hyperparameter
        batch_size = len(x_train)

        # Training des Feedforward-Modells:
        feedforward_model.compile(optimizer='adam', loss='mean_squared_error', metrics=['mean_absolute_error'])
        feedforward_model.fit(x_train, y_train, batch_size, self.epochs)

        # Gesamtenergie auswerten über automatische Differenzierung
        t_test_tensor = tf.cast(self.x_test, tf.float32)

        with tf.GradientTape() as tape:
            tape.watch(t_test_tensor)
            y_pred_tensor = feedforward_model(t_test_tensor, training=False)

        dy_dt_tensor = tape.gradient(y_pred_tensor, t_test_tensor)
        y_pred_np = y_pred_tensor.numpy()
        dy_dt_np = dy_dt_tensor.numpy()
        return y_pred_np, dy_dt_np

    def train_pinn(self, x_train, y_train):
        """
        Trainiert das Physics-Informed Neural Network
        :param x_train: Zeitkoordinate der Trainingspunkte
        :param y_train: Auslenkung der Trainingspunkte
        :return:
        """
        # PINN - Konfiguration
        pinn_model = model.PendelFNN()

        theta_data = y_train
        t_phys = np.linspace(0, 3, 1000).reshape(-1, 1)
        t_initial = self.vec_0

        # Training des PINN
        trainer = Trainer()
        trainer.train_pinn(x_train, theta_data, t_phys, t_initial, pinn_model, epochs=self.epochs)

        # Gesamtenergie auswerten über automatische Differenzierung
        t_test_tensor = tf.cast(self.x_test, tf.float32)

        with tf.GradientTape() as tape:
            tape.watch(t_test_tensor)
            y_pred_tensor = pinn_model(t_test_tensor)

        dy_dt_tensor = tape.gradient(y_pred_tensor, t_test_tensor)
        y_pred_np = y_pred_tensor.numpy()
        dy_dt_np = dy_dt_tensor.numpy()
        return y_pred_np, dy_dt_np

    def solve_mean_over_five_runs(self, prediction_list, rmse_list):
        """
        Berechnet die Mittelwerte und Standardabweichungen über die Vorhersagen und RMSE-Werte der fünf Durchläufe
        :param prediction_list: Vorhersagen der fünf Durchläufe
        :param rmse_list: Liste an RMSE-Werten
        :return: Gibt die Ergebnisse als MittelwertErgebnis-Objekt zurück
        """
        np_list = np.array(prediction_list)
        mean_list = np.mean(np_list, axis=0)
        standard_deviation_list = np.std(np_list, axis=0)
        squared_error = np.mean(rmse_list)
        squared_error_standard_deviation = np.std(np.array(rmse_list))

        return MittelwertErgebnis(mean_list, standard_deviation_list, squared_error, squared_error_standard_deviation)

    def calculate_total_energy(self, vartheta, d_vartheta):
        """
        Berechnet die Gesamtenergie im Fadenpendel.
        :param vartheta: Auslenkungswinkel
        :param d_vartheta: Änderung des Auslenkungswinkels
        :return: Gesamtenergie des Fadenpendels
        """

        # Berechnung der Energieformen
        energy_kin = 0.5 * self.m * np.square(self.l) * np.square(d_vartheta)
        energy_pot = 2 * self.m * self.g * self.l * np.square(np.sin(vartheta / 2))

        energy_total = energy_kin + energy_pot

        return energy_total

