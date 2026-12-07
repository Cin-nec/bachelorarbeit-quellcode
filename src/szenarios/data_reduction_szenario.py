from src import model
from src.szenarios.szenario_creator import SzenarioCreator
import numpy as np
import tensorflow as tf
from src.trainer import Trainer


class DataReductionSzenario(SzenarioCreator):
    """
    Repräsentiert das Szenario 3 - Datenknappheit
    """

    def __init__(self, t_span, vec_0, epochs):
        super().__init__(t_span, vec_0, epochs)

        self.anz_data = [50, 20, 10, 5, 2, 1]

    def train_pinn_with_zero_data(self):
        """
        Trainingsdurchlauf für das PINN ohne Datenpunkte
        :return: Vorhersagen des PINN
        """
        # PINN - Konfiguration
        pinn_model = model.PendelFNN()

        t_phys = np.linspace(0, 3, 1000).reshape(-1, 1)
        t_initial = self.vec_0

        # Training des PINN
        trainer = Trainer()
        trainer.train_pinn_with_zero_data(t_phys, t_initial, pinn_model, epochs=self.epochs)

        t_test_tensor = tf.cast(self.x_test, tf.float32)

        with tf.GradientTape() as tape:
            tape.watch(t_test_tensor)
            y_pred_tensor = pinn_model(t_test_tensor)

        dy_dt_tensor = tape.gradient(y_pred_tensor, t_test_tensor)
        y_pred_np = y_pred_tensor.numpy()
        dy_dt_np = dy_dt_tensor.numpy()
        return y_pred_np, dy_dt_np

    def solve_data_reduction(self):
        """
        Szenario 3 - Datenknappheit
        Löst das gesamte Szenario und speichert die Graphen automatisch ab
        """

        # Error-List und Abweichungen
        knn_error_list = []
        pinn_error_list = []

        knn_error_standard_deviation_list = []
        pinn_error_standard_deviation_list = []

        # Error-List für die besten Durchläufe
        best_knn_error_list = []
        best_pinn_error_list = []

        # Durchläuft jede Reduktionsstufe
        for elem in self.anz_data:
            # Listen mit Trainingsergebnissen
            knn_prediction_list = []
            pinn_prediction_list = []

            knn_energy_list = []
            pinn_energy_list = []

            # Trainingsdaten
            pendel_data_train = self.generator.generate_pendel_data(self.t_span, self.vec_0, t_eval=np.linspace(0, 3, elem))

            # Speichert Root Mean Squared Error Werte der einzelnen Durchläufe
            rmse_knn_list = []
            rmse_pinn_list = []

            # Besten Durchläufe zur Betrachtung
            best_knn_run = 0
            best_knn_title = ""
            lowest_knn_rmse = float("inf")

            best_pinn_run = 0
            best_pinn_title = ""
            lowest_pinn_rmse = float("inf")
            # Trainingsdaten für das Feedforward-Modell
            x_train = np.array(pendel_data_train.t).reshape(-1, 1)
            y_train = pendel_data_train.y[0].reshape(-1, 1)

            for i in range(self.train_iterations):
                # Feedforward-Vorhersage
                y_pred, dy_pred = self.train_feedforward(x_train, y_train)

                # PINN - Vorhersage
                y_pred_pinn, dy_dt_pred_pinn = self.train_pinn(x_train, y_train)

                # Energieauswertung für 1 Datenpunkt
                if elem == 1:
                    knn_total_energy = self.calculate_total_energy(y_pred.reshape(-1, 1), dy_pred.reshape(-1, 1))
                    knn_energy_list.append(knn_total_energy)
                    pinn_total_energy = self.calculate_total_energy(y_pred_pinn.reshape(-1, 1), dy_dt_pred_pinn.reshape(-1, 1))
                    pinn_energy_list.append(pinn_total_energy)

                # Ergebnisse den Listen hinzufügen
                knn_prediction_list.append(y_pred)
                pinn_prediction_list.append(y_pred_pinn)

                # Root Mean Squared Error Berechnen
                rmse_knn = self.root_mean_squared_error(self.y_test, y_pred)
                rmse_pinn = self.root_mean_squared_error(self.y_test, y_pred_pinn)
                rmse_knn_list.append(rmse_knn)
                rmse_pinn_list.append(rmse_pinn)

                if (rmse_knn < lowest_knn_rmse):
                    lowest_knn_rmse = rmse_knn
                    best_knn_run = y_pred
                    best_knn_title = i

                if (rmse_pinn < lowest_pinn_rmse):
                    lowest_pinn_rmse = rmse_pinn
                    best_pinn_run = y_pred_pinn
                    best_pinn_title = i

            # Besten-Durchläufe KNN & PINN
            self.visualizer.plot_best_runs_train(np.linspace(0, 3, 100), self.y_test, x_train, y_train, best_knn_run, best_pinn_run, elem, best_knn_title, best_pinn_title)
            best_knn_error_list.append(lowest_knn_rmse)
            best_pinn_error_list.append(lowest_pinn_rmse)

            # Mittelwerte und Standardabweichungen der Werte berechnen, sowie Durchschnitts-RMSE
            knn_values = self.solve_mean_over_five_runs(knn_prediction_list, rmse_knn_list)
            knn_error_list.append(knn_values.rmse_mean)
            knn_error_standard_deviation_list.append(knn_values.rmse_standard_deviation)

            pinn_values = self.solve_mean_over_five_runs(pinn_prediction_list, rmse_pinn_list)
            pinn_error_list.append(pinn_values.rmse_mean)
            pinn_error_standard_deviation_list.append(pinn_values.rmse_standard_deviation)

            self.visualizer.plot_netz_grafischer_vergleich_train(np.linspace(0, 3, 100), self.y_test, x_train, y_train, knn_values.mean, knn_values.standard_deviation, pinn_values.mean, pinn_values.standard_deviation, elem)

            # Gesamtenergie - Verlauf
            if elem == 1:
                knn_energy_np = np.array(knn_energy_list)
                knn_energy_mean_list = np.mean(np.array(knn_energy_np), axis=0)
                knn_energy_standard_deviation_list = np.std(np.array(knn_energy_np), axis=0)

                pinn_energy_np = np.array(pinn_energy_list)
                pinn_energy_mean_list = np.mean(np.array(pinn_energy_np), axis=0)
                pinn_energy_standard_deviation_list = np.std(np.array(pinn_energy_np), axis=0)

                test_energy_total = self.calculate_total_energy(self.y_test, self.dy_test)

                self.visualizer.plot_netz_grafischer_vergleich_energy_one(self.x_test, test_energy_total, knn_energy_mean_list, knn_energy_standard_deviation_list, pinn_energy_mean_list, pinn_energy_standard_deviation_list)

            with open("data/data_szen_three.txt", "a") as file:
                file.write("Datenpunkte " + str(elem) + "\n")

                file.write("Best KNN Durchlauf: " + str(best_knn_title + 1) + "\n")
                file.write(" ".join(map(str, best_knn_run.flatten())) + "\n")
                file.write("KNN-Best-RMSE: " + "\n")
                file.write(str(lowest_knn_rmse) + "\n")

                file.write("Best PINN Durchlauf: " + str(best_pinn_title + 1) + "\n")
                file.write(" ".join(map(str, best_pinn_run.flatten())) + "\n")
                file.write("PINN-Best-RMSE: " + "\n")
                file.write(str(lowest_pinn_rmse) + "\n")

                file.write("\n")

                file.write("KNN-Mittelwerte & Standardabweichung: " + "\n")
                file.write(" ".join(map(str, knn_values.mean.flatten())) + "\n")
                file.write(" ".join(map(str, knn_values.standard_deviation.flatten())) + "\n")

                file.write("\n")

                file.write("PINN-Mittelwerte & Standardabweichung: " + "\n")
                file.write(" ".join(map(str, pinn_values.mean.flatten())) + "\n")
                file.write(" ".join(map(str, pinn_values.standard_deviation.flatten())) + "\n")

                file.write("-" * 40 + "\n")

        self.visualizer.plot_rmse_anz_data_vergleich(self.anz_data, knn_error_list, pinn_error_list, knn_error_standard_deviation_list, pinn_error_standard_deviation_list)
        with open("data/data_szen_three.txt", "a") as file:
            file.write("\n")

            file.write("Anzahl Datenpunkte" + "\n")
            file.write(" ".join(map(str, self.anz_data)))

            file.write("\n")

            file.write("knn-rmse: " + "\n")
            file.write(" ".join(map(str, knn_error_list)) + "\n")
            file.write(" ".join(map(str, knn_error_standard_deviation_list)) + "\n")

            file.write("\n")

            file.write("pinn-rmse: " + "\n")
            file.write(" ".join(map(str, pinn_error_list)) + "\n")
            file.write(" ".join(map(str, pinn_error_standard_deviation_list)) + "\n")

    def solve_with_zero_data(self):
        """
        Szenario 3 - Datenknappheit - Sonderfall
        Löst den Sonderfall von 0 Trainingspunkten inklusive der Energiebetrachtung
        """
        best_pinn_run = 0
        best_pinn_title = ""
        lowest_pinn_rmse = float("inf")

        rmse_pinn_list = []

        pinn_prediction_list = []

        pinn_energy_list = []

        for i in range(self.train_iterations):
            # PINN - Vorhersage
            y_pred_pinn, dy_dt_pred_pinn = self.train_pinn_with_zero_data()
            pinn_prediction_list.append(y_pred_pinn)

            pinn_total_energy = self.calculate_total_energy(y_pred_pinn.reshape(-1, 1), dy_dt_pred_pinn.reshape(-1, 1))
            pinn_energy_list.append(pinn_total_energy)

            rmse_pinn = self.root_mean_squared_error(self.y_test, y_pred_pinn)
            rmse_pinn_list.append(rmse_pinn)

            if (rmse_pinn < lowest_pinn_rmse):
                lowest_pinn_rmse = rmse_pinn
                best_pinn_run = y_pred_pinn
                best_pinn_title = i

        self.visualizer.plot_best_pinn_runs_with_zero_data(self.x_test, self.y_test, best_pinn_run, best_pinn_title)
        pinn_np = np.array(pinn_prediction_list)
        pinn_mean_list = np.mean(np.array(pinn_np), axis=0)
        pinn_standard_deviation_list = np.std(np.array(pinn_np), axis=0)
        pinn_squared_error = np.mean(rmse_pinn_list)
        pinn_squared_error_standard_deviation = np.std(np.array(rmse_pinn_list))

        self.visualizer.plot_pinn_with_zero_data(self.x_test, self.y_test, pinn_mean_list, pinn_standard_deviation_list)

        # Energiebetrachtung
        pinn_energy_np = np.array(pinn_energy_list)
        pinn_energy_mean_list = np.mean(np.array(pinn_energy_np), axis=0)
        pinn_energy_standard_deviation_list = np.std(np.array(pinn_energy_np), axis=0)

        test_energy_total = self.calculate_total_energy(self.y_test, self.dy_test)

        self.visualizer.plot_pinn_energy_with_zero_data(self.x_test, test_energy_total, pinn_energy_mean_list, pinn_energy_standard_deviation_list)

        with open("data/data_szen_three.txt", "a") as file:
            file.write("Datenpunkte 0 \n")

            file.write("Best PINN Durchlauf: " + str(best_pinn_title + 1) + "\n")
            file.write(" ".join(map(str, best_pinn_run.flatten())) + "\n")
            file.write("PINN-Best-RMSE: " + "\n")
            file.write(str(lowest_pinn_rmse) + "\n")

            file.write("PINN-Mittelwerte & Standardabweichung: " + "\n")
            file.write(" ".join(map(str, pinn_mean_list.flatten())) + "\n")
            file.write(" ".join(map(str, pinn_standard_deviation_list.flatten())) + "\n")

            file.write("pinn-rmse: " + "\n")
            file.write("PINN-Mittelwert RMSE: " + str(pinn_squared_error) + "\n")
            file.write("Abweichung " + str(pinn_squared_error_standard_deviation) + "\n")

    def calculate_total_energy(self, vartheta, d_vartheta):
        """
        Berechnet die Gesamtenergie im Fadenpendel
        :param vartheta: Auslenkungswinkel
        :param d_vartheta: Änderung des Auslenkungswinkels
        :return: Gesamtenergie des Fadenpendels
        """

        # Masse m, Fadenlänge l, Ortsfaktor g
        m = 1
        l = 1
        g = 9.81

        # Berechnung der Energieformen
        energy_kin = 0.5 * m * np.square(l) * np.square(d_vartheta)
        energy_pot = 2 * m * g * l * np.square(np.sin(vartheta / 2))

        energy_total = energy_kin + energy_pot

        return energy_total