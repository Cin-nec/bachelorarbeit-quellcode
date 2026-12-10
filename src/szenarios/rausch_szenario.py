from src.szenarios.szenario_creator import SzenarioCreator
import numpy as np
import tensorflow as tf

class RauschSzenario(SzenarioCreator):
    """
    Repräsentiert das Szenario 2 - Rauschintensität
    """

    def __init__(self, t_span, vec_0, epochs):
        super().__init__(t_span, vec_0, epochs)

        # Rausch-List
        self.rauschen = [0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 1, 2, 5, 10]

    def solve_rausch_einfluss(self):
        """
        Szenario 2 - Rauschintensität
        Löst das vollständige Szenario zu unterschiedlichen Rauschintensitäten
        :return:
        """

        # Error-List und Abweichungen
        fnn_error_list = []
        pinn_error_list = []

        fnn_error_standard_deviation_list = []
        pinn_error_standard_deviation_list = []

        # Error-List für die besten Durchläufe
        best_fnn_error_list = []
        best_pinn_error_list = []

        # Durchlaufe jede Rauschintensität
        for elem in self.rauschen:
            # Listen mit Trainingsergebnissen
            fnn_prediction_list = []
            pinn_prediction_list = []

            # Solver ausführen für Trainingsdaten
            pendel_data_train = self.generator.generate_pendel_data(self.t_span, self.vec_0, t_eval=np.linspace(0, 3, 100))

            # Speichert Root Mean Squared Error Werte der einzelnen Durchläufe
            rmse_fnn_list = []
            rmse_pinn_list = []

            # Besten Durchläufe zur Betrachtung
            best_fnn_run = 0
            best_fnn_title = ""
            lowest_fnn_rmse = float("inf")

            best_pinn_run = 0
            best_pinn_title = ""
            lowest_pinn_rmse = float("inf")

            # Gausssches Rauschen zu den Trainingsdaten hinzufügen
            pendel_data_train_rausch = self.generator.add_gauss_rauschen(pendel_data_train.y[0], 0, elem)

            for i in range(self.train_iterations):
                # Trainingsdaten für das Feedforward-Modell
                x_train = np.array(pendel_data_train.t).reshape(-1, 1)
                y_train = pendel_data_train_rausch.reshape(-1, 1)

                # Vorhersage des Feedforward-Netzwerkes
                y_pred, dy_pred = self.train_feedforward(x_train, y_train)

                # PINN - Vorhersage
                y_pred_pinn, dy_dt_pred_pinn = self.train_pinn(x_train, y_train)

                # Ergebnisse den Listen hinzufügen
                fnn_prediction_list.append(y_pred)
                pinn_prediction_list.append(y_pred_pinn)

                # Root Mean Squared Error Berechnen
                rmse_fnn = self.root_mean_squared_error(self.y_test, y_pred)
                rmse_pinn = self.root_mean_squared_error(self.y_test, y_pred_pinn)
                rmse_fnn_list.append(rmse_fnn)
                rmse_pinn_list.append(rmse_pinn)

                if (rmse_fnn < lowest_fnn_rmse):
                    lowest_fnn_rmse = rmse_fnn
                    best_fnn_run = y_pred
                    best_fnn_title = i

                if (rmse_pinn < lowest_pinn_rmse):
                    lowest_pinn_rmse = rmse_pinn
                    best_pinn_run = y_pred_pinn
                    best_pinn_title = i

            # Besten-Durchläufe FNN & PINN
            self.visualizer.plot_best_runs(np.linspace(0, 3, 100), self.y_test, best_fnn_run, best_pinn_run, str(elem), best_fnn_title, best_pinn_title)
            best_fnn_error_list.append(lowest_fnn_rmse)
            best_pinn_error_list.append(lowest_pinn_rmse)

            # Mittelwerte und Standardabweichungen der Werte berechnen, sowie Durchschnitts-RMSE
            fnn_values = self.solve_mean_over_five_runs(fnn_prediction_list, rmse_fnn_list)
            fnn_error_list.append(fnn_values.rmse_mean)
            fnn_error_standard_deviation_list.append(fnn_values.rmse_standard_deviation)

            pinn_values = self.solve_mean_over_five_runs(pinn_prediction_list, rmse_pinn_list)
            pinn_error_list.append(pinn_values.rmse_mean)
            pinn_error_standard_deviation_list.append(pinn_values.rmse_standard_deviation)

            self.visualizer.plot_netz_grafischer_vergleich(np.linspace(0, 3, 100), self.y_test, fnn_values.mean, fnn_values.standard_deviation, pinn_values.mean, pinn_values.standard_deviation, str(elem))

            with open("data/data_szen_two.txt", "a") as file:
                file.write("Intensität " + str(elem) + "\n")

                file.write("Best FNN Durchlauf: " + str(best_fnn_title + 1) + "\n")
                file.write(" ".join(map(str, best_fnn_run.flatten())) + "\n")
                file.write("FNN-Best-RMSE: " + "\n")
                file.write(str(lowest_fnn_rmse) + "\n")

                file.write("Best PINN Durchlauf: " + str(best_pinn_title + 1) + "\n")
                file.write(" ".join(map(str, best_pinn_run.flatten())) + "\n")
                file.write("PINN-Best-RMSE: " + "\n")
                file.write(str(lowest_pinn_rmse) + "\n")

                file.write("\n")

                file.write("FNN-Mittelwerte & Standardabweichung: " + "\n")
                file.write(" ".join(map(str, fnn_values.mean.flatten())) + "\n")
                file.write(" ".join(map(str, fnn_values.standard_deviation.flatten())) + "\n")

                file.write("\n")

                file.write("PINN-Mittelwerte & Standardabweichung: " + "\n")
                file.write(" ".join(map(str, pinn_values.mean.flatten())) + "\n")
                file.write(" ".join(map(str, pinn_values.standard_deviation.flatten())) + "\n")

                file.write("-" * 40 + "\n")

        self.visualizer.plot_rausch_vergleich(self.rauschen, fnn_error_list, pinn_error_list, fnn_error_standard_deviation_list, pinn_error_standard_deviation_list)
        with open("data/data_szen_two.txt", "a") as file:
            file.write("\n")

            file.write("Rauschintensität" + "\n")
            file.write(" ".join(map(str, self.rauschen)))

            file.write("\n")

            file.write("FNN-RMSE: " + "\n")
            file.write(" ".join(map(str, fnn_error_list)) + "\n")
            file.write(" ".join(map(str, fnn_error_standard_deviation_list)) + "\n")

            file.write("\n")

            file.write("PINN-RMSE: " + "\n")
            file.write(" ".join(map(str, pinn_error_list)) + "\n")
            file.write(" ".join(map(str, pinn_error_standard_deviation_list)) + "\n")
