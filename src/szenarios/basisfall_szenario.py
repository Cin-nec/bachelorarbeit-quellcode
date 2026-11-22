from src import model
from src.szenarios.szenario_creator import SzenarioCreator
import numpy as np
import tensorflow as tf

class BasisfallSzenario(SzenarioCreator):
    """
    Repräsentiert das Szenario 1 - Basisfall
    """

    def __init__(self, t_span, vec_0, epochs):
        super().__init__(t_span, vec_0, epochs)

    def solve_basisfall(self):
        """
        Szenario 1 - Basisfall
        Löst das gesamte Szenario und speichert die Lösung automatisch ab.
        """
        # Trainingsdaten
        pendel_data_train = self.generator.generate_pendel_data(self.t_span, self.vec_0, t_eval=np.linspace(0, 3, 100))

        # Speichert Root Mean Squared Error Werte der einzelnen Durchläufe
        rmse_knn_list = []
        rmse_pinn_list = []

        knn_prediction_list = []
        pinn_prediction_list = []

        # Trainingsschleife
        for i in range(self.train_iterations):

            # Trainingsdaten für das Feedforward-Modell
            x_train = np.array(pendel_data_train.t).reshape(-1, 1)
            y_train = pendel_data_train.y[0].reshape(-1, 1)

            # Training des Feedforward-Modells:
            y_pred = self.train_feedforward(x_train, y_train)

            # PINN - Training
            y_pred_pinn = self.train_pinn(x_train, y_train)

            # Ergebnisse hinzufügen
            knn_prediction_list.append(y_pred)
            pinn_prediction_list.append(y_pred_pinn)

            # Root Mean Squared Error Berechnen
            rmse_knn = self.root_mean_squared_error(self.y_test, y_pred)
            rmse_pinn = self.root_mean_squared_error(self.y_test, y_pred_pinn)
            rmse_knn_list.append(rmse_knn)
            rmse_pinn_list.append(rmse_pinn)

        knn_values = self.solve_mean_over_five_runs(knn_prediction_list, rmse_knn_list)

        pinn_values = self.solve_mean_over_five_runs(pinn_prediction_list, rmse_pinn_list)

        with open("data/data_szen_one.txt", "a") as file:
            file.write("KNN\n")
            file.write(f"RMSE: {knn_values.rmse_mean} \n")
            file.write(f"RMSE-Standardabweichung: {knn_values.rmse_standard_deviation} \n")
            file.write("KNN Ergebnisse Durchlauf 1 bis 5 \n")
            for elem in knn_prediction_list:
                line = " ".join(map(str, elem.flatten()))
                file.write(line + "\n")

            file.write("Mittelwert/Standardabweichung KNN")
            file.write(" ".join(map(str, knn_values.mean.flatten())) + "\n")
            file.write(" ".join(map(str, knn_values.standard_deviation.flatten())) + "\n")

            file.write("-" * 40 + "\n")

            file.write("PINN\n")
            file.write(f"RMSE: {pinn_values.rmse_mean} \n")
            file.write(f"RMSE-Standardabweichung: {pinn_values.rmse_standard_deviation} \n")
            file.write("PINN Ergebnisse Durchlauf 1 bis 5 \n")

            for elem in pinn_prediction_list:
                line = " ".join(map(str, elem.flatten()))
                file.write(line + "\n")

            file.write("Mittelwert/Standardabweichung PINN")
            file.write(" ".join(map(str, pinn_values.mean.flatten())) + "\n")
            file.write(" ".join(map(str, pinn_values.standard_deviation.flatten())) + "\n")

        self.visualizer.plot_five_graphs(self.x_test, knn_prediction_list[0], knn_prediction_list[1], knn_prediction_list[2], knn_prediction_list[3], knn_prediction_list[4], knn_values.mean, "Fünf Durchläufe beim Feedforward-Netzwerk")
        self.visualizer.plot_five_graphs(self.x_test, pinn_prediction_list[0], pinn_prediction_list[1], pinn_prediction_list[2], pinn_prediction_list[3], pinn_prediction_list[4], pinn_values.mean, "Fünf Durchläufe beim Physics-Informed Neural Network")
        self.visualizer.plot_netz_grafischer_vergleich(self.x_test, self.y_test, knn_values.mean, knn_values.standard_deviation, pinn_values.mean, pinn_values.standard_deviation, "vergleich.png")
