from src.szenarios.szenario_creator import SzenarioCreator
import numpy as np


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

        # Trainingsdaten für das Feedforward-Modell
        x_train = np.array(pendel_data_train.t).reshape(-1, 1)
        y_train = pendel_data_train.y[0].reshape(-1, 1)

        # Speichert Root Mean Squared Error Werte der einzelnen Durchläufe
        rmse_fnn_list = []
        rmse_pinn_list = []

        fnn_prediction_list = []
        pinn_prediction_list = []

        fnn_energy_list = []
        pinn_energy_list = []

        # Trainingsschleife
        for i in range(self.train_iterations):

            # Training des Feedforward-Modells:
            y_pred, dy_pred = self.train_feedforward(x_train, y_train)

            # PINN - Training
            y_pred_pinn, dy_dt_pred_pinn = self.train_pinn(x_train, y_train)

            # Energieauswertung
            fnn_total_energy = self.calculate_total_energy(y_pred.reshape(-1, 1), dy_pred.reshape(-1, 1))
            fnn_energy_list.append(fnn_total_energy)
            pinn_total_energy = self.calculate_total_energy(y_pred_pinn.reshape(-1, 1), dy_dt_pred_pinn.reshape(-1, 1))
            pinn_energy_list.append(pinn_total_energy)

            # Ergebnisse hinzufügen
            fnn_prediction_list.append(y_pred)
            pinn_prediction_list.append(y_pred_pinn)

            # Root Mean Squared Error Berechnen
            rmse_fnn = self.root_mean_squared_error(self.y_test, y_pred)
            rmse_pinn = self.root_mean_squared_error(self.y_test, y_pred_pinn)
            rmse_fnn_list.append(rmse_fnn)
            rmse_pinn_list.append(rmse_pinn)

        fnn_values = self.solve_mean_over_five_runs(fnn_prediction_list, rmse_fnn_list)

        pinn_values = self.solve_mean_over_five_runs(pinn_prediction_list, rmse_pinn_list)

        fnn_energy_np = np.array(fnn_energy_list)
        fnn_energy_mean_list = np.mean(np.array(fnn_energy_np), axis=0)
        fnn_energy_standard_deviation_list = np.std(np.array(fnn_energy_np), axis=0)

        pinn_energy_np = np.array(pinn_energy_list)
        pinn_energy_mean_list = np.mean(np.array(pinn_energy_np), axis=0)
        pinn_energy_standard_deviation_list = np.std(np.array(pinn_energy_np), axis=0)

        test_energy_total = self.calculate_total_energy(self.y_test, self.dy_test)

        self.visualizer.plot_netz_grafischer_vergleich_energy(self.x_test, test_energy_total, fnn_energy_mean_list, fnn_energy_standard_deviation_list, pinn_energy_mean_list, pinn_energy_standard_deviation_list)

        with open("data/data_szen_one.txt", "a") as file:
            file.write("FNN\n")
            file.write(f"RMSE: {fnn_values.rmse_mean} \n")
            file.write(f"RMSE-Standardabweichung: {fnn_values.rmse_standard_deviation} \n")
            file.write("FNN Ergebnisse Durchlauf 1 bis 5 \n")
            for elem in fnn_prediction_list:
                line = " ".join(map(str, elem.flatten()))
                file.write(line + "\n")

            file.write("Mittelwert/Standardabweichung FNN \n")
            file.write(" ".join(map(str, fnn_values.mean.flatten())) + "\n")
            file.write(" ".join(map(str, fnn_values.standard_deviation.flatten())) + "\n")

            file.write("-" * 40 + "\n")

            file.write("PINN\n")
            file.write(f"RMSE: {pinn_values.rmse_mean} \n")
            file.write(f"RMSE-Standardabweichung: {pinn_values.rmse_standard_deviation} \n")
            file.write("PINN Ergebnisse Durchlauf 1 bis 5 \n")

            for elem in pinn_prediction_list:
                line = " ".join(map(str, elem.flatten()))
                file.write(line + "\n")

            file.write("Mittelwert/Standardabweichung PINN \n")
            file.write(" ".join(map(str, pinn_values.mean.flatten())) + "\n")
            file.write(" ".join(map(str, pinn_values.standard_deviation.flatten())) + "\n")

            file.write("\n")
            file.write("FNN-Gesamtenergie & Standardabweichung: " + "\n")
            file.write(" ".join(map(str, fnn_energy_mean_list.flatten())) + "\n")
            file.write(" ".join(map(str, fnn_energy_standard_deviation_list.flatten())) + "\n")

            file.write("PINN-Gesamtenergie & Standardabweichung: " + "\n")
            file.write(" ".join(map(str, pinn_energy_mean_list.flatten())) + "\n")
            file.write(" ".join(map(str, pinn_energy_standard_deviation_list.flatten())) + "\n")

        self.visualizer.plot_five_graphs(self.x_test, fnn_prediction_list[0], fnn_prediction_list[1], fnn_prediction_list[2], fnn_prediction_list[3], fnn_prediction_list[4], fnn_values.mean, "Fünf Durchläufe beim Feedforward-Netzwerk")
        self.visualizer.plot_five_graphs(self.x_test, pinn_prediction_list[0], pinn_prediction_list[1], pinn_prediction_list[2], pinn_prediction_list[3], pinn_prediction_list[4], pinn_values.mean, "Fünf Durchläufe beim Physics-Informed Neural Network")
        self.visualizer.plot_netz_grafischer_vergleich(x_train, y_train, fnn_values.mean, fnn_values.standard_deviation, pinn_values.mean, pinn_values.standard_deviation, "vergleich.png")
