import src.model as model
import src.data_generation as data_generation
import src.data_visualization as data_visualization
import src.data_generation as input
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from src.trainer import Trainer

# Datenvisualisierung
visualizer = data_visualization.DataVisualizer()

# Datengenerierung
generator = data_generation.PendelDataGenerator()

# Konfigurationsparameter
t_span = [0, 3]  # Zeitspanne
vec_0 = np.array([np.pi/2, 0])

# Anzahl Datenpunkte
anz_data = [50, 20, 10, 5, 2, 1]

# Solver ausführen für Testdaten
pendel_data_test = generator.generate_pendel_data(t_span, vec_0, t_eval=np.linspace(0, 3, 100))

# Testdaten
x_test = np.array(pendel_data_test.t).reshape(-1, 1)
y_test = pendel_data_test.y[0].reshape(-1, 1)

# Trainingsdurchläufe
train_iterations = 5

# Listen mit Trainingsergebnissen
knn_prediction_list = []
pinn_prediction_list = []

# Error-List und Abweichungen
knn_error_list = []
pinn_error_list = []

knn_error_standard_deviation_list = []
pinn_error_standard_deviation_list = []

# Error-List für die besten Durchläufe
best_knn_error_list = []
best_pinn_error_list = []

# Funktion um den Root Mean Squared Error zu berechnen
def root_mean_squared_error(data_list, prediction_list):
    return np.sqrt(np.mean(np.square((data_list - prediction_list))))

for elem in anz_data:
    pendel_data_train = generator.generate_pendel_data(t_span, vec_0, t_eval=np.linspace(0, 3, elem))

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

    if elem != 0:
        for i in range(train_iterations):
            print(f"Trainingsdurchlauf: {i}")

            # Feedforward-Modell
            feedforward_model = model.PendelFNN()

            # Trainingsdaten für das Feedforward-Modell
            x_train = np.array(pendel_data_train.t).reshape(-1, 1)
            y_train = pendel_data_train.reshape(-1, 1)

            # Hyperparameter
            epochs = 1000
            batch_size = len(x_train)

            # Training des Feedforward-Modells:
            feedforward_model.compile(optimizer='adam', loss='mean_squared_error', metrics=['mean_absolute_error'])
            history = feedforward_model.fit(x_train, y_train, batch_size, epochs)
            y_pred = feedforward_model.predict(x_test)

            # PINN - Konfiguration
            pinn_model = model.PendelFNN()

            theta_data = pendel_data_train.reshape(-1, 1)
            t_phys = np.linspace(0, 3, 1000).reshape(-1, 1)
            t_initial = [np.pi / 2, 0]

            # Training des PINN
            trainer = Trainer()
            trainer.train_pinn(x_train, theta_data, t_phys, t_initial, pinn_model, epochs=1000)

            t_test_tensor = tf.cast(x_test, tf.float32)
            y_pred_tensor = pinn_model(t_test_tensor)
            y_pred_pinn = y_pred_tensor.numpy()

            # Ergebnisse den Listen hinzufügen
            knn_prediction_list.append(y_pred)
            pinn_prediction_list.append(y_pred_pinn)

            # Root Mean Squared Error Berechnen
            rmse_knn = root_mean_squared_error(y_test, y_pred)
            rmse_pinn = root_mean_squared_error(y_test, y_pred_pinn)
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
            visualizer.plot_best_runs_train(np.linspace(0, 3, 100), y_test, x_train, y_train, best_knn_run, best_pinn_run, elem, best_knn_title, best_pinn_title)
            best_knn_error_list.append(lowest_knn_rmse)
            best_pinn_error_list.append(lowest_pinn_rmse)

            # Mittelwerte und Standardabweichungen der Werte berechnen, sowie Durchschnitts-RMSE
            knn_np = np.array(knn_prediction_list)
            knn_mean_list = np.mean(np.array(knn_np), axis=0)
            knn_standard_deviation_list = np.std(knn_np, axis=0)
            knn_squared_error = np.mean(rmse_knn_list)
            knn_squared_error_standard_deviation = np.std(np.array(rmse_knn_list))
            knn_error_list.append(knn_squared_error)
            knn_error_standard_deviation_list.append(knn_squared_error_standard_deviation)

            pinn_np = np.array(pinn_prediction_list)
            pinn_mean_list = np.mean(np.array(pinn_np), axis=0)
            pinn_standard_deviation_list = np.std(np.array(pinn_np), axis=0)
            pinn_squared_error = np.mean(rmse_pinn_list)
            pinn_squared_error_standard_deviation = np.std(np.array(rmse_pinn_list))
            pinn_error_list.append(pinn_squared_error)
            pinn_error_standard_deviation_list.append(pinn_squared_error_standard_deviation)

            visualizer.plot_netz_grafischer_vergleich_train(np.linspace(0, 3, 100), y_test, x_train, y_train, knn_mean_list, knn_standard_deviation_list, pinn_mean_list, pinn_standard_deviation_list, elem)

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
                file.write(" ".join(map(str, knn_mean_list.flatten())) + "\n")
                file.write(" ".join(map(str, knn_standard_deviation_list.flatten())) + "\n")

                file.write("\n")

                file.write("PINN-Mittelwerte & Standardabweichung: " + "\n")
                file.write(" ".join(map(str, pinn_mean_list.flatten())) + "\n")
                file.write(" ".join(map(str, pinn_standard_deviation_list.flatten())) + "\n")

                file.write("-" * 40 + "\n")

visualizer.plot_rausch_vergleich(anz_data, knn_error_list, pinn_error_list, knn_error_standard_deviation_list, pinn_error_standard_deviation_list)
with open("data/data_szen_two.txt", "a") as file:
    file.write("\n")

    file.write("Anzahl Datenpunkte" + "\n")
    file.write(" ".join(map(str, anz_data)))

    file.write("\n")

    file.write("knn-rmse: " + "\n")
    file.write(" ".join(map(str, knn_error_list)) + "\n")
    file.write(" ".join(map(str, knn_error_standard_deviation_list)) + "\n")

    file.write("\n")

    file.write("pinn-rmse: " + "\n")
    file.write(" ".join(map(str, pinn_error_list)) + "\n")
    file.write(" ".join(map(str, pinn_error_standard_deviation_list)) + "\n")