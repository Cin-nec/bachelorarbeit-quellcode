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

# Trainingsdurchläufe
train_iterations = 5

# Listen mit Trainingsergebnissen
knn_prediction_list = []
pinn_prediction_list = []

# Datengenerierung
generator = data_generation.PendelDataGenerator()

# Konfigurationsparameter
t_span = [0, 3]  # Zeitspanne
vec_0 = np.array([np.pi/2, 0])

# Solver ausführen für Testdaten
pendel_data_test = generator.generate_pendel_data(t_span, vec_0, t_eval=np.linspace(0, 3, 100))

# Testdaten
x_test = np.array(pendel_data_test.t).reshape(-1, 1)
y_test = pendel_data_test.y[0].reshape(-1, 1)

# Rausch-List
rauschen = [0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 1]

# Error-List
knn_error_list = []
pinn_error_list = []

for elem in rauschen:
    for i in range(train_iterations):
        print(f"Trainingsdurchlauf: {i}")
        # Einfaches Feedforward-Modell
        feedforward_model = model.PendelFNN()

        # Solver ausführen für Trainingsdaten
        pendel_data_train = generator.generate_pendel_data(t_span, vec_0, t_eval=np.linspace(0, 3, 100))

        # Gausssches Rauschen zu den Trainingsdaten hinzufügen
        pendel_data_train_rausch = generator.add_gauss_rauschen(pendel_data_train.y[0], 0, 10)

        # Trainingsdaten für das Feedforward-Modell
        x_train = np.array(pendel_data_train.t).reshape(-1, 1)
        y_train = pendel_data_train.y[0].reshape(-1, 1)

        # Hyperparameter
        epochs = 1000
        batch_size = len(x_train)

        # Training des Feedforward-Modells:
        feedforward_model.compile(optimizer='adam', loss='mean_squared_error', metrics=['mean_absolute_error'])
        history = feedforward_model.fit(x_train, y_train, batch_size, epochs)
        y_pred = feedforward_model.predict(x_test)

        # PINN - Konfiguration
        pinn_model = model.PendelFNN()

        theta_data = pendel_data_train.y[0].reshape(-1, 1)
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


    # Funktion um den Root Mean Squared Error zu berechnen
    def root_mean_squared_error(data_list, prediction_list):
        return np.sqrt(np.mean(np.square((data_list - prediction_list))))


    # Mittelwerte und Standardabweichungen der Werte berechnen, sowie RMSE
    knn_np = np.array(knn_prediction_list)
    knn_mean_list = np.mean(np.array(knn_np), axis=0)
    knn_standard_deviation_list = np.std(knn_np, axis=0)
    knn_squared_error = root_mean_squared_error(y_test, knn_mean_list.tolist())
    knn_error_list.append(knn_squared_error)

    pinn_np = np.array(pinn_prediction_list)
    pinn_mean_list = np.mean(np.array(pinn_np), axis=0)
    pinn_standard_deviation_list = np.std(np.array(pinn_np), axis=0)
    pinn_squared_error = root_mean_squared_error(y_test, pinn_mean_list.tolist())
    pinn_error_list.append(pinn_squared_error)

    name="durchlauf" + str(elem)

    visualizer.plot_netz_grafischer_vergleich(np.linspace(0, 3, 100), y_test, knn_mean_list, knn_standard_deviation_list, pinn_mean_list, pinn_standard_deviation_list, name)

visualizer.plot_rausch_vergleich(rauschen, knn_error_list, pinn_error_list)

# Visuelle Darstellung der Ergebnisse
#visualizer.plot_five_graphs(np.linspace(0, 3, 100), knn_np[0], knn_np[1], knn_np[2], knn_np[3], knn_np[4], knn_mean_list, "Fünf Durchläufe beim Feedforward-Netzwerk",)
#visualizer.plot_five_graphs(np.linspace(0, 3, 100), pinn_np[0], pinn_np[1], pinn_np[2], pinn_np[3], pinn_np[4], pinn_mean_list, "Fünf Durchläufe beim Physics-Informed Neural Network",)

