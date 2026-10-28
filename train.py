import src.model as model
import src.data_generation as data_generation
import src.data_visualization as data_visualization
import src.data_generation as input
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from src.trainer import Trainer

# Einfaches Feedforward-Modell
feedforward_model = model.PendelFNN()

# Datengenerierung
generator = data_generation.PendelDataGenerator()

# Datenvisualisierung
visualizer = data_visualization.DataVisualizer()

# Konfigurationsparameter

t_span = [0, 3] # Zeitspanne
"""
vec_0 = np.array([np.pi/2, 0])
t_eval = np.linspace(0, 10, 100)
"""

# Solver ausführen für Trainingsdaten
pendel_data_train = generator.generate_pendel_data(t_span, np.array([np.pi/2, 0]), t_eval=np.linspace(0, 3, 1))

# Solver ausführen für Testdaten
pendel_data_test = generator.generate_pendel_data(t_span, np.array([np.pi/2, 0]), t_eval=np.linspace(0, 3, 100))

# Gausssches Rauschen zu den Trainingsdaten hinzufügen
#pendel_data_train_rausch = generator.add_gauss_rauschen(pendel_data_train.y[0], 0, 10)


# Trainings- und Testdaten für das Feedforward-Modell
x_train = np.array(pendel_data_train.t).reshape(-1, 1)
x_test = np.array(pendel_data_test.t).reshape(-1, 1)

y_train = pendel_data_train.y[0].reshape(-1, 1)
y_test = pendel_data_test.y[0].reshape(-1, 1)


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

# Visuelle Darstellung der Ergebnisse
visualizer.plot_netz_vergleich(x_train, y_train, x_test, y_pred, y_pred_pinn)

#visualizer.plot_pendel_data(pendel_data_train)
#visualizer.plot_pendel_rauschen_data(pendel_data_train, pendel_data_train_rausch)