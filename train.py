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

# Anfangskonfiguration Pendeldaten
"""
t_span = [0, 10]
vec_0 = np.array([np.pi/2, 0])
t_eval = np.linspace(0, 10, 100)
"""

# Solver ausführen für Trainingsdaten
pendel_data_train = generator.generate_pendel_data([0, 10], np.array([np.pi/2, 0]), t_eval=np.linspace(0, 10, 100))

# Solver ausführen für Testdaten
pendel_data_test = generator.generate_pendel_data([0, 15], np.array([np.pi/2, 0]), t_eval=np.linspace(10, 15, 50))


# Gausssches Rauschen hinzufügen
pendel_data_train_rausch = generator.add_gauss_rauschen(pendel_data_train.y[0], 0, 0.01)

#visualizer.plot_pendel_rauschen_data(pendel_data_train, pendel_rausch_data)

# Trainings- und Testdaten für das Feedforward-Modell
x_train = np.linspace(0, 10, 100).reshape(-1, 1)
x_test = np.linspace(0, 10, 100).reshape(-1, 1)

y_train = pendel_data_train_rausch.reshape(-1, 1)
y_test = pendel_data_train.y[0].reshape(-1, 1)

feedforward_model.compile(optimizer='adam', loss='mean_squared_error', metrics=['mean_absolute_error'])

history = feedforward_model.fit(x_train, y_train, epochs=500, batch_size=10)

y_pred = feedforward_model.predict(x_test)

#pinn
pinn_model = model.PendelFNN()
theta_data = pendel_data_train.y[0].reshape(-1, 1)
t_phys = np.linspace(0, 15, 1000).reshape(-1, 1)

trainer = Trainer()
trainer.train_pinn(x_train, theta_data, t_phys, pinn_model, epochs=1000)

t_test = np.linspace(0, 20, 1000).reshape(-1, 1)

t_test_tensor = tf.cast(t_test, tf.float32)

y_pred_tensor = pinn_model(t_test_tensor)

y_pred_pinn = y_pred_tensor.numpy()

"""
data_input = input.data_generation().reshape(-1,1)
x_train = np.linspace(0, 10, 100).reshape(-1, 1)

feedforward_model.compile(optimizer='adam', loss='mean_squared_error', metrics=['accuracy'])

history = feedforward_model.fit(x_train, data_input, epochs=500, batch_size=10)

x_test = np.linspace(0, 10, 500).reshape(-1, 1)

# 2. Das trainierte Modell um Vorhersagen bitten (Forward Pass)
y_pred = feedforward_model.predict(x_test)

"""
# 3. Visueller Vergleich: Echte Daten vs. Modell-Vorhersage
plt.figure(figsize=(10, 5))

# Echte Trainingspunkte (Kreuze oder Punkte)
plt.scatter(x_train, pendel_data_train_rausch, color='red', label='Echte Daten (Ground Truth)', alpha=0.6)

# Vorhersage-Kurve des neuronalen Netzes (Linie)
plt.plot(x_test, y_pred, color='blue', linewidth=2, label='MLP Vorhersage')

plt.plot(t_test, y_pred_pinn, color='green', linewidth=2, label='PINN Vorhersage')

plt.title('Pendelbewegung: Echte Daten vs. MLP-Vorhersage')
plt.xlabel('Zeit t [s]')
plt.ylabel('Auslenkung $\\theta(t)$ [rad]')
plt.legend()
plt.grid(True)
plt.show()
