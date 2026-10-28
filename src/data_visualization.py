import matplotlib.pyplot as plt


class DataVisualizer:
    def __init__(self):
        pass

    def plot_pendel_data(self, data):
        plt.plot(data.t, data.y[0], color='red', label="Exakte Lösung")
        plt.title(r'Datenerzeugung')
        plt.xlabel(r"$t$")
        plt.ylabel(r"$\vartheta$")
        plt.grid(True, linestyle='--', alpha=0.5)
        plt.legend()

        plt.tight_layout()
        plt.show()

    def plot_pendel_rauschen_data(self, data_pendel, data_rausch):
        plt.plot(data_pendel.t, data_pendel.y[0], color='red', label="Exakte Lösung")
        plt.scatter(data_pendel.t, data_rausch, color='blue', label="Verrauschte Sensordaten")
        plt.title(r'Datenerzeugung und künstliches Rauschen')
        plt.xlabel(r"$t$")
        plt.ylabel(r"$\vartheta$")
        plt.grid(True, linestyle='--', alpha=0.5)
        plt.legend()

        plt.tight_layout()
        plt.show()

    def plot_netz_vergleich(self, test_zeitpunkte, test_daten, zeitpunkte, knn_vorhersage, pinn_vorhersage):
        plt.figure(figsize=(10, 5))
        plt.scatter(test_zeitpunkte, test_daten, color='red', label='Echte Daten', alpha=0.6) # Testdaten
        plt.plot(zeitpunkte, knn_vorhersage, color='blue', linewidth=2, label='KNN Vorhersage') # Klassisches neuronales Netz
        plt.plot(zeitpunkte, pinn_vorhersage, color='green', linewidth=2, label='PINN Vorhersage') # PINN
        plt.title('Pendelbewegung: Echte Daten vs. KNN-Vorhersage vs. PINN-Vorhersage')
        plt.xlabel('Zeit t [s]')
        plt.ylabel('Auslenkung $\\vartheta(t)$ [rad]')
        plt.legend()
        plt.grid(True)
        plt.show()
