from pathlib import Path

import matplotlib.pyplot as plt


class DataVisualizer:
    def __init__(self):
        self.colors = {
            1: 'red',
            2: 'blue',
            3: 'green',
            4: 'yellow',
            5: 'violet',
        }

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

    def plot_netz_grafischer_vergleich(self, zeitpunkte, testdaten, knn_mean, knn_sd, pinn_mean, pinn_sd, name):
        plt.figure(figsize=(10, 5))
        plt.scatter(zeitpunkte, testdaten.flatten(), color='black', label='Testdaten')
        plt.plot(zeitpunkte, knn_mean.flatten(), color='royalblue', linewidth=2, label='KNN Vorhersage')
        plt.fill_between(zeitpunkte, (knn_mean - knn_sd).flatten(), (knn_mean + knn_sd).flatten(), color='cornflowerblue', alpha=0.2)
        plt.plot(zeitpunkte, pinn_mean.flatten(), color='indianred', linewidth=2, label='PINN Vorhersage')
        plt.fill_between(zeitpunkte, (pinn_mean - pinn_sd).flatten(), (pinn_mean + pinn_sd).flatten(), color='lightcoral', alpha=0.2)
        plt.title('Pendelbewegung: Testdaten vs. KNN-Vorhersage vs. PINN-Vorhersage')
        plt.xlabel('Zeit t [s]')
        plt.ylabel('Auslenkung $\\vartheta(t)$ [rad]')
        plt.legend()
        plt.grid(True)

        download = Path.home() / 'Downloads'
        pfad = download / name
        plt.savefig(pfad, dpi=300)
        plt.close()

    def plot_five_graphs(self, zeitpunkte, lauf_1, lauf_2, lauf_3, lauf_4, lauf_5, mean, title):
        plt.figure(figsize=(10, 5))
        plt.plot(zeitpunkte, lauf_1.flatten(), color=self.colors[1], label='Durchlauf 1')
        plt.plot(zeitpunkte, lauf_2.flatten(), color=self.colors[2], label='Durchlauf 2')
        plt.plot(zeitpunkte, lauf_3.flatten(), color=self.colors[3], label='Durchlauf 3')
        plt.plot(zeitpunkte, lauf_4.flatten(), color=self.colors[4], label='Durchlauf 4')
        plt.plot(zeitpunkte, lauf_5.flatten(), color=self.colors[5], label='Durchlauf 5')
        plt.plot(zeitpunkte, mean, color='black', label='Durchschnittswert')
        plt.title(title)
        plt.xlabel('Zeit t [s]')
        plt.ylabel('Auslenkung $\\vartheta(t)$ [rad]')
        plt.legend()
        plt.grid(True)
        plt.show()

    def plot_rausch_vergleich(self, rauschen, knn_ergebnis, pinn_ergebnis, knn_abweichung, pinn_abweichung):
        plt.figure(figsize=(10, 5))
        plt.errorbar(rauschen, knn_ergebnis, yerr=knn_abweichung, marker='o', linestyle='-', color='royalblue', label='KNN-RMSE', capsize=4)
        plt.errorbar(rauschen, pinn_ergebnis, yerr=pinn_abweichung, marker='o', linestyle='-', color='indianred', label='PINN-RMSE', capsize=4)
        plt.title("Durchschnittswerte des RMSE bei unterschiedlicher Rauschintensität")
        plt.xlabel('Rauschintensität')
        plt.ylabel('Root Mean Squared Error')
        plt.legend()
        plt.grid(True)

        download = Path.home() / 'Downloads'
        name = "rauschen.png"
        pfad = download / name
        plt.savefig(pfad, dpi=300)
        plt.close()

    def plot_best_runs(self, zeitpunkte, testdaten, knn_data, pinn_data, rauschen, knn_index, pinn_index):
        plt.figure(figsize=(10, 5))
        plt.scatter(zeitpunkte, testdaten.flatten(), color='black', label='Testdaten')
        plt.plot(zeitpunkte, knn_data.flatten(), color=self.colors[knn_index], label='KNN: Durchlauf' + str(knn_index))
        plt.plot(zeitpunkte, pinn_data.flatten(), color=self.colors[pinn_index], label='PINN: ' + str(pinn_index))
        plt.title('Bester Durchlauf KNN vs. PINN bei Rauschintensität ' + rauschen)
        plt.xlabel('Zeit t [s]')
        plt.ylabel('Auslenkung $\\vartheta(t)$ [rad]')
        plt.legend()
        plt.grid(True)
        download = Path.home() / 'Downloads'
        name = "best_runs" + rauschen + ".png"
        pfad = download / name
        plt.savefig(pfad, dpi=300)
        plt.close()