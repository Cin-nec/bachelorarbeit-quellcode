from pathlib import Path

import matplotlib.pyplot as plt


class DataVisualizer:
    def __init__(self):
        self.colors = {
            0: 'red',
            1: 'blue',
            2: 'green',
            3: 'yellow',
            4: 'violet',
        }

        self.colors_pinn = {
            0: 'firebrick',
            1: 'darkblue',
            2: 'darkgreen',
            3: 'gold',
            4: 'purple'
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

    def plot_pendel_rauschen_data(self, data_pendel, data_rausch, name):
        plt.plot(data_pendel.t, data_pendel.y[0], color='red', label="Exakte Lösung")
        plt.scatter(data_pendel.t, data_rausch, color='blue', label="Verrauschte Sensordaten")
        plt.title(r'Datenerzeugung und künstliches Rauschen')
        plt.xlabel(r"$t$")
        plt.ylabel(r"$\vartheta$")
        plt.grid(True, linestyle='--', alpha=0.5)
        plt.legend()

        plt.tight_layout()
        download = Path.home() / 'Downloads'
        namepath = name + "data" + ".png"
        pfad = download / namepath
        plt.savefig(pfad, dpi=300)
        plt.close()

        #plt.show()

    def plot_netz_vergleich(self, test_zeitpunkte, test_daten, zeitpunkte, knn_vorhersage, pinn_vorhersage, name):
        plt.figure(figsize=(10, 5))
        plt.scatter(test_zeitpunkte, test_daten, color='red', label='Echte Daten', alpha=0.6) # Testdaten
        plt.plot(zeitpunkte, knn_vorhersage, color='blue', linewidth=2, label='KNN Vorhersage') # Klassisches neuronales Netz
        plt.plot(zeitpunkte, pinn_vorhersage, color='green', linewidth=2, label='PINN Vorhersage') # PINN
        plt.title('Pendelbewegung: Echte Daten vs. KNN-Vorhersage vs. PINN-Vorhersage')
        plt.xlabel('Zeit t [s]')
        plt.ylabel('Auslenkung $\\vartheta(t)$ [rad]')
        plt.legend()
        plt.grid(True)

        plt.tight_layout()
        download = Path.home() / 'Downloads'
        pathname = name + "vergleich" + ".png"
        pfad = download / pathname
        plt.savefig(pfad, dpi=300)
        plt.close()
        #plt.show()

    def plot_netz_grafischer_vergleich(self, zeitpunkte, testdaten, knn_mean, knn_sd, pinn_mean, pinn_sd, elem):
        plt.figure(figsize=(10, 5))
        plt.scatter(zeitpunkte.flatten(), testdaten.flatten(), color='black', label='Testdaten')
        plt.plot(zeitpunkte.flatten(), knn_mean.flatten(), color='royalblue', linewidth=2, label='KNN Vorhersage')
        plt.fill_between(zeitpunkte.flatten(), (knn_mean - knn_sd).flatten(), (knn_mean + knn_sd).flatten(), color='cornflowerblue', alpha=0.2)
        plt.plot(zeitpunkte.flatten(), pinn_mean.flatten(), color='indianred', linewidth=2, label='PINN Vorhersage')
        plt.fill_between(zeitpunkte.flatten(), (pinn_mean - pinn_sd).flatten(), (pinn_mean + pinn_sd).flatten(), color='lightcoral', alpha=0.2)
        plt.title(f'Testdaten vs. KNN-Vorhersage vs. PINN-Vorhersage bei Rauschintensität ' + elem)
        plt.xlabel('Zeit t [s]')
        plt.ylabel('Auslenkung $\\vartheta(t)$ [rad]')
        plt.legend()
        plt.grid(True)

        name = "durchlauf" + elem + ".png"

        download = Path.home() / 'Downloads'
        pfad = download / name
        plt.savefig(pfad, dpi=300)
        plt.show()

    def plot_netz_grafischer_vergleich_train(self, zeitpunkte, testdaten, zeitpunkte_train, traindaten, knn_mean, knn_sd, pinn_mean, pinn_sd, elem):
        plt.figure(figsize=(10, 5))
        plt.plot(zeitpunkte.flatten(), testdaten.flatten(), color='black', label='Testdaten')
        plt.scatter(zeitpunkte_train.flatten(), traindaten.flatten(), color='orange', label='Trainingsdaten')
        plt.plot(zeitpunkte.flatten(), knn_mean.flatten(), color='royalblue', linewidth=2, label='KNN Vorhersage')
        plt.fill_between(zeitpunkte.flatten(), (knn_mean - knn_sd).flatten(), (knn_mean + knn_sd).flatten(), color='cornflowerblue', alpha=0.2)
        plt.plot(zeitpunkte.flatten(), pinn_mean.flatten(), color='indianred', linewidth=2, label='PINN Vorhersage')
        plt.fill_between(zeitpunkte.flatten(), (pinn_mean - pinn_sd).flatten(), (pinn_mean + pinn_sd).flatten(), color='lightcoral', alpha=0.2)
        if(elem == 1):
            plt.title(f'Testdaten und Trainingsdaten vs. KNN-Vorhersage vs. PINN-Vorhersage bei ' + str(elem) + ' Trainingspunkt')
        else:
            plt.title(f'Testdaten und Trainingsdaten vs. KNN-Vorhersage vs. PINN-Vorhersage bei ' + str(elem) + ' Trainingspunkten')
        plt.xlabel('Zeit t [s]')
        plt.ylabel('Auslenkung $\\vartheta(t)$ [rad]')
        plt.legend()
        plt.grid(True)

        name = "durchlauf" + str(elem) + ".png"

        download = Path.home() / 'Downloads'
        pfad = download / name
        plt.savefig(pfad, dpi=300)
        plt.show()

    def plot_netz_grafischer_vergleich_energy_one(self, zeitpunkte, test_energy, knn_mean, knn_sd, pinn_mean, pinn_sd):
        plt.figure(figsize=(10, 5))
        plt.plot(zeitpunkte.flatten(), test_energy.flatten(), color='black', label='Testdaten')
        plt.plot(zeitpunkte.flatten(), knn_mean.flatten(), color='royalblue', linewidth=2, label='KNN Vorhersage')
        plt.fill_between(zeitpunkte.flatten(), (knn_mean - knn_sd).flatten(), (knn_mean + knn_sd).flatten(), color='cornflowerblue', alpha=0.2)
        plt.plot(zeitpunkte.flatten(), pinn_mean.flatten(), color='indianred', linewidth=2, label='PINN Vorhersage')
        plt.fill_between(zeitpunkte.flatten(), (pinn_mean - pinn_sd).flatten(), (pinn_mean + pinn_sd).flatten(), color='lightcoral', alpha=0.2)
        plt.title(f'Gesamtenergie bei 1 Trainingspunkt: Testdaten vs. KNN vs. PINN')
        plt.xlabel('Zeit t [s]')
        plt.ylabel(r'Gesamtenergie $E_{\mathrm{gesamt}}(t)$ [Joule]')
        plt.legend()
        plt.grid(True)

        name = "durchlauf1_energy.png"

        download = Path.home() / 'Downloads'
        pfad = download / name
        plt.savefig(pfad, dpi=300)
        plt.show()

    def plot_five_graphs(self, zeitpunkte, lauf_1, lauf_2, lauf_3, lauf_4, lauf_5, mean, title):
        plt.figure(figsize=(10, 5))
        plt.plot(zeitpunkte, lauf_1.flatten(), color=self.colors[0], label='Durchlauf 1')
        plt.plot(zeitpunkte, lauf_2.flatten(), color=self.colors[1], label='Durchlauf 2')
        plt.plot(zeitpunkte, lauf_3.flatten(), color=self.colors[2], label='Durchlauf 3')
        plt.plot(zeitpunkte, lauf_4.flatten(), color=self.colors[3], label='Durchlauf 4')
        plt.plot(zeitpunkte, lauf_5.flatten(), color=self.colors[4], label='Durchlauf 5')
        plt.plot(zeitpunkte, mean, color='black', label='Verlauf der Mittelwerte')
        plt.title(title)
        plt.xlabel('Zeit t [s]')
        plt.ylabel('Auslenkung $\\vartheta(t)$ [rad]')
        plt.legend()
        plt.grid(True)

        download = Path.home() / 'Downloads'
        name = title + ".png"
        pfad = download / name
        plt.savefig(pfad, dpi=300)
        #plt.show()

    def plot_rausch_vergleich(self, rauschen, knn_ergebnis, pinn_ergebnis, knn_abweichung, pinn_abweichung):
        plt.figure(figsize=(10, 5))
        plt.errorbar(rauschen, knn_ergebnis, yerr=knn_abweichung, marker='o', linestyle='-', color='royalblue', label='KNN-RMSE', capsize=4)
        plt.errorbar(rauschen, pinn_ergebnis, yerr=pinn_abweichung, marker='o', linestyle='-', color='indianred', label='PINN-RMSE', capsize=4)
        plt.xscale('log')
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

    def plot_rmse_anz_data_vergleich(self, anz_data, knn_ergebnis, pinn_ergebnis, knn_abweichung, pinn_abweichung):
        plt.figure(figsize=(10, 5))
        plt.errorbar(anz_data, knn_ergebnis, yerr=knn_abweichung, marker='o', linestyle='-', color='royalblue', label='KNN-RMSE', capsize=4)
        plt.errorbar(anz_data, pinn_ergebnis, yerr=pinn_abweichung, marker='o', linestyle='-', color='indianred', label='PINN-RMSE', capsize=4)
        plt.xscale('log')
        plt.title("Durchschnittswerte des RMSE bei unterschiedlicher Anzahl an Trainingsdaten")
        plt.xlabel('Anzahl an Trainingsdaten')
        plt.ylabel('Root Mean Squared Error')
        plt.legend()
        plt.grid(True)

        download = Path.home() / 'Downloads'
        name = "anz_data.png"
        pfad = download / name
        plt.savefig(pfad, dpi=300)
        plt.close()

    def plot_best_runs(self, zeitpunkte, testdaten, knn_data, pinn_data, rauschen, knn_index, pinn_index):
        plt.figure(figsize=(10, 5))
        plt.scatter(zeitpunkte, testdaten.flatten(), color='black', label='Testdaten')
        plt.plot(zeitpunkte, knn_data, color='royalblue', label='KNN: Durchlauf ' + str(knn_index + 1))
        plt.plot(zeitpunkte, pinn_data, color='indianred', label='PINN: Durchlauf ' + str(pinn_index + 1))
        plt.title('Bester Durchlauf KNN vs. PINN bei Rauschintensität ' + rauschen)
        plt.xlabel('Zeit t [s]')
        plt.ylabel('Auslenkung $\\vartheta(t)$ [rad]')
        plt.legend()
        plt.grid(True)
        download = Path.home() / 'Downloads'
        name = "best_runs" + rauschen + ".png"
        pfad = download / name
        plt.savefig(pfad, dpi=300)
        plt.show()

    def plot_best_runs_train(self, zeitpunkte, testdaten, zeitpunkte_train, traindaten, knn_data, pinn_data, anz_data, knn_index, pinn_index):
        plt.figure(figsize=(10, 5))
        plt.plot(zeitpunkte, testdaten.flatten(), color='black', label='Testdaten')
        plt.scatter(zeitpunkte_train.flatten(), traindaten.flatten(), color='orange', label='Trainingsdaten')
        plt.plot(zeitpunkte, knn_data, color='royalblue', label='KNN: Durchlauf ' + str(knn_index + 1))
        plt.plot(zeitpunkte, pinn_data, color='indianred', label='PINN: Durchlauf ' + str(pinn_index + 1))
        if anz_data == 1:
            plt.title('Bester Durchlauf KNN vs. PINN bei einer Anzahl von ' + str(anz_data) + ' Trainingspunkt')
        else:
            plt.title('Bester Durchlauf KNN vs. PINN bei einer Anzahl von ' + str(anz_data) + ' Trainingspunkten')
        plt.xlabel('Zeit t [s]')
        plt.ylabel('Auslenkung $\\vartheta(t)$ [rad]')
        plt.legend()
        plt.grid(True)
        download = Path.home() / 'Downloads'
        name = "best_runs" + str(anz_data) + ".png"
        pfad = download / name
        plt.savefig(pfad, dpi=300)
        plt.show()

    def plot_pinn_with_zero_data(self, zeitpunkte, testdaten, pinn_vorhersage, pinn_sd):
        plt.figure(figsize=(10, 5))
        plt.plot(zeitpunkte.flatten(), testdaten.flatten(), color='black', label='Testdaten')
        plt.plot(zeitpunkte.flatten(), pinn_vorhersage.flatten(), color='indianred', linewidth=2, label='PINN Vorhersage')
        plt.fill_between(zeitpunkte.flatten(), (pinn_vorhersage - pinn_sd).flatten(), (pinn_vorhersage + pinn_sd).flatten(), color='lightcoral', alpha=0.2)
        plt.title(f'Testdaten vs. PINN-Vorhersage bei 0 Trainingspunkten')
        plt.xlabel('Zeit t [s]')
        plt.ylabel('Auslenkung $\\vartheta(t)$ [rad]')
        plt.legend()
        plt.grid(True)

        name = "durchlauf0.png"

        download = Path.home() / 'Downloads'
        pfad = download / name
        plt.savefig(pfad, dpi=300)
        plt.show()

    def plot_pinn_energy_with_zero_data(self, zeitpunkte, testdaten, pinn_vorhersage, pinn_sd):
        plt.figure(figsize=(10, 5))
        plt.plot(zeitpunkte.flatten(), testdaten.flatten(), color='black', label='Gesamtenergie der Testdaten')
        plt.plot(zeitpunkte.flatten(), pinn_vorhersage.flatten(), color='indianred', linewidth=2, label='Gesamtenergie im PINN')
        plt.fill_between(zeitpunkte.flatten(), (pinn_vorhersage - pinn_sd).flatten(), (pinn_vorhersage + pinn_sd).flatten(), color='lightcoral', alpha=0.2)
        plt.title(f'Gesamtenergie bei 0 Trainingspunkten: Testdaten vs. PINN')
        plt.xlabel('Zeit t [s]')
        plt.ylabel(r'Gesamtenergie $E_{\mathrm{gesamt}}(t)$ [Joule]')
        plt.legend()
        plt.grid(True)

        name = "durchlauf0_energy.png"

        download = Path.home() / 'Downloads'
        pfad = download / name
        plt.savefig(pfad, dpi=300)
        plt.show()

    def plot_best_pinn_runs_with_zero_data(self, zeitpunkte, testdaten, pinn_data, pinn_index):
        plt.figure(figsize=(10, 5))
        plt.plot(zeitpunkte, testdaten.flatten(), color='black', label='Testdaten')
        plt.plot(zeitpunkte, pinn_data, color='indianred', label='PINN: Durchlauf ' + str(pinn_index + 1))
        plt.title('Bester Durchlauf PINN bei einer Anzahl von 0 Trainingspunkten')
        plt.xlabel('Zeit t [s]')
        plt.ylabel('Auslenkung $\\vartheta(t)$ [rad]')
        plt.legend()
        plt.grid(True)
        download = Path.home() / 'Downloads'
        name = "best_runs0.png"
        pfad = download / name
        plt.savefig(pfad, dpi=300)
        plt.show()