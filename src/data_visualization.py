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
        namepath = name + "basicdata" + ".png"
        pfad = download / namepath
        plt.savefig(pfad, dpi=300)
        plt.show()

    def plot_netz_vergleich(self, test_zeitpunkte, test_daten, zeitpunkte, fnn_vorhersage, pinn_vorhersage, name):
        plt.figure(figsize=(10, 5))
        plt.scatter(test_zeitpunkte, test_daten, color='red', label='Echte Daten', alpha=0.6) # Testdaten
        plt.plot(zeitpunkte, fnn_vorhersage, color='blue', linewidth=2, label='FNN Vorhersage') # Klassisches neuronales Netz
        plt.plot(zeitpunkte, pinn_vorhersage, color='green', linewidth=2, label='PINN Vorhersage') # PINN
        plt.title('Pendelbewegung: Echte Daten vs. FNN-Vorhersage vs. PINN-Vorhersage')
        plt.xlabel('Zeit t [s]')
        plt.ylabel('Auslenkung $\\vartheta(t)$ [rad]')
        plt.legend()
        plt.grid(True)

        plt.tight_layout()
        download = Path.home() / 'Downloads'
        pathname = name + "netz_vergleich" + ".png"
        pfad = download / pathname
        plt.savefig(pfad, dpi=300)
        plt.show()

    def plot_netz_grafischer_vergleich(self, zeitpunkte, testdaten, fnn_mean, fnn_sd, pinn_mean, pinn_sd, elem):
        plt.figure(figsize=(10, 5))
        plt.scatter(zeitpunkte.flatten(), testdaten.flatten(), color='black', label='Testdaten')
        plt.plot(zeitpunkte.flatten(), fnn_mean.flatten(), color='royalblue', linewidth=2, label='FNN Vorhersage')
        plt.fill_between(zeitpunkte.flatten(), (fnn_mean - fnn_sd).flatten(), (fnn_mean + fnn_sd).flatten(), color='cornflowerblue', alpha=0.2)
        plt.plot(zeitpunkte.flatten(), pinn_mean.flatten(), color='indianred', linewidth=2, label='PINN Vorhersage')
        plt.fill_between(zeitpunkte.flatten(), (pinn_mean - pinn_sd).flatten(), (pinn_mean + pinn_sd).flatten(), color='lightcoral', alpha=0.2)
        plt.title(f'Testdaten vs. FNN-Vorhersage vs. PINN-Vorhersage bei Rauschintensität ' + elem)
        plt.xlabel('Zeit t [s]')
        plt.ylabel('Auslenkung $\\vartheta(t)$ [rad]')
        plt.legend()
        plt.grid(True)

        name = "rausch_durchlauf" + elem + ".png"

        download = Path.home() / 'Downloads'
        pfad = download / name
        plt.savefig(pfad, dpi=300)
        plt.show()

    def plot_netz_grafischer_vergleich_train(self, zeitpunkte, testdaten, zeitpunkte_train, traindaten, fnn_mean, fnn_sd, pinn_mean, pinn_sd, elem):
        plt.figure(figsize=(10, 5))
        plt.plot(zeitpunkte.flatten(), testdaten.flatten(), color='black', label='Testdaten')
        plt.scatter(zeitpunkte_train.flatten(), traindaten.flatten(), color='orange', label='Trainingsdaten')
        plt.plot(zeitpunkte.flatten(), fnn_mean.flatten(), color='royalblue', linewidth=2, label='FNN Vorhersage')
        plt.fill_between(zeitpunkte.flatten(), (fnn_mean - fnn_sd).flatten(), (fnn_mean + fnn_sd).flatten(), color='cornflowerblue', alpha=0.2)
        plt.plot(zeitpunkte.flatten(), pinn_mean.flatten(), color='indianred', linewidth=2, label='PINN Vorhersage')
        plt.fill_between(zeitpunkte.flatten(), (pinn_mean - pinn_sd).flatten(), (pinn_mean + pinn_sd).flatten(), color='lightcoral', alpha=0.2)
        if(elem == 1):
            plt.title(f'Testdaten und Trainingsdaten vs. FNN-Vorhersage vs. PINN-Vorhersage bei ' + str(elem) + ' Trainingspunkt')
        else:
            plt.title(f'Testdaten und Trainingsdaten vs. FNN-Vorhersage vs. PINN-Vorhersage bei ' + str(elem) + ' Trainingspunkten')
        plt.xlabel('Zeit t [s]')
        plt.ylabel('Auslenkung $\\vartheta(t)$ [rad]')
        plt.legend()
        plt.grid(True)

        name = "reduktion_durchlauf" + str(elem) + ".png"

        download = Path.home() / 'Downloads'
        pfad = download / name
        plt.savefig(pfad, dpi=300)
        plt.show()

    def plot_netz_grafischer_vergleich_energy(self, zeitpunkte, test_energy, fnn_mean, fnn_sd, pinn_mean, pinn_sd):
        plt.figure(figsize=(10, 5))
        plt.plot(zeitpunkte.flatten(), test_energy.flatten(), color='black', label='Testdaten')
        plt.plot(zeitpunkte.flatten(), fnn_mean.flatten(), color='royalblue', linewidth=2, label='FNN Vorhersage')
        plt.fill_between(zeitpunkte.flatten(), (fnn_mean - fnn_sd).flatten(), (fnn_mean + fnn_sd).flatten(), color='cornflowerblue', alpha=0.2)
        plt.plot(zeitpunkte.flatten(), pinn_mean.flatten(), color='indianred', linewidth=2, label='PINN Vorhersage')
        plt.fill_between(zeitpunkte.flatten(), (pinn_mean - pinn_sd).flatten(), (pinn_mean + pinn_sd).flatten(), color='lightcoral', alpha=0.2)
        plt.title(f'Gesamtenergie im Basisfall: Testdaten vs. FNN vs. PINN')
        plt.xlabel('Zeit t [s]')
        plt.ylabel(r'Gesamtenergie $E_{\mathrm{gesamt}}(t)$ [Joule]')
        plt.legend()
        plt.grid(True)

        name = "energy_basisfall.png"

        download = Path.home() / 'Downloads'
        pfad = download / name
        plt.savefig(pfad, dpi=300)
        plt.show()

    def plot_netz_grafischer_vergleich_energy_one(self, zeitpunkte, test_energy, fnn_mean, fnn_sd, pinn_mean, pinn_sd):
        plt.figure(figsize=(10, 5))
        plt.plot(zeitpunkte.flatten(), test_energy.flatten(), color='black', label='Testdaten')
        plt.plot(zeitpunkte.flatten(), fnn_mean.flatten(), color='royalblue', linewidth=2, label='FNN Vorhersage')
        plt.fill_between(zeitpunkte.flatten(), (fnn_mean - fnn_sd).flatten(), (fnn_mean + fnn_sd).flatten(), color='cornflowerblue', alpha=0.2)
        plt.plot(zeitpunkte.flatten(), pinn_mean.flatten(), color='indianred', linewidth=2, label='PINN Vorhersage')
        plt.fill_between(zeitpunkte.flatten(), (pinn_mean - pinn_sd).flatten(), (pinn_mean + pinn_sd).flatten(), color='lightcoral', alpha=0.2)
        plt.title(f'Gesamtenergie bei 1 Trainingspunkt: Testdaten vs. FNN vs. PINN')
        plt.xlabel('Zeit t [s]')
        plt.ylabel(r'Gesamtenergie $E_{\mathrm{gesamt}}(t)$ [Joule]')
        plt.legend()
        plt.grid(True)

        name = "energy_ein_trainingspunkt.png"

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
        plt.show()

    def plot_rausch_vergleich(self, rauschen, fnn_ergebnis, pinn_ergebnis, fnn_abweichung, pinn_abweichung):
        plt.figure(figsize=(10, 5))
        plt.errorbar(rauschen, fnn_ergebnis, yerr=fnn_abweichung, marker='o', linestyle='-', color='royalblue', label='FNN-RMSE', capsize=4)
        plt.errorbar(rauschen, pinn_ergebnis, yerr=pinn_abweichung, marker='o', linestyle='-', color='indianred', label='PINN-RMSE', capsize=4)
        plt.xscale('log')
        plt.title("Durchschnittswerte des RMSE bei unterschiedlicher Rauschintensität")
        plt.xlabel('Rauschintensität')
        plt.ylabel('Root Mean Squared Error')
        plt.legend()
        plt.grid(True)

        download = Path.home() / 'Downloads'
        name = "rauschen_gesamt.png"
        pfad = download / name
        plt.savefig(pfad, dpi=300)
        plt.show()

    def plot_rmse_anz_data_vergleich(self, anz_data, fnn_ergebnis, pinn_ergebnis, fnn_abweichung, pinn_abweichung):
        plt.figure(figsize=(10, 5))
        plt.errorbar(anz_data, fnn_ergebnis, yerr=fnn_abweichung, marker='o', linestyle='-', color='royalblue', label='FNN-RMSE', capsize=4)
        plt.errorbar(anz_data, pinn_ergebnis, yerr=pinn_abweichung, marker='o', linestyle='-', color='indianred', label='PINN-RMSE', capsize=4)
        plt.xscale('log')
        plt.title("Durchschnittswerte des RMSE bei unterschiedlicher Anzahl an Trainingsdaten")
        plt.xlabel('Anzahl an Trainingsdaten')
        plt.ylabel('Root Mean Squared Error')
        plt.legend()
        plt.grid(True)

        download = Path.home() / 'Downloads'
        name = "datenreduktion_gesamt.png"
        pfad = download / name
        plt.savefig(pfad, dpi=300)
        plt.show()

    def plot_best_runs(self, zeitpunkte, testdaten, fnn_data, pinn_data, rauschen, fnn_index, pinn_index):
        plt.figure(figsize=(10, 5))
        plt.scatter(zeitpunkte, testdaten.flatten(), color='black', label='Testdaten')
        plt.plot(zeitpunkte, fnn_data, color='royalblue', label='FNN: Durchlauf ' + str(fnn_index + 1))
        plt.plot(zeitpunkte, pinn_data, color='indianred', label='PINN: Durchlauf ' + str(pinn_index + 1))
        plt.title('Bester Durchlauf FNN vs. PINN bei Rauschintensität ' + rauschen)
        plt.xlabel('Zeit t [s]')
        plt.ylabel('Auslenkung $\\vartheta(t)$ [rad]')
        plt.legend()
        plt.grid(True)
        download = Path.home() / 'Downloads'
        name = "rausch_best_runs" + rauschen + ".png"
        pfad = download / name
        plt.savefig(pfad, dpi=300)
        plt.show()

    def plot_best_runs_train(self, zeitpunkte, testdaten, zeitpunkte_train, traindaten, fnn_data, pinn_data, anz_data, fnn_index, pinn_index):
        plt.figure(figsize=(10, 5))
        plt.plot(zeitpunkte, testdaten.flatten(), color='black', label='Testdaten')
        plt.scatter(zeitpunkte_train.flatten(), traindaten.flatten(), color='orange', label='Trainingsdaten')
        plt.plot(zeitpunkte, fnn_data, color='royalblue', label='FNN: Durchlauf ' + str(fnn_index + 1))
        plt.plot(zeitpunkte, pinn_data, color='indianred', label='PINN: Durchlauf ' + str(pinn_index + 1))
        if anz_data == 1:
            plt.title('Bester Durchlauf FNN vs. PINN bei einer Anzahl von ' + str(anz_data) + ' Trainingspunkt')
        else:
            plt.title('Bester Durchlauf FNN vs. PINN bei einer Anzahl von ' + str(anz_data) + ' Trainingspunkten')
        plt.xlabel('Zeit t [s]')
        plt.ylabel('Auslenkung $\\vartheta(t)$ [rad]')
        plt.legend()
        plt.grid(True)
        download = Path.home() / 'Downloads'
        name = "datenreduktion_best_runs" + str(anz_data) + ".png"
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

        name = "sonderfall_durchlauf0.png"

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

        name = "sonderfall_energy_null_trainingspunkte.png"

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
        name = "sonderfall_best_runs0.png"
        pfad = download / name
        plt.savefig(pfad, dpi=300)
        plt.show()