"""
Skript zur Erzeugung von Testdaten eines nichtlinearen, ungedämpften Pendels
Autor: Maurice Rösler
Stand: 18.09.2026
Version: Python 3.14
"""

# Benötigte Bibliotheken
import numpy as np
import scipy.integrate as itg

class PendelDataGenerator:
    def __init__(self):
        # Definition Parameter: Ortsfaktor g, Abstand zur Aufhängung l
        self.g = 9.81
        self.l = 1

    def generate_pendel_data(self, t_span, vec_0, t_eval):
        """
        Generiert Pendel Daten in der Form von (Zeitpunkt|Auslenkung)

        Parameters:
        :param t_span: Zeitspanne über die Berechnet werden soll
        :param vec_0: Anfangszustand d.h. Anfangsauslenkung
        :param t_eval: Zeitpunkte die gespeichert werden sollen

        Returns:
        :return: Daten bestehend aus Zeitpunkt, zugehöriger Auslenkung und Auslenkungsgeschwindigkeit
        """

        return itg.solve_ivp(self._osc_acc, t_span, vec_0, t_eval=t_eval)

    def _osc_acc(self, t, vec):
        """
        Bildet das überführte System der Differentialgleichungen erster Ordnung des nichtlinearen Pendels ab
        :param t: Zeitpunkt t
        :param vec: Zustand
        """
        u_1, u_2 = vec
        d_u_1 =  u_2
        d_u_2 = - self.g / self.l * np.sin(u_1)
        return np.array([d_u_1, d_u_2])

    def add_gauss_rauschen(self, data, mean, standard_deviation):
        """
        Fügt einem generierten Datensatz ein weißes gausssches Rauschen hinzu

        Parameters:
        :param data: Datensatz (np.array)
        :param mean: Erwartungswert
        :param standard_deviation: Standardabweichung

        Returns:
        :return: Datensatz mit Rauschen (np.array)
        """
        size = data.size
        rauschen = np.random.normal(mean, standard_deviation, size)

        return data + rauschen