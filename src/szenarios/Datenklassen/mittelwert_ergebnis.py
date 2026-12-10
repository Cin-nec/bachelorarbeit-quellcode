class MittelwertErgebnis:
    """
    Diese Klasse bildet eine Datenstruktur, welche Mittelwert und Standardabweichung speichert.
    """
    def __init__(self, fnn_mean, standard_deviation, rmse_mean, rmse_standard_deviation):
        self.mean = fnn_mean
        self.standard_deviation = standard_deviation
        self.rmse_mean = rmse_mean
        self.rmse_standard_deviation = rmse_standard_deviation