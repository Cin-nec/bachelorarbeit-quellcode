class MittelwertErgebnis:
    def __init__(self, knn_mean, standard_deviation, rmse_mean, rmse_standard_deviation):
        self.mean = knn_mean
        self.standard_deviation = standard_deviation
        self.rmse_mean = rmse_mean
        self.rmse_standard_deviation = rmse_standard_deviation