import numpy as np

from src.szenarios.basisfall_szenario import BasisfallSzenario
from src.szenarios.data_reduction_szenario import DataReductionSzenario
from src.szenarios.rausch_szenario import RauschSzenario
from src.szenarios.trainingsaufwand_szenario import TrainingsmessungSzenario

# Konfigurationsparameter
t_span = [0, 3]  # Zeitspanne
vec_0 = np.array([np.pi/2, 0])
epochs = 1000

# Szenario 1: Basisfall
szenario1 = BasisfallSzenario(t_span, vec_0, epochs)
szenario1.solve_basisfall()

# Szenario 2: Rauschintensität
szenario2 = RauschSzenario(t_span, vec_0, epochs)
szenario2.solve_rausch_einfluss()

# Szenario 3: Datenknappheit
szenario3 = DataReductionSzenario(t_span, vec_0, epochs)
szenario3.solve_data_reduction()

# Szenario 3: Sonderfall - 0 Trainingspunkte
szenario3.solve_with_zero_data()

# Szenario 4: Trainingsaufwand
szenario4 = TrainingsmessungSzenario(t_span, vec_0, epochs)
szenario4.solve_trainingstime_feedforward()
szenario4.solve_trainingstime_pinn()