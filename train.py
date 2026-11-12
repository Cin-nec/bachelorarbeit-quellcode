import src.model as model
import src.data_generation as data_generation
import src.data_visualization as data_visualization
import src.data_generation as input
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from src.trainer import Trainer

# Datenvisualisierung
visualizer = data_visualization.DataVisualizer()

# Datengenerierung
generator = data_generation.PendelDataGenerator()

# Konfigurationsparameter
t_span = [0, 3]  # Zeitspanne
vec_0 = np.array([np.pi/2, 0])

# Solver ausführen für Testdaten
pendel_data_test = generator.generate_pendel_data(t_span, vec_0, t_eval=np.linspace(0, 3, 100))

# Testdaten
x_test = np.array(pendel_data_test.t).reshape(-1, 1)
y_test = pendel_data_test.y[0].reshape(-1, 1)

text_line_knn = "2.2744424 2.273251 2.272278 2.2715356 2.2710524 2.2708912 2.2711756 2.2721531 2.2743704 2.2791686 2.2904673 2.3230684 2.459615 3.6283078 12.190843 6.1524143 1.4476533 1.0170534 0.96299785 0.9803279 1.0427241 1.1925771 1.6138928 3.121984 8.199785 13.087723 3.2747006 -0.512446 -0.43973142 1.0294685 6.145085 -12.159291 -12.278263 -12.280008 -12.275484 -12.076124 6.3867397 3.074738 -3.4247098 -1.6295071 4.8481703 5.0576525 3.989696 -0.89560515 -6.110013 -6.672164 -6.7402134 -6.7045794 -6.556326 -6.1645684 -5.2684355 -3.8201127 -2.4946382 -1.702739 -1.303757 -1.110219 -1.0136242 -0.9599293 -0.9222782 -0.88600224 -0.8411984 -0.77905947 -0.690252 -0.56505567 -0.39576632 -0.18155056 0.066502035 0.32538193 0.5680317 0.773626 0.93270785 1.0462892 1.1219735 1.1698933 1.2004731 1.2253139 1.2631156 1.3580348 1.6422827 2.6002917 5.2641273 8.227451 16.590242 14.863928 12.615004 9.520087 -1.0542412 -2.7902403 -2.9177036 -2.937393 -2.9453888 -2.9531953 -2.9658167 -2.9924502 -3.060796 -3.2705822 -4.007648 -6.526768 -12.207731 -17.992592"
knn_array = [float(x) for x in text_line_knn.split()]

text_line_pinn = "1.5788245 1.5746622 1.561792 1.5400025 1.5092266 1.4694773 1.4208068 1.3632929 1.2970457 1.2222227 1.1390425 1.0478011 0.9488814 0.8427601 0.7300137 0.6113234 0.4874802 0.35938033 0.22802567 0.09451221 -0.039991327 -0.17426689 -0.30708334 -0.43723166 -0.5635638 -0.6850235 -0.80067366 -0.90971106 -1.0114738 -1.105437 -1.1912024 -1.2684839 -1.3370863 -1.3968889 -1.447822 -1.4898546 -1.5229778 -1.5471905 -1.5624958 -1.5688896 -1.5663625 -1.5548952 -1.5344639 -1.505045 -1.4666193 -1.4191841 -1.3627647 -1.297424 -1.2232789 -1.1405203 -1.0494186 -0.9503479 -0.8437918 -0.7303567 -0.61077243 -0.48589414 -0.3566934 -0.22424103 -0.0896869 0.04576785 0.18090588 0.31452215 0.44545865 0.572633 0.6950625 0.8118717 0.9223116 1.025748 1.1216663 1.2096549 1.2893931 1.3606406 1.4232155 1.4769914 1.5218798 1.5578202 1.584776 1.6027225 1.6116458 1.6115373 1.602392 1.5842062 1.5569803 1.52072 1.4754438 1.4211879 1.3580191 1.2860447 1.2054324 1.1164178 1.0193298 0.9145982 0.80276954 0.6845146 0.5606229 0.43200016 0.29965425 0.16466387 0.028150564 -0.10875599"
pinn_array = [float(x) for x in text_line_pinn.split()]

visualizer.plot_best_runs(np.linspace(0, 3, 100), y_test, knn_array, pinn_array, "1", 1, 3)

knn_mean = "1.8748834 1.7545339 1.5748888 1.4463733 1.3784199 1.3490862 1.3322123 1.3055161 1.2627035 1.2067436 1.1404941 1.06497 0.980122 0.88567185 0.7816178 0.668397 0.5468219 0.4179457 0.2829524 0.14307919 -0.0005021917 -0.1468351 -0.29457617 -0.4401114 -0.5793633 -0.71057844 -0.83301574 -0.94614714 -1.0496339 -1.1432889 -1.2270267 -1.3008361 -1.3647805 -1.4189934 -1.4636606 -1.4989971 -1.5252255 -1.542565 -1.5512275 -1.551418 -1.5433329 -1.5271536 -1.5030338 -1.4710723 -1.4312649 -1.3834146 -1.3269407 -1.2605025 -1.1817433 -1.0898621 -0.99248534 -0.900497 -0.8224495 -0.767697 -0.692417 -0.58164096 -0.44258332 -0.28589773 -0.124256216 0.03812909 0.19818878 0.34781274 0.48371783 0.6082171 0.7239294 0.8323409 0.9340978 1.0293885 1.1181562 1.2002062 1.275279 1.3430958 1.4033875 1.4558996 1.5003804 1.5365648 1.5641657 1.5828813 1.5924127 1.5924852 1.5828767 1.5634325 1.5340822 1.4948487 1.4458544 1.3873192 1.3195549 1.2429577 1.1579994 1.0652181 0.96521354 0.858644 0.74622595 0.6287358 0.5070241 0.38203475 0.25483656 0.126619 -0.0013505503 -0.1278296"
knn_mean_list = np.array([float(x) for x in knn_mean.split()])

knn_standard_deviation = "0.5448296 0.3244828 0.06393131 0.26209322 0.32382452 0.2777418 0.18606205 0.10623207 0.053304866 0.038002517 0.06313607 0.09583326 0.12635557 0.15140858 0.16875808 0.17698738 0.1755153 0.1646038 0.14535813 0.119729646 0.090635315 0.06280628 0.048790198 0.062425427 0.085462354 0.10506547 0.1179381 0.12310394 0.12078554 0.111926585 0.09784967 0.0800974 0.060435664 0.04113995 0.026496477 0.02507079 0.0356382 0.048563316 0.060223334 0.06966709 0.07669703 0.081435375 0.08423694 0.08570863 0.08676784 0.08868665 0.09309639 0.10244963 0.123595476 0.16888925 0.21921368 0.22814858 0.16827127 0.11939684 0.2243939 0.26111948 0.23639421 0.18396635 0.12952276 0.07125453 0.023030432 0.049217124 0.068762876 0.073748976 0.07222644 0.068671875 0.06472263 0.060794838 0.05699307 0.053398695 0.050018195 0.046689484 0.043136097 0.039148122 0.034756165 0.030322958 0.026543241 0.02427846 0.024082093 0.025725095 0.028441604 0.0315523 0.03474724 0.038066626 0.04177692 0.04619246 0.051481146 0.05752852 0.06391022 0.06995089 0.07481887 0.07763462 0.07760739 0.07425836 0.06786038 0.060397726 0.057082497 0.064996116 0.085590646 0.11470918"
knn_standard_deviation_list = np.array([float(x) for x in knn_standard_deviation.split()])

pinn_mean = "1.569184 1.565065 1.552331 1.5306497 1.4998697 1.4599656 1.4109992 1.3530911 1.2864103 1.2111746 1.1276546 1.0361873 0.93718743 0.83116066 0.7187133 0.6005594 0.47752336 0.350535 0.22062004 0.08888337 -0.043516736 -0.17539513 -0.30557397 -0.43291456 -0.5563476 -0.6748991 -0.7877084 -0.89403915 -0.9932823 -1.0849501 -1.1686662 -1.2441518 -1.3112084 -1.3696997 -1.419538 -1.4606671 -1.4930514 -1.5166658 -1.5314904 -1.5375059 -1.534691 -1.5230274 -1.5024984 -1.4730991 -1.43484 -1.3877578 -1.3319261 -1.2674636 -1.1945487 -1.1134303 -1.0244377 -0.92799103 -0.8246081 -0.7149102 -0.5996225 -0.4795693 -0.35566807 -0.2289166 -0.1003732 0.028862769 0.15767741 0.2849652 0.40965775 0.530743 0.6472864 0.7584394 0.8634541 0.96168095 1.0525714 1.1356725 1.210621 1.2771375 1.3350137 1.3841069 1.4243302 1.4556414 1.4780372 1.4915422 1.4962053 1.4920901 1.4792732 1.4578397 1.4278826 1.3895079 1.3428364 1.2880129 1.2252154 1.1546639 1.0766318 0.9914517 0.89952546 0.80132645 0.697402 0.5883716 0.47492132 0.3577902 0.23776005 0.115629524 -0.007802914 -0.131761"
pinn_mean_list = np.array([float(x) for x in pinn_mean.split()])

pinn_standard_deviation = "0.014260918 0.014279401 0.014256416 0.014197399 0.014103255 0.013965827 0.013771678 0.01350892 0.0131724635 0.012766361 0.012307465 0.011832155 0.011409509 0.0111560915 0.011238447 0.011842987 0.01311234 0.015095664 0.017756682 0.021015739 0.024781313 0.028961532 0.033465568 0.03820347 0.043086417 0.048029516 0.052954674 0.05779414 0.0624925 0.06700791 0.07131142 0.07538583 0.07922273 0.08281988 0.08617789 0.089297175 0.09217546 0.09480601 0.097175695 0.09926442 0.10104416 0.102479696 0.10352789 0.104139306 0.10425817 0.10382404 0.10277379 0.10104291 0.09856872 0.09529403 0.091170266 0.086163476 0.080260545 0.07347872 0.06587995 0.05759786 0.048894573 0.040291727 0.032868978 0.028695012 0.030131128 0.03713953 0.047652453 0.060006157 0.07329844 0.08703032 0.10088861 0.1146474 0.12812869 0.14118241 0.15367727 0.16549632 0.17653409 0.18669531 0.19589375 0.20405142 0.21109779 0.21696796 0.22160172 0.22494209 0.22693302 0.22751915 0.22664456 0.2242534 0.2202927 0.21471496 0.20748425 0.198582 0.18801522 0.17582434 0.16209304 0.14695965 0.130635 0.11343425 0.09584093 0.07865759 0.063348696 0.052642494 0.0503108 0.057653088"
pinn_standard_deviation_list = np.array([float(x) for x in pinn_standard_deviation.split()])

visualizer.plot_netz_grafischer_vergleich(np.linspace(0, 3, 100), y_test, knn_mean_list, knn_standard_deviation_list, pinn_mean_list, pinn_standard_deviation_list, "1")

"""
# Trainingsdurchläufe
train_iterations = 5

# Listen mit Trainingsergebnissen
knn_prediction_list = []
pinn_prediction_list = []

# Datengenerierung
generator = data_generation.PendelDataGenerator()

# Konfigurationsparameter
t_span = [0, 3]  # Zeitspanne
vec_0 = np.array([np.pi/2, 0])

# Solver ausführen für Testdaten
pendel_data_test = generator.generate_pendel_data(t_span, vec_0, t_eval=np.linspace(0, 3, 100))

# Testdaten
x_test = np.array(pendel_data_test.t).reshape(-1, 1)
y_test = pendel_data_test.y[0].reshape(-1, 1)

# Rausch-List
rauschen = [0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 1, 2, 5, 10]

# Error-List und Abweichungen
knn_error_list = []
pinn_error_list = []

knn_error_standard_deviation_list = []
pinn_error_standard_deviation_list = []

# Error-List für die besten Durchläufe
best_knn_error_list = []
best_pinn_error_list = []

# Funktion um den Root Mean Squared Error zu berechnen
def root_mean_squared_error(data_list, prediction_list):
    return np.sqrt(np.mean(np.square((data_list - prediction_list))))

# Durchlauf Szenario 1
#pendel_data_train = generator.generate_pendel_data(t_span, vec_0, t_eval=np.linspace(0, 3, 100))

# Speichert Root Mean Squared Error Werte der einzelnen Durchläufe
rmse_knn_list = []
rmse_pinn_list = []

#
for i in range(train_iterations):
        print(f"Trainingsdurchlauf: {i}")
        # Einfaches Feedforward-Modell
        feedforward_model = model.PendelFNN()

        # Trainingsdaten für das Feedforward-Modell
        x_train = np.array(pendel_data_train.t).reshape(-1, 1)
        y_train = pendel_data_train.y[0].reshape(-1, 1)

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

        knn_prediction_list.append(y_pred)
        pinn_prediction_list.append(y_pred_pinn)

        # Root Mean Squared Error Berechnen
        rmse_knn = root_mean_squared_error(y_test, y_pred)
        rmse_pinn = root_mean_squared_error(y_test, y_pred_pinn)
        rmse_knn_list.append(rmse_knn)
        rmse_pinn_list.append(rmse_pinn)

knn_np = np.array(knn_prediction_list)
knn_mean_list = np.mean(np.array(knn_np), axis=0)
knn_standard_deviation_list = np.std(knn_np, axis=0)
knn_squared_error = np.mean(rmse_knn_list)
knn_squared_error_standard_deviation = np.std(np.array(rmse_knn_list))

pinn_np = np.array(pinn_prediction_list)
pinn_mean_list = np.mean(np.array(pinn_np), axis=0)
pinn_standard_deviation_list = np.std(np.array(pinn_np), axis=0)
pinn_squared_error = np.mean(rmse_pinn_list)
pinn_squared_error_standard_deviation = np.std(np.array(rmse_pinn_list))

with open("data/data_szen_one.txt", "a") as file:
        file.write("KNN\n")
        file.write(f"RMSE: {knn_squared_error} \n")
        file.write(f"RMSE-Standardabweichung: {knn_squared_error_standard_deviation} \n")
        file.write("KNN Ergebnisse Durchlauf 1 bis 5 \n")
        for elem in knn_np:
                line = " ".join(map(str, elem.flatten()))
                file.write(line)

        file.write("Mittelwert/Standardabweichung KNN")
        file.write(" ".join(map(str, knn_mean_list.flatten())) + "\n")
        file.write(" ".join(map(str, knn_standard_deviation_list.flatten())) + "\n")

        file.write("-" * 40 + "\n")

        file.write("PINN\n")
        file.write(f"RMSE: {pinn_squared_error} \n")
        file.write(f"RMSE-Standardabweichung: {pinn_squared_error_standard_deviation} \n")
        file.write("PINN Ergebnisse Durchlauf 1 bis 5 \n")

        for elem in pinn_np:
                line = " ".join(map(str, elem.flatten()))
                file.write(line)

        file.write("Mittelwert/Standardabweichung PINN")
        file.write(" ".join(map(str, pinn_mean_list.flatten())) + "\n")
        file.write(" ".join(map(str, pinn_standard_deviation_list.flatten())) + "\n")

visualizer.plot_five_graphs(x_test, knn_prediction_list[0], knn_prediction_list[1], knn_prediction_list[2], knn_prediction_list[3], knn_prediction_list[4], knn_mean_list, "Fünf Durchläufe beim Feedforward-Netzwerk")
visualizer.plot_five_graphs(x_test, pinn_prediction_list[0], pinn_prediction_list[1], pinn_prediction_list[2], pinn_prediction_list[3], pinn_prediction_list[4], pinn_mean_list, "Fünf Durchläufe beim Physics-Informed Neural Network")

visualizer.plot_netz_grafischer_vergleich(x_test, y_test, knn_mean_list, knn_standard_deviation_list, pinn_mean_list, pinn_standard_deviation_list, "vergleich.png")

#
for elem in rauschen:
    # Solver ausführen für Trainingsdaten
    pendel_data_train = generator.generate_pendel_data(t_span, vec_0, t_eval=np.linspace(0, 3, 100))

    # Speichert Root Mean Squared Error Werte der einzelnen Durchläufe
    rmse_knn_list = []
    rmse_pinn_list = []

    # Besten Durchläufe zur Betrachtung
    best_knn_run = 0
    best_knn_title = ""
    lowest_knn_rmse = float("inf")

    best_pinn_run = 0
    best_pinn_title = ""
    lowest_pinn_rmse = float("inf")

    # Gausssches Rauschen zu den Trainingsdaten hinzufügen
    pendel_data_train_rausch = generator.add_gauss_rauschen(pendel_data_train.y[0], 0, elem)
    for i in range(train_iterations):
        print(f"Trainingsdurchlauf: {i}")
        # Einfaches Feedforward-Modell
        feedforward_model = model.PendelFNN()

        # Trainingsdaten für das Feedforward-Modell
        x_train = np.array(pendel_data_train.t).reshape(-1, 1)
        y_train = pendel_data_train_rausch.reshape(-1, 1)

        # Hyperparameter
        epochs = 1000
        batch_size = len(x_train)

        # Training des Feedforward-Modells:
        feedforward_model.compile(optimizer='adam', loss='mean_squared_error', metrics=['mean_absolute_error'])
        history = feedforward_model.fit(x_train, y_train, batch_size, epochs)
        y_pred = feedforward_model.predict(x_test)

        # PINN - Konfiguration
        pinn_model = model.PendelFNN()

        theta_data = pendel_data_train_rausch.reshape(-1, 1)
        t_phys = np.linspace(0, 3, 1000).reshape(-1, 1)
        t_initial = [np.pi / 2, 0]

        # Training des PINN
        trainer = Trainer()
        trainer.train_pinn(x_train, theta_data, t_phys, t_initial, pinn_model, epochs=1000)

        t_test_tensor = tf.cast(x_test, tf.float32)
        y_pred_tensor = pinn_model(t_test_tensor)
        y_pred_pinn = y_pred_tensor.numpy()

        # Ergebnisse den Listen hinzufügen
        knn_prediction_list.append(y_pred)
        pinn_prediction_list.append(y_pred_pinn)

        # Root Mean Squared Error Berechnen
        rmse_knn = root_mean_squared_error(y_test, y_pred)
        rmse_pinn = root_mean_squared_error(y_test, y_pred_pinn)
        rmse_knn_list.append(rmse_knn)
        rmse_pinn_list.append(rmse_pinn)

        if(rmse_knn < lowest_knn_rmse):
            lowest_knn_rmse = rmse_knn
            best_knn_run = y_pred
            best_knn_title = i

        if(rmse_pinn < lowest_pinn_rmse):
            lowest_pinn_rmse = rmse_pinn
            best_pinn_run = y_pred_pinn
            best_pinn_title = i

    # Besten-Durchläufe KNN & PINN
    visualizer.plot_best_runs(np.linspace(0, 3, 100), y_test, best_knn_run, best_pinn_run, str(elem), best_knn_title, best_pinn_title)
    best_knn_error_list.append(lowest_knn_rmse)
    best_pinn_error_list.append(lowest_pinn_rmse)

    # Mittelwerte und Standardabweichungen der Werte berechnen, sowie Durchschnitts-RMSE
    knn_np = np.array(knn_prediction_list)
    knn_mean_list = np.mean(np.array(knn_np), axis=0)
    knn_standard_deviation_list = np.std(knn_np, axis=0)
    knn_squared_error = np.mean(rmse_knn_list)
    knn_squared_error_standard_deviation = np.std(np.array(rmse_knn_list))
    knn_error_list.append(knn_squared_error)
    knn_error_standard_deviation_list.append(knn_squared_error_standard_deviation)

    pinn_np = np.array(pinn_prediction_list)
    pinn_mean_list = np.mean(np.array(pinn_np), axis=0)
    pinn_standard_deviation_list = np.std(np.array(pinn_np), axis=0)
    pinn_squared_error = np.mean(rmse_pinn_list)
    pinn_squared_error_standard_deviation = np.std(np.array(rmse_pinn_list))
    pinn_error_list.append(pinn_squared_error)
    pinn_error_standard_deviation_list.append(pinn_squared_error_standard_deviation)

    visualizer.plot_netz_grafischer_vergleich(np.linspace(0, 3, 100), y_test, knn_mean_list, knn_standard_deviation_list, pinn_mean_list, pinn_standard_deviation_list, str(elem))

    with open("data/data_szen_two.txt", "a") as file:
        file.write("Intensität " + str(elem) + "\n")

        file.write("Best KNN Durchlauf: " + str(best_knn_title) + "\n")
        file.write(" ".join(map(str, best_knn_run.flatten())) + "\n")
        file.write("KNN-Best-RMSE: " + "\n")
        file.write(str(lowest_knn_rmse) + "\n")

        file.write("Best PINN Durchlauf: " + str(best_pinn_title) + "\n")
        file.write(" ".join(map(str, best_pinn_run.flatten())) + "\n")
        file.write("PINN-Best-RMSE: " + "\n")
        file.write(str(lowest_pinn_rmse) + "\n")

        file.write("\n")

        file.write("KNN-Mittelwerte & Standardabweichung: " + "\n")
        file.write(" ".join(map(str, knn_mean_list.flatten())) + "\n")
        file.write(" ".join(map(str, knn_standard_deviation_list.flatten())) + "\n")

        file.write("\n")

        file.write("PINN-Mittelwerte & Standardabweichung: " + "\n")
        file.write(" ".join(map(str, pinn_mean_list.flatten())) + "\n")
        file.write(" ".join(map(str, pinn_standard_deviation_list.flatten())) + "\n")

        file.write("-" * 40 + "\n")

visualizer.plot_rausch_vergleich(rauschen, knn_error_list, pinn_error_list, knn_error_standard_deviation_list, pinn_error_standard_deviation_list)
with open("data/data_szen_two.txt", "a") as file:
    file.write("\n")

    file.write("Rauschintensität" + "\n")
    file.write(" ".join(map(str, rauschen)))

    file.write("\n")

    file.write("knn-rmse: " + "\n")
    file.write(" ".join(map(str, knn_error_list)) + "\n")
    file.write(" ".join(map(str, knn_error_standard_deviation_list)) + "\n")

    file.write("\n")

    file.write("pinn-rmse: " + "\n")
    file.write(" ".join(map(str, pinn_error_list)) + "\n")
    file.write(" ".join(map(str, pinn_error_standard_deviation_list)) + "\n")

# Visuelle Darstellung der Ergebnisse
#visualizer.plot_five_graphs(np.linspace(0, 3, 100), knn_np[0], knn_np[1], knn_np[2], knn_np[3], knn_np[4], knn_mean_list, "Fünf Durchläufe beim Feedforward-Netzwerk",)
#visualizer.plot_five_graphs(np.linspace(0, 3, 100), pinn_np[0], pinn_np[1], pinn_np[2], pinn_np[3], pinn_np[4], pinn_mean_list, "Fünf Durchläufe beim Physics-Informed Neural Network",)

"""
