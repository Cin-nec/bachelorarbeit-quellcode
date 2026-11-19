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

# Anzahl Datenpunkte
anz_data = [50, 20, 10, 5, 2, 1]

# Solver ausführen für Testdaten
pendel_data_test = generator.generate_pendel_data(t_span, vec_0, t_eval=np.linspace(0, 3, 100))

# Testdaten
x_test = np.array(pendel_data_test.t).reshape(-1, 1)
y_test = pendel_data_test.y[0].reshape(-1, 1)

# Anzahl Datenpunkte = 0
train_iterations = 5

best_pinn_run = 0
best_pinn_title = ""
lowest_pinn_rmse = float("inf")

# Funktion um den Root Mean Squared Error zu berechnen
def root_mean_squared_error(data_list, prediction_list):
    return np.sqrt(np.mean(np.square((data_list - prediction_list))))

rmse_pinn_list = []

pinn_prediction_list = []

for i in range(train_iterations):
    # PINN - Konfiguration
    pinn_model = model.PendelFNN()

    t_phys = np.linspace(0, 3, 1000).reshape(-1, 1)
    t_initial = [np.pi / 2, 0]

    # Training des PINN
    trainer = Trainer()
    trainer.train_pinn_with_zero_data(t_phys, t_initial, pinn_model, epochs=1000)

    t_test_tensor = tf.cast(x_test, tf.float32)
    y_pred_tensor = pinn_model(t_test_tensor)
    y_pred_pinn = y_pred_tensor.numpy()

    pinn_prediction_list.append(y_pred_pinn)

    rmse_pinn = root_mean_squared_error(y_test, y_pred_pinn)
    rmse_pinn_list.append(rmse_pinn)

    if (rmse_pinn < lowest_pinn_rmse):
        lowest_pinn_rmse = rmse_pinn
        best_pinn_run = y_pred_pinn
        best_pinn_title = i

visualizer.plot_best_pinn_runs_with_zero_data(x_test, y_test, best_pinn_run, best_pinn_title)
pinn_np = np.array(pinn_prediction_list)
pinn_mean_list = np.mean(np.array(pinn_np), axis=0)
pinn_standard_deviation_list = np.std(np.array(pinn_np), axis=0)
pinn_squared_error = np.mean(rmse_pinn_list)
pinn_squared_error_standard_deviation = np.std(np.array(rmse_pinn_list))

visualizer.plot_pinn_with_zero_data(x_test, y_test, pinn_mean_list, pinn_standard_deviation_list)

with open("data/data_szen_three.txt", "a") as file:
    file.write("Datenpunkte 0 \n")

    file.write("Best PINN Durchlauf: " + str(best_pinn_title + 1) + "\n")
    file.write(" ".join(map(str, best_pinn_run.flatten())) + "\n")
    file.write("PINN-Best-RMSE: " + "\n")
    file.write(str(lowest_pinn_rmse) + "\n")

    file.write("PINN-Mittelwerte & Standardabweichung: " + "\n")
    file.write(" ".join(map(str, pinn_mean_list.flatten())) + "\n")
    file.write(" ".join(map(str, pinn_standard_deviation_list.flatten())) + "\n")

    file.write("pinn-rmse: " + "\n")
    file.write("PINN-Mittelwert RMSE: " + str(pinn_squared_error) + "\n")
    file.write("Abweichung " + str(pinn_squared_error_standard_deviation) + "\n")

"""
# Generierung von Plots

# Trainingsdaten
pendel_data_train = generator.generate_pendel_data(t_span, vec_0, t_eval=np.linspace(0, 3, 1))
x_train = np.array(pendel_data_train.t).reshape(-1, 1)
y_train = pendel_data_train.y[0].reshape(-1, 1)

text_line_knn = "1.5707964 1.5613098 1.55152 1.5414281 1.5310359 1.5203458 1.509361 1.4980855 1.4865233 1.4746795 1.4625597 1.45017 1.4375174 1.4246088 1.4114518 1.3980551 1.3844266 1.3705753 1.3565105 1.3422418 1.3277789 1.3131318 1.2983105 1.2833254 1.2681866 1.2529049 1.2374902 1.2219532 1.2063044 1.1905537 1.1747115 1.1587877 1.1427921 1.1267346 1.1106248 1.0944715 1.0782838 1.0620708 1.0458405 1.0296015 1.0133616 0.9971285 0.98090965 0.9647121 0.9485422 0.93240714 0.9163128 0.90026486 0.88426894 0.86833096 0.8524554 0.8366473 0.8209108 0.80525064 0.78967047 0.7741741 0.75876546 0.74344724 0.72822297 0.71309525 0.69806623 0.6831396 0.66831696 0.6536001 0.63899124 0.62449235 0.6101047 0.5958296 0.5816687 0.56762314 0.5536937 0.5398817 0.52618754 0.51261234 0.49915615 0.48582035 0.4726039 0.45950833 0.44653362 0.4336798 0.42094666 0.40833503 0.3958444 0.3834743 0.37122488 0.35909605 0.34708768 0.33519906 0.32342973 0.31177968 0.3002487 0.28883553 0.27754006 0.26636195 0.25530046 0.2443542 0.23352413 0.22280811 0.21220632 0.20171802"
knn_array = [float(x) for x in text_line_knn.split()]

text_line_pinn = "1.5098867 1.5047836 1.491132 1.4687743 1.4377599 1.3982475 1.3504562 1.2946498 1.2311366 1.1602726 1.0824728 0.99821395 0.9080406 0.8125687 0.7124856 0.608549 0.5015836 0.39246953 0.28213632 0.17154258 0.061658382 -0.04655592 -0.15217122 -0.25431043 -0.35216385 -0.44500583 -0.5321994 -0.61320037 -0.68755955 -0.75491136 -0.8149763 -0.8675434 -0.9124692 -0.9496656 -0.97909755 -1.0007718 -1.014739 -1.0210869 -1.0199406 -1.0114608 -0.9958417 -0.9733142 -0.9441398 -0.9086177 -0.86707735 -0.81988305 -0.7674324 -0.7101562 -0.64852476 -0.58304375 -0.51425964 -0.44275975 -0.3691749 -0.29417655 -0.21847388 -0.14280313 -0.067920774 0.0054156985 0.07646627 0.1445245 0.20894276 0.2691428 0.32463977 0.3750419 0.42006186 0.4595113 0.49329972 0.5214211 0.5439461 0.56101006 0.5728 0.57954174 0.58149177 0.5789265 0.5721348 0.56141156 0.5470517 0.5293487 0.5085876 0.48504594 0.4589918 0.43068013 0.4003553 0.36824784 0.33457813 0.29955167 0.2633617 0.22619072 0.1882082 0.14957249 0.11043033 0.07091707 0.031159282 -0.008728534 -0.04864064 -0.088480085 -0.12815979 -0.16760066 -0.20673078 -0.24548721"
pinn_array = [float(x) for x in text_line_pinn.split()]

visualizer.plot_best_runs_train(np.linspace(0, 3, 100), y_test, x_train, y_train, knn_array, pinn_array, 1, 3, 4)

knn_mean = "1.5707964 1.570277 1.5693214 1.5679419 1.5661509 1.5639634 1.5613955 1.5584643 1.5551884 1.551587 1.5476797 1.5434872 1.5390303 1.5343294 1.5294056 1.5242796 1.5189711 1.5135 1.5078855 1.5021454 1.4962975 1.490358 1.4843426 1.478266 1.4721417 1.4659828 1.4598001 1.4536048 1.4474066 1.4412143 1.435036 1.4288788 1.4227492 1.4166529 1.4105952 1.4045801 1.398612 1.3926942 1.3868296 1.3810208 1.3752698 1.3695787 1.3639491 1.3583819 1.352878 1.3474388 1.3420646 1.336756 1.331513 1.3263359 1.3212254 1.3161805 1.3112015 1.3062885 1.3014405 1.2966582 1.2919405 1.2872874 1.2826983 1.2781729 1.2737104 1.269311 1.2649734 1.2606976 1.2564828 1.2523289 1.2482349 1.2442003 1.2402248 1.2363079 1.2324486 1.2286466 1.2249018 1.221213 1.2175798 1.2140021 1.2104785 1.2070096 1.2035939 1.2002312 1.1969209 1.1936626 1.1904558 1.1872998 1.1841942 1.1811386 1.1781323 1.1751745 1.1722654 1.1694041 1.1665901 1.1638229 1.161102 1.1584272 1.1557976 1.1532125 1.1506722 1.1481754 1.1457224 1.1433119"
knn_mean_list = np.array([float(x) for x in knn_mean.split()])

knn_standard_deviation = "0.0 0.03386614 0.06793718 0.102178626 0.13655403 0.17102593 0.205555 0.24010125 0.27462393 0.3090821 0.3434345 0.37764055 0.41166008 0.4454538 0.47898403 0.51221436 0.5451102 0.57763916 0.6097706 0.6414767 0.67273176 0.70351243 0.73379827 0.7635708 0.79281485 0.8215171 0.84966636 0.8772541 0.9042743 0.9307218 0.95659477 0.9818922 1.0066148 1.0307652 1.0543469 1.0773648 1.099825 1.1217344 1.1431006 1.1639323 1.1842386 1.2040292 1.2233138 1.2421031 1.2604078 1.2782388 1.2956071 1.3125236 1.329 1.3450471 1.3606763 1.3758984 1.3907244 1.4051654 1.4192314 1.4329342 1.446283 1.4592881 1.47196 1.4843079 1.4963416 1.5080699 1.5195023 1.5306474 1.5415139 1.55211 1.562444 1.5725235 1.5823563 1.5919498 1.6013113 1.6104476 1.6193656 1.6280719 1.6365726 1.644874 1.652982 1.6609026 1.6686407 1.676203 1.6835936 1.6908177 1.6978804 1.7047867 1.7115403 1.7181466 1.7246095 1.7309328 1.737121 1.7431778 1.7491068 1.7549115 1.7605958 1.766163 1.7716161 1.7769585 1.7821932 1.7873231 1.792351 1.7972798"
knn_standard_deviation_list = np.array([float(x) for x in knn_standard_deviation.split()])

pinn_mean = "1.4937844 1.4894478 1.47669 1.4552214 1.4250395 1.3863245 1.3393663 1.2845218 1.2221938 1.1528215 1.0768821 0.9948932 0.9074179 0.8150724 0.71853036 0.6185268 0.51585954 0.4113825 0.3059985 0.20064256 0.096261695 -0.006206249 -0.10585819 -0.201847 -0.2934008 -0.3798367 -0.46056914 -0.5351113 -0.60307455 -0.66415966 -0.7181508 -0.76490366 -0.8043362 -0.8364192 -0.86117 -0.8786435 -0.88893116 -0.8921564 -0.88847464 -0.87807477 -0.861179 -0.8380474 -0.8089779 -0.7743124 -0.7344354 -0.68977916 -0.64082015 -0.5880801 -0.5321218 -0.47354302 -0.41297063 -0.3510507 -0.28843904 -0.22579166 -0.16375323 -0.102947436 -0.043966614 0.012640091 0.06637813 0.11681545 0.16359434 0.2064352 0.24514103 0.2795943 0.309752 0.33563745 0.35733148 0.37495977 0.3886847 0.3986947 0.405196 0.4084056 0.40854588 0.40583915 0.40050572 0.3927597 0.38280746 0.370848 0.35706958 0.34165138 0.32476228 0.30656174 0.28719836 0.266812 0.24553318 0.22348323 0.2007753 0.17751396 0.15379673 0.12971292 0.10534533 0.08076954 0.05605551 0.031266462 0.0064602145 -0.018310752 -0.04299889 -0.06756182 -0.091961086 -0.11616279"
pinn_mean_list = np.array([float(x) for x in pinn_mean.split()])

pinn_standard_deviation = "0.012642189 0.012406468 0.0119768465 0.011548735 0.011260283 0.011159742 0.011205948 0.011307444 0.01136479 0.011296427 0.011050423 0.010606902 0.009987323 0.009276574 0.008662573 0.008470749 0.009088559 0.010726515 0.013307267 0.016625764 0.02048737 0.024737831 0.029253546 0.033932965 0.038690582 0.043457154 0.048176724 0.052805774 0.05731148 0.061668362 0.06585787 0.06986341 0.073670715 0.07726483 0.08062951 0.083745845 0.08659137 0.08913798 0.09135235 0.09319285 0.094608836 0.09554084 0.095917635 0.095660426 0.094682515 0.09289332 0.0902032 0.08652929 0.08180281 0.0759764 0.069031395 0.06098604 0.051907353 0.04193075 0.03132302 0.020744383 0.012784907 0.014930836 0.025126541 0.037264604 0.049716335 0.061935294 0.07361772 0.08454528 0.09455255 0.103511624 0.11132968 0.11794298 0.12331535 0.12743405 0.13030605 0.13195553 0.13241951 0.13174625 0.12999192 0.1272184 0.12349136 0.11887973 0.113452695 0.10728064 0.10043387 0.09298141 0.08499287 0.07653699 0.06768583 0.058514852 0.049114224 0.039606016 0.030203009 0.021404663 0.014769021 0.014154419 0.020245671 0.029134983 0.038944185 0.049094412 0.05936828 0.06966099 0.07991159 0.09007991"
pinn_standard_deviation_list = np.array([float(x) for x in pinn_standard_deviation.split()])

visualizer.plot_netz_grafischer_vergleich_train(np.linspace(0, 3, 100), y_test, x_train, y_train, knn_mean_list, knn_standard_deviation_list, pinn_mean_list, pinn_standard_deviation_list, 1)

# Trainingsdurchläufe
train_iterations = 5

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

for elem in anz_data:
    # Listen mit Trainingsergebnissen
    knn_prediction_list = []
    pinn_prediction_list = []
    pendel_data_train = generator.generate_pendel_data(t_span, vec_0, t_eval=np.linspace(0, 3, elem))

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

    if elem != 0:

        # Trainingsdaten für das Feedforward-Modell
        x_train = np.array(pendel_data_train.t).reshape(-1, 1)
        y_train = pendel_data_train.y[0].reshape(-1, 1)

        for i in range(train_iterations):
            print(f"Trainingsdurchlauf: {i}")

            # Feedforward-Modell
            feedforward_model = model.PendelFNN()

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

            # Ergebnisse den Listen hinzufügen
            knn_prediction_list.append(y_pred)
            pinn_prediction_list.append(y_pred_pinn)

            # Root Mean Squared Error Berechnen
            rmse_knn = root_mean_squared_error(y_test, y_pred)
            rmse_pinn = root_mean_squared_error(y_test, y_pred_pinn)
            rmse_knn_list.append(rmse_knn)
            rmse_pinn_list.append(rmse_pinn)

            if (rmse_knn < lowest_knn_rmse):
                lowest_knn_rmse = rmse_knn
                best_knn_run = y_pred
                best_knn_title = i

            if (rmse_pinn < lowest_pinn_rmse):
                lowest_pinn_rmse = rmse_pinn
                best_pinn_run = y_pred_pinn
                best_pinn_title = i

        # Besten-Durchläufe KNN & PINN
        visualizer.plot_best_runs_train(np.linspace(0, 3, 100), y_test, x_train, y_train, best_knn_run, best_pinn_run, elem, best_knn_title, best_pinn_title)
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

        visualizer.plot_netz_grafischer_vergleich_train(np.linspace(0, 3, 100), y_test, x_train, y_train, knn_mean_list, knn_standard_deviation_list, pinn_mean_list, pinn_standard_deviation_list, elem)

        with open("data/data_szen_three.txt", "a") as file:
            file.write("Datenpunkte " + str(elem) + "\n")

            file.write("Best KNN Durchlauf: " + str(best_knn_title + 1) + "\n")
            file.write(" ".join(map(str, best_knn_run.flatten())) + "\n")
            file.write("KNN-Best-RMSE: " + "\n")
            file.write(str(lowest_knn_rmse) + "\n")

            file.write("Best PINN Durchlauf: " + str(best_pinn_title + 1) + "\n")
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

visualizer.plot_rmse_anz_data_vergleich(anz_data, knn_error_list, pinn_error_list, knn_error_standard_deviation_list, pinn_error_standard_deviation_list)
with open("data/data_szen_three.txt", "a") as file:
    file.write("\n")

    file.write("Anzahl Datenpunkte" + "\n")
    file.write(" ".join(map(str, anz_data)))

    file.write("\n")

    file.write("knn-rmse: " + "\n")
    file.write(" ".join(map(str, knn_error_list)) + "\n")
    file.write(" ".join(map(str, knn_error_standard_deviation_list)) + "\n")

    file.write("\n")

    file.write("pinn-rmse: " + "\n")
    file.write(" ".join(map(str, pinn_error_list)) + "\n")
    file.write(" ".join(map(str, pinn_error_standard_deviation_list)) + "\n")
"""