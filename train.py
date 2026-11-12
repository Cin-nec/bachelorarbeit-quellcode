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

text_line_pinn = "1.7589233 1.7584819 1.7526952 1.7408812 1.7225044 1.6971718 1.6646022 1.6245788 1.5769132 1.5214176 1.4579018 1.3861841 1.306112 1.2175889 1.120608 1.0152808 0.90186316 0.78078026 0.6526404 0.5182422 0.37856933 0.23477627 0.08815904 -0.059881907 -0.2078842 -0.35437056 -0.49790183 -0.63711303 -0.77075523 -0.8977167 -1.0170423 -1.1279352 -1.2297562 -1.3220079 -1.4043218 -1.4764363 -1.5381761 -1.5894315 -1.6301436 -1.6602812 -1.6798353 -1.6888041 -1.6871883 -1.674989 -1.6522065 -1.6188432 -1.5749134 -1.5204484 -1.4555119 -1.3802186 -1.2947454 -1.199357 -1.0944246 -0.9804467 -0.85806936 -0.7280959 -0.591498 -0.44941434 -0.30313972 -0.15410228 -0.0038330816 0.14607242 0.29400226 0.4383767 0.57769436 0.7105721 0.83577836 0.95225495 1.0591195 1.1556594 1.2413106 1.3156344 1.3782748 1.4289371 1.467353 1.4932661 1.5064195 1.506558 1.4934402 1.4668514 1.4266315 1.3726989 1.3050793 1.2239366 1.1296005 1.022589 0.90363127 0.7736703 0.6338647 0.48556212 0.33027777 0.16964644 0.005388681 -0.16073503 -0.32696185 -0.4915581 -0.65286297 -0.80933446 -0.9595992 -1.1025119"
pinn_array = [float(x) for x in text_line_pinn.split()]

visualizer.plot_best_runs(np.linspace(0, 3, 100), y_test, knn_array, pinn_array, "10", 2, 2)

knn_mean = "1.7789813 1.6964116 1.5808161 1.5106658 1.5116458 1.6286788 1.6119539 1.5838513 1.5270573 1.4211876 1.2717651 1.0951278 0.8997715 0.9218263 2.7463443 1.3549162 0.5191658 0.2531801 0.09786911 -0.016558195 -0.09467075 -0.07297326 -0.067405164 -0.00021953107 0.18767583 0.6186668 -0.34865716 -1.7241412 -1.2356899 -1.01819 0.06965986 -2.123415 -2.1522381 -1.963222 -2.0616984 -2.4961078 -0.23851871 -0.67369634 -2.458924 -1.6284131 -0.31456092 -1.0603215 -1.3202524 -1.6588017 -2.0956175 -2.0664008 -1.966853 -1.8691688 -1.7695264 -1.6543398 -1.5112861 -1.3342861 -1.1434983 -0.98605627 -0.86495256 -0.77432173 -0.71036893 -0.61757714 -0.23792377 0.13191922 0.37957066 0.48497865 -0.23355 0.0047219708 0.16439694 0.19177137 -0.009568317 1.1216803 1.3380905 1.2464187 1.2397419 1.2837622 1.3646921 1.4831332 1.6482788 1.7666276 1.7311054 1.6030825 1.512572 1.4800057 1.4931321 1.7468737 2.5137043 2.54917 2.3494902 2.031605 1.0866233 0.9310141 0.92074716 0.90516883 0.8696052 0.8111457 0.72694814 0.6100546 0.45029983 0.2347149 -0.06985682 -0.5795381 -1.473229 -2.4687862"
knn_mean_list = np.array([float(x) for x in knn_mean.split()])

knn_standard_deviation = "0.97011983 0.78022957 0.5998014 0.5341644 0.44996253 0.70823586 0.6128586 0.61498034 0.5808869 0.4369651 0.2915665 0.37022945 0.7586008 1.1542131 6.062207 1.9660368 0.36388758 0.623491 0.7630246 0.6589855 0.5133486 0.52647597 0.7984529 1.2769564 2.729836 4.066292 1.2931838 2.213852 0.85369813 1.2401681 2.6113393 3.6350794 2.9984093 3.0258007 3.3537889 4.205208 2.965983 1.860119 3.7546844 0.6173452 4.077315 2.3756564 1.806187 0.5750736 1.5581416 1.6570182 1.5340457 1.4247231 1.3388371 1.2518595 1.1224957 0.92263407 0.70820934 0.61737806 0.6836766 0.7715229 0.90122277 0.97801584 0.37970546 0.73380214 1.064552 1.0096706 1.6942791 1.3397871 1.2169889 1.4662074 2.3937411 0.77324694 1.1189107 0.60834527 0.40149507 0.360106 0.4045332 0.56582147 0.90642124 1.1647611 0.99562025 0.5864583 0.3351664 0.5765408 1.5561635 2.555581 4.531704 4.316856 3.460676 2.3184261 0.6834947 1.2372149 1.3364432 1.3962034 1.4342295 1.4469038 1.4340272 1.3942958 1.3262366 1.2539077 1.3037866 1.8924775 3.598199 5.6268187"
knn_standard_deviation_list = np.array([float(x) for x in knn_standard_deviation.split()])

pinn_mean = "1.5942284 1.590556 1.5786716 1.5582236 1.5290204 1.4909842 1.4441209 1.3884941 1.3242164 1.2514471 1.170397 1.0813411 0.98462677 0.88068914 0.77006197 0.65338576 0.5314141 0.4050116 0.27514896 0.14288835 0.009361232 -0.12425702 -0.2567807 -0.38704595 -0.5139431 -0.63644445 -0.7536267 -0.86468387 -0.9689363 -1.0658271 -1.1549181 -1.2358761 -1.3084599 -1.3725026 -1.4278951 -1.4745713 -1.5124931 -1.5416375 -1.5619905 -1.573539 -1.5762655 -1.5701528 -1.5551792 -1.5313294 -1.4985933 -1.45698 -1.4065254 -1.3473014 -1.2794297 -1.2030946 -1.1185541 -1.0261517 -0.9263264 -0.8196217 -0.7066882 -0.588284 -0.46527115 -0.3386057 -0.20932183 -0.078513265 0.052690987 0.18315022 0.311741 0.43737888 0.55904245 0.6757858 0.7867565 0.8911993 0.9884607 1.0779873 1.1593231 1.2321036 1.2960441 1.3509349 1.3966289 1.433031 1.4600896 1.4777874 1.4861337 1.4851588 1.4749125 1.4554591 1.4268816 1.3892845 1.3427998 1.287595 1.2238837 1.1519324 1.0720738 0.98470956 0.89031637 0.78944826 0.68273324 0.5708691 0.45461452 0.3347743 0.21218733 0.08770182 -0.037842408 -0.16363634"
pinn_mean_list = np.array([float(x) for x in pinn_mean.split()])

pinn_standard_deviation = "0.057425354 0.058451466 0.060386185 0.06318935 0.066785395 0.07107535 0.07594614 0.08127548 0.08693333 0.09278165 0.09867492 0.10446142 0.10998514 0.115088776 0.11961775 0.12342423 0.12637281 0.12834671 0.12925489 0.12903875 0.12767914 0.12520166 0.121681646 0.11724865 0.11208881 0.106446706 0.1006228 0.09496673 0.08985983 0.08568439 0.082776435 0.0813706 0.08155581 0.083267674 0.086322345 0.09047603 0.09547916 0.101111464 0.10719505 0.113593265 0.12020345 0.12694718 0.13376138 0.14059047 0.14738122 0.15407772 0.1606197 0.16693997 0.17296524 0.17861666 0.18381137 0.18846595 0.19249903 0.1958362 0.19841358 0.20018306 0.20111597 0.20120688 0.20047937 0.19898598 0.19681294 0.1940784 0.19093253 0.18755218 0.18413398 0.1808823 0.17799643 0.17565258 0.17398828 0.17308989 0.17298397 0.17363876 0.17497127 0.176862 0.17917201 0.18176082 0.1845032 0.18730246 0.19010212 0.19289413 0.19572312 0.1986882 0.20193759 0.20565833 0.21005876 0.21534306 0.2216831 0.22918785 0.2378798 0.24768195 0.2584176 0.26982468 0.28157943 0.29332596 0.30470484 0.31538013 0.32506055 0.3335173 0.34059379 0.34621245"
pinn_standard_deviation_list = np.array([float(x) for x in pinn_standard_deviation.split()])

visualizer.plot_netz_grafischer_vergleich(np.linspace(0, 3, 100), y_test, knn_mean_list, knn_standard_deviation_list, pinn_mean_list, pinn_standard_deviation_list, "10")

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
