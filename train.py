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

# Trainingsdurchläufe
train_iterations = 5

# Konfigurationsparameter
t_span = [0, 3]  # Zeitspanne
vec_0 = np.array([np.pi/2, 0])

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
"""
text_line_knn = "3.943915 3.7158856 3.3859172 2.4661183 1.8476435 1.717955 1.696608 1.6909617 1.6876239 1.685223 1.6840504 1.684414 1.6862334 1.688723 1.6896199 1.682062 1.6341888 1.2262044 -2.2526588 -4.2247834 -5.913836 -1.900831 -1.6401659 0.91322184 18.853403 15.938466 13.133018 12.12077 5.539452 -2.3577056 -0.15039062 -0.043737173 -0.040581226 -0.040869355 -0.04336691 -0.057271123 -0.47351193 -8.15464 -8.714323 -8.743194 -8.74858 -8.74705 -8.733502 -8.636188 -6.7301493 -0.37153375 -0.053162575 -0.0410465 -0.039266825 -0.038711667 -0.03846073 -0.0383265 -0.038248897 -0.03820455 -0.038181305 -0.038175583 -0.03819096 -0.03825152 -0.03849542 -0.040151715 -0.06030929 -0.41937852 -3.9149837 -6.3372693 -6.887604 -7.695821 -8.258809 -7.800905 -5.703243 -2.085755 0.9101814 2.3648267 3.0064974 3.338983 3.5482082 3.6983027 3.8134418 3.9045382 3.9777145 4.037046 4.0855107 4.1253743 4.158386 4.18591 4.209011 4.2285256 4.245115 4.2592998 4.2715 4.28205 4.291221 4.2992315 4.306261 4.3124557 4.317939 4.3228106 4.3271546 4.331042 4.3345313 4.337674"
knn_array = [float(x) for x in text_line_knn.split()]

text_line_pinn = "1.8011221 1.8023996 1.7999725 1.7934449 1.7824302 1.766556 1.7454654 1.7188193 1.6862978 1.6476 1.6024443 1.5505692 1.4917332 1.4257187 1.3523345 1.271421 1.1828614 1.0865929 0.98261935 0.87103146 0.7520277 0.6259315 0.4932172 0.35452408 0.2106677 0.06263904 -0.08840537 -0.24117115 -0.3942677 -0.54625714 -0.69571406 -0.8412823 -0.98172456 -1.1159635 -1.2430986 -1.3624183 -1.4733897 -1.5756408 -1.6689354 -1.7531464 -1.8282278 -1.8941914 -1.9510828 -1.9989651 -2.0379043 -2.0679574 -2.089169 -2.1015573 -2.1051211 -2.0998292 -2.0856252 -2.0624237 -2.0301127 -1.9885579 -1.9376 -1.877062 -1.8067588 -1.7264954 -1.6360828 -1.5353484 -1.4241592 -1.3024398 -1.1702127 -1.027632 -0.87504107 -0.71301484 -0.54241586 -0.36442134 -0.18052642 0.0075003 0.19769216 0.3880175 0.5764831 0.76127076 0.94080263 1.1137925 1.2792493 1.4364547 1.58495 1.7244905 1.8550174 1.9766281 2.0895543 2.1941173 2.290725 2.3798351 2.4619431 2.53756 2.6072001 2.6713696 2.7305548 2.7852218 2.835804 2.8827057 2.9262981 2.966921 3.0048804 3.0404544 3.0738914 3.105414"
pinn_array = [float(x) for x in text_line_pinn.split()]

visualizer.plot_best_runs(np.linspace(0, 3, 100), y_test, knn_array, pinn_array, "10", 2, 1)

knn_mean = "3.0154786 3.6901784 3.7978096 2.8848891 -0.60435057 1.6994078 2.490089 2.5632615 2.5987153 2.6199763 2.6058826 2.214494 0.09101536 -0.075665735 0.61689603 2.2275004 2.4284225 1.9044125 -2.0189528 -4.1564736 -7.8120055 0.65290624 -2.2374356 0.92147255 18.711647 15.964374 13.190905 11.961528 5.4608393 -2.8751175 -0.79129577 -0.630957 -0.58817226 -0.4057118 -0.13732712 -0.091913745 -0.5050014 -8.284039 -8.75986 -8.774233 -8.774683 -8.807279 -9.180252 -8.873441 -6.714096 0.2971701 0.4018631 0.10240908 -0.084700465 -0.17161134 -0.2115818 -0.22982535 -0.23737068 -0.23849645 -0.23176423 -0.19901696 -0.01958921 0.63768876 1.0703206 1.1657127 1.1588479 0.65881526 -4.0043464 -6.857367 -7.310801 -8.047781 -8.652995 -7.855336 -5.6138086 -2.1003723 0.91009176 2.3621643 2.9779656 3.2749782 3.4464011 3.5628858 3.6543794 3.736916 3.821256 3.9150872 4.0225673 4.1431723 4.271434 4.398265 4.51355 4.6089644 4.679505 4.722538 4.7349753 4.7107153 4.6418614 4.527938 4.3884883 4.257141 4.156511 4.0887775 4.0459795 4.019513 4.0031505 3.992948"
knn_mean_list = np.array([float(x) for x in knn_mean.split()])

knn_standard_deviation = "1.2208898 0.8115263 1.1732357 0.626066 2.6384983 1.1101451 1.8965142 1.9912633 2.0519123 2.091277 2.074992 1.5189538 1.9395287 2.184818 1.4462893 1.4671825 1.8145211 1.5067852 0.6811179 0.3050959 3.2478757 3.8712363 1.2586901 0.027433878 0.19457649 0.09074872 0.08444781 0.20821236 0.09754666 1.5489887 0.38124597 0.38317314 0.36017627 0.30025768 0.6519853 0.73818374 0.7206891 0.3861161 0.44256106 0.4437072 0.44117787 0.3749593 0.5498984 0.2931728 0.41760528 0.6224012 0.40747315 0.4889408 0.6658084 0.75532496 0.7956302 0.8137057 0.82100666 0.8216033 0.81339717 0.77622765 0.5918039 0.6034745 1.0749915 1.215344 1.2526214 1.1414574 0.3274446 0.49583218 0.3757578 0.24788152 0.5050506 0.17452793 0.44676438 0.3558986 0.12440865 0.20169476 0.1678907 0.17495754 0.21173747 0.24558365 0.2648117 0.26466691 0.2415569 0.19341731 0.12454797 0.07643262 0.14645404 0.2618116 0.37670577 0.47513682 0.548153 0.5909751 0.59928685 0.5652041 0.47728553 0.3320173 0.15607582 0.06728356 0.1731695 0.25946924 0.31628844 0.35304284 0.377155 0.39337745"
knn_standard_deviation_list = np.array([float(x) for x in knn_standard_deviation.split()])

pinn_mean = "1.801266 1.8024473 1.7998283 1.7930949 1.7819147 1.7659457 1.7448375 1.7182404 1.6858082 1.6472061 1.6021144 1.5502352 1.4912964 1.425059 1.3513219 1.2699292 1.1807802 1.0838377 0.97914374 0.8668305 0.74713945 0.6204376 0.48723298 0.34818906 0.20413081 0.056044467 -0.09493434 -0.24754532 -0.40043968 -0.5522242 -0.70151615 -0.84698975 -0.98742646 -1.1217505 -1.2490491 -1.3685865 -1.4797992 -1.5822792 -1.675759 -1.7600863 -1.8351969 -1.9010928 -1.9578205 -2.0054526 -2.0440705 -2.073755 -2.094575 -2.1065788 -2.1097903 -2.1042056 -2.0897884 -2.0664692 -2.0341442 -1.9926784 -1.9419048 -1.881629 -1.8116348 -1.7316961 -1.6415838 -1.5410877 -1.4300368 -1.3083341 -1.1759912 -1.0331715 -0.88023865 -0.71780765 -0.5467747 -0.36833528 -0.18397976 0.0045565935 0.19536635 0.3864739 0.57593 0.7619244 0.94285357 1.1173729 1.2844188 1.4432144 1.5932468 1.7342529 1.866175 1.9891421 2.103426 2.2094085 2.3075566 2.3983893 2.4824564 2.5603216 2.6325417 2.6996608 2.7621982 2.8206482 2.87547 2.927095 2.975917 3.0223022 3.0665812 3.1090581 3.1500053 3.189668"
pinn_mean_list = np.array([float(x) for x in pinn_mean.split()])

pinn_standard_deviation = "0.001031989 0.0009538182 0.0007166143 0.0006002603 0.0009887853 0.001666756 0.0024388018 0.0032247743 0.0039734845 0.0046439893 0.005204696 0.0056344597 0.0059215743 0.0060664625 0.0060824133 0.0059961034 0.005845872 0.005681816 0.005555884 0.0055093006 0.0055601923 0.0056929626 0.0058671627 0.006033565 0.006147089 0.0061777355 0.006116025 0.005969554 0.005761933 0.0055229347 0.005285455 0.0050753052 0.004907191 0.0047879694 0.0047154855 0.0046864036 0.004697103 0.0047439444 0.004821657 0.0049219076 0.005031958 0.0051352293 0.005216405 0.0052634445 0.0052664075 0.005225075 0.005140375 0.0050236033 0.0048862393 0.0047447523 0.0046154303 0.0045152856 0.004456872 0.0044487338 0.004493112 0.0045859017 0.0047166343 0.004870366 0.005028151 0.0051663583 0.005262934 0.0052984133 0.0052579837 0.005142187 0.0049668066 0.004776836 0.004646065 0.0046700113 0.004930625 0.0054590665 0.006220158 0.007147309 0.008175812 0.009255503 0.010360752 0.01148302 0.012633831 0.013831098 0.0151038375 0.016480327 0.017985567 0.019643914 0.021476675 0.023501607 0.025739152 0.028208481 0.03093224 0.03393885 0.037259977 0.04093537 0.045010243 0.049538374 0.054578792 0.06020023 0.06647402 0.073478974 0.08129465 0.09000313 0.09968283 0.11040763"
pinn_standard_deviation_list = np.array([float(x) for x in pinn_standard_deviation.split()])

visualizer.plot_netz_grafischer_vergleich(np.linspace(0, 3, 100), y_test, knn_mean_list, knn_standard_deviation_list, pinn_mean_list, pinn_standard_deviation_list, "10")
"""
# Durchlauf Szenario 1
pendel_data_train = generator.generate_pendel_data(t_span, vec_0, t_eval=np.linspace(0, 3, 100))

# Speichert Root Mean Squared Error Werte der einzelnen Durchläufe
rmse_knn_list = []
rmse_pinn_list = []

knn_prediction_list = []
pinn_prediction_list = []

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
"""
#
for elem in rauschen:
    # Listen mit Trainingsergebnissen
    knn_prediction_list = []
    pinn_prediction_list = []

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