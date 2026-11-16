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
"""
# Anzahl Datenpunkte = 0
train_iterations = 5

best_pinn_run = 0
best_pinn_title = ""
lowest_pinn_rmse = float("inf")

# Funktion um den Root Mean Squared Error zu berechnen
def root_mean_squared_error(data_list, prediction_list):
    return np.sqrt(np.mean(np.square((data_list - prediction_list))))

rmse_pinn_list = []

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

    rmse_pinn = root_mean_squared_error(y_test, y_pred_pinn)

    if (rmse_pinn < lowest_pinn_rmse):
        lowest_pinn_rmse = rmse_pinn
        best_pinn_run = y_pred_pinn
        best_pinn_title = i

visualizer.plot_best_pinn_runs_with_zero_data(x_test, y_test, best_pinn_run, best_pinn_title)

# Generierung von Plots

# Trainingsdaten
pendel_data_train = generator.generate_pendel_data(t_span, vec_0, t_eval=np.linspace(0, 3, 1))
x_train = np.array(pendel_data_train.t).reshape(-1, 1)
y_train = pendel_data_train.y[0].reshape(-1, 1)

text_line_knn = "1.5707964 1.5250582 1.4786468 1.4316204 1.3840394 1.3359678 1.2874715 1.2386179 1.189477 1.1401184 1.0906131 1.0410323 0.9914459 0.9419242 0.8925352 0.843346 0.79442114 0.7458227 0.69761044 0.6498408 0.6025667 0.5558386 0.50970227 0.46420035 0.41937137 0.37525034 0.33186862 0.28925362 0.24742886 0.20641443 0.16622753 0.12688066 0.08838552 0.05074784 0.013973324 -0.021936553 -0.05698292 -0.09116781 -0.12449619 -0.15697485 -0.18861265 -0.21941863 -0.24940479 -0.27858338 -0.30696768 -0.33457232 -0.36141247 -0.38750315 -0.41286206 -0.43750435 -0.4614479 -0.4847101 -0.50730807 -0.52925974 -0.5505817 -0.57129216 -0.59140795 -0.6109469 -0.62992543 -0.64836055 -0.6662689 -0.6836666 -0.7005693 -0.7169929 -0.73295295 -0.7484639 -0.76354057 -0.778197 -0.79244703 -0.8063041 -0.8197812 -0.83289164 -0.84564644 -0.8580588 -0.87013984 -0.8819006 -0.8933517 -0.90450406 -0.9153677 -0.9259528 -0.9362683 -0.94632316 -0.95612663 -0.96568733 -0.9750127 -0.98411155 -0.9929912 -1.0016589 -1.0101222 -1.0183874 -1.0264609 -1.0343497 -1.0420594 -1.0495965 -1.0569663 -1.0641738 -1.0712254 -1.0781249 -1.0848777 -1.0914893"
knn_array = [float(x) for x in text_line_knn.split()]

text_line_pinn = "1.5000542 1.4967151 1.4853687 1.4656402 1.4373319 1.4004095 1.3549863 1.3013005 1.2396979 1.170618 1.0945785 1.0121644 0.92402405 0.8308622 0.73343277 0.63253886 0.52902234 0.4237568 0.31763586 0.21156071 0.10641888 0.0030751359 -0.09764927 -0.19499008 -0.28825074 -0.37680715 -0.46011463 -0.537703 -0.60917544 -0.6742009 -0.7325047 -0.7838664 -0.8281058 -0.8650801 -0.8946803 -0.9168265 -0.9314679 -0.93858516 -0.9381933 -0.9303468 -0.9151466 -0.8927475 -0.86336356 -0.82727957 -0.78485155 -0.7365173 -0.6827904 -0.6242672 -0.56161475 -0.49556538 -0.42690423 -0.35645288 -0.28505096 -0.21353942 -0.14273645 -0.073418446 -0.006309783 0.05794046 0.11876752 0.17569292 0.22833617 0.27640733 0.31970963 0.35812935 0.39162892 0.4202418 0.44405782 0.46321478 0.47789037 0.48829117 0.49464807 0.49720415 0.49621007 0.49192306 0.48459673 0.47448078 0.46181628 0.44683722 0.42976478 0.41080812 0.3901663 0.36802378 0.3445528 0.31991348 0.29425338 0.2677095 0.24040632 0.21245861 0.18397221 0.15504184 0.12575635 0.096193455 0.066425614 0.036518715 0.0065297727 -0.02348662 -0.05348278 -0.08341617 -0.11324776 -0.14294294"
pinn_array = [float(x) for x in text_line_pinn.split()]

visualizer.plot_best_runs_train(np.linspace(0, 3, 100), y_test, x_train, y_train, knn_array, pinn_array, 1, 3, 4)

knn_mean = "1.5812877 1.5615684 1.5396619 1.515274 1.4880823 1.4577365 1.4238604 1.3860583 1.3439212 1.2970412 1.2450268 1.1875268 1.1242577 1.0550349 0.9798066 0.8986844 0.8119676 0.7201542 0.623938 0.524188 0.42191213 0.31821412 0.2142426 0.11114517 0.010024716 -0.08809466 -0.18229437 -0.27177778 -0.3558778 -0.43405408 -0.50588644 -0.5710579 -0.62934 -0.6805729 -0.72464925 -0.7614986 -0.7910754 -0.81334835 -0.8282934 -0.8358875 -0.8361046 -0.8289138 -0.81427974 -0.7921669 -0.7625463 -0.72540927 -0.68078005 -0.62873995 -0.5694476 -0.50316674 -0.43029234 -0.3513693 -0.26710716 -0.17837755 -0.08619467 0.008318887 0.10398183 0.1996058 0.29405013 0.38626257 0.47531155 0.5604011 0.64087975 0.7162345 0.78608316 0.85015815 0.90829474 0.9604138 1.0065048 1.0466142 1.0808309 1.1092721 1.1320738 1.1493791 1.1613278 1.1680474 1.1696452 1.1662011 1.1577613 1.1443378 1.1259063 1.1024169 1.0738021 1.0399975 1.0009649 0.95671546 0.9073325 0.8529859 0.7939445 0.7305726 0.6633293 0.5927547 0.51945615 0.44408697 0.36732775 0.28986126 0.21235357 0.13542962 0.059658423 -0.014461251"
knn_mean_list = np.array([float(x) for x in knn_mean.split()])

knn_standard_deviation = "0.015437387 0.019992318 0.034191433 0.05113162 0.06948989 0.08910019 0.110068336 0.13260442 0.15697342 0.18347009 0.21239749 0.24404423 0.27865952 0.31642708 0.3574423 0.40169346 0.4490543 0.49928588 0.55205196 0.606941 0.6634931 0.72121894 0.7796099 0.8381348 0.89623296 0.95330805 1.008734 1.061873 1.1121036 1.1588514 1.2016144 1.239978 1.2736205 1.3023068 1.3258773 1.3442345 1.3573301 1.3651533 1.3677229 1.3650805 1.3572867 1.3444209 1.3265828 1.3039013 1.2765468 1.24475 1.2088271 1.1692092 1.1264749 1.0813792 1.0348703 0.9880835 0.9423009 0.8988708 0.85908663 0.8240526 0.79456145 0.7710234 0.753463 0.7415821 0.7348601 0.7326593 0.7343091 0.7391602 0.7466098 0.7561097 0.767164 0.7793245 0.79218704 0.805389 0.81860685 0.83155483 0.84398234 0.8556703 0.8664272 0.8760828 0.8844831 0.89148456 0.89695054 0.9007499 0.9027595 0.9028717 0.9010079 0.8971363 0.89129364 0.88360876 0.8743189 0.86378086 0.8524707 0.8409694 0.8299385 0.82008064 0.8120911 0.8066021 0.80412745 0.8050176 0.8094299 0.8173244 0.82848215 0.8425426"
knn_standard_deviation_list = np.array([float(x) for x in knn_standard_deviation.split()])

pinn_mean = "1.5321503 1.5281253 1.5156585 1.4943538 1.4640579 1.4247919 1.3766931 1.3199829 1.2549497 1.1819409 1.1013612 1.0136727 0.91939706 0.8191192 0.713492 0.60324246 0.48917544 0.3721741 0.25319463 0.1332524 0.013399912 -0.105297215 -0.2217925 -0.33508578 -0.4442514 -0.5484569 -0.6469792 -0.73920816 -0.8246486 -0.90291256 -0.9737097 -1.0368335 -1.0921487 -1.1395762 -1.1790805 -1.2106607 -1.2343365 -1.250146 -1.258139 -1.2583736 -1.2509171 -1.235847 -1.213255 -1.1832511 -1.1459713 -1.1015832 -1.0502945 -0.99236083 -0.9280914 -0.85785735 -0.7820931 -0.7012997 -0.61604303 -0.52695334 -0.43471524 -0.34006003 -0.24375524 -0.1465911 -0.049363837 0.047137417 0.14214689 0.2349334 0.32481384 0.411158 0.49339503 0.57101417 0.64356613 0.71066123 0.7719696 0.82722014 0.8761984 0.91874695 0.95475984 0.9841817 1.0070008 1.0232443 1.0329705 1.0362664 1.0332389 1.0240116 1.008723 0.9875231 0.96057445 0.9280518 0.890145 0.8470606 0.7990247 0.7462832 0.6891082 0.6277944 0.5626618 0.4940546 0.4223408 0.3479085 0.27116162 0.19251584 0.11239396 0.031215597 -0.05060756 -0.13267958"
pinn_mean_list = np.array([float(x) for x in pinn_mean.split()])

pinn_standard_deviation = "0.049147747 0.04899033 0.048548553 0.047881417 0.047027495 0.045980737 0.044685695 0.043044712 0.040929638 0.038196858 0.034707222 0.030356614 0.025138807 0.01933581 0.01425692 0.013958651 0.020991404 0.03234127 0.046075165 0.061497923 0.07824744 0.09604399 0.114628226 0.13374774 0.1531588 0.1726308 0.19195247 0.21093462 0.22941247 0.24724546 0.26431513 0.28052142 0.29577968 0.3100148 0.32315826 0.33514264 0.34589824 0.35534963 0.36341348 0.36999553 0.37499046 0.37828004 0.37973484 0.37921396 0.37656832 0.37164405 0.3642868 0.35434923 0.34169853 0.32622793 0.30786762 0.2866005 0.2624792 0.23564981 0.20638934 0.1751776 0.14286985 0.111171216 0.084030785 0.070434876 0.07990487 0.10734219 0.14288993 0.18156755 0.22119083 0.2606158 0.2991135 0.33615124 0.37130758 0.4042365 0.43465137 0.462316 0.48703808 0.5086644 0.52707595 0.5421809 0.5539117 0.562218 0.5670643 0.56842625 0.5662889 0.5606467 0.5515031 0.53887343 0.52278745 0.5032932 0.48046106 0.45438832 0.4252057 0.39308193 0.35823125 0.32092577 0.28151459 0.24046664 0.19846734 0.1566809 0.117532246 0.08709577 0.078403264 0.09827431"
pinn_standard_deviation_list = np.array([float(x) for x in pinn_standard_deviation.split()])

visualizer.plot_netz_grafischer_vergleich_train(np.linspace(0, 3, 100), y_test, x_train, y_train, knn_mean_list, knn_standard_deviation_list, pinn_mean_list, pinn_standard_deviation_list, 1)
"""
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