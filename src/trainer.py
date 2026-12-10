import keras
import tensorflow as tf
import numpy as np

class Trainer:
    """
    Enthält die Verlustfunktion des PINN.
    """
    def __init__(self):
        self.optimizer = keras.optimizers.Adam(learning_rate=0.001)
        self.l = 1
        self.g = 9.81

    def train_pinn(self, t_data, theta_data, t_phys, t_initial, model, epochs):
        """
        Haupttrainingsschleife des PINN. Berücksichtigt die gesamte Verlustfunktion aus Daten, Differentialgleichung
        und Startzustand.

        :param t_data: Zeitpunkte der Daten
        :param theta_data: Auslenkungen der Daten
        :param t_phys: Kollokationspunkte
        :param t_initial: Startzustand
        :param model: Das neuronale Netz
        :param epochs: Anzahl an Epochen
        """
        # Umwandlung in geeignete Datenformate
        t_data = tf.cast(t_data, tf.float32)
        theta_data = tf.cast(theta_data, tf.float32)
        t_phys = tf.cast(t_phys, tf.float32)

        # Festlegung der Gewichtungen
        data_weight = 50
        physic_weight = 0.0
        initial_weight = 900

        # Durchlauf der Epochen
        for epoch in range(epochs):
            #print(f"\nStart der Epoche {epoch}")

            # Anpassen der Gewichtungen
            if(epoch > 500):
                physic_weight = 5.0
            elif(epoch > 200):
                physic_weight = 0.1
            elif(epoch > 100):
                initial_weight = 100

            # Zusammensetzen der Teile der Verlustfunktionen
            with tf.GradientTape() as tape:
                physics_loss = self.physic_loss_function(t_phys, model)
                data_loss = tf.reduce_mean(tf.square(model(t_data) - theta_data))
                initial_loss = self.initial_loss_function(t_initial, model)

                total_loss = data_weight * data_loss + physic_weight * physics_loss + initial_weight * initial_loss

            # Berechnung des Gesamtgradienten und Aufruf des Optimierers
            gradients = tape.gradient(total_loss, model.trainable_variables)
            self.optimizer.apply_gradients(zip(gradients, model.trainable_variables))

            print(f"Data Loss: {data_loss.numpy():.5f} | Phys Loss: {physics_loss.numpy():.5f} | Init Loss: {initial_loss.numpy():.5f}")

    def train_pinn_with_zero_data(self, t_phys, t_initial, model, epochs):
        """Trainingsschleife für den Sonderfall ohne Daten-Loss.

        :param t_phys: Kollokationspunkte
        :param t_initial: Startzustand
        :param model: Das neuronale Netz
        :param epochs: Anzahl an Epochen
        """

        # Kollokationspunkte in geeignetes Datenformat bringen
        t_phys = tf.cast(t_phys, tf.float32)

        # Gewichtungen
        physic_weight = 0.0
        initial_weight = 900

        # Epochendurchlauf
        for epoch in range(epochs):
            #print(f"\nStart der Epoche {epoch}")

            # Anpassen der Gewichtungen
            if (epoch > 500):
                physic_weight = 5.0
            elif (epoch > 200):
                physic_weight = 0.1
            elif (epoch > 100):
                initial_weight = 100

            # Zusammensetzen der Teile der Verlustfunktionen
            with tf.GradientTape() as tape:
                physics_loss = self.physic_loss_function(t_phys, model)
                initial_loss = self.initial_loss_function(t_initial, model)

                total_loss = physic_weight * physics_loss + initial_weight * initial_loss

            # Berechnung des Gesamtgradienten und Aufruf des Optimierers
            gradients = tape.gradient(total_loss, model.trainable_variables)
            self.optimizer.apply_gradients(zip(gradients, model.trainable_variables))

            print(f"Phys Loss: {physics_loss.numpy():.5f} | Init Loss: {initial_loss.numpy():.5f}")


    def physic_loss_function(self, t, model):
        """
        Implementierung der Verlustfunktion der Differentialgleichung über automatische Differenzierung.

        :param t: Eingabe Zeit
        :param model: Das neuronale Netz
        :return: Gibt die Verlustfunktion zurück
        """
        with tf.GradientTape() as tape1:
            tape1.watch(t)
            with tf.GradientTape() as tape2:
                tape2.watch(t)
                theta = model(t)
            dtheta_dt = tape2.gradient(theta, t)
        d2theta_dt2 = tape1.gradient(dtheta_dt, t)
        del tape1, tape2

        # Zusammenfügen der Differentialgleichung
        pendel_physic_loss = d2theta_dt2 + self.g / self.l * tf.sin(theta)

        # Quadrieren und den Mittelwert bilden
        return tf.reduce_mean(tf.square(pendel_physic_loss))

    def initial_loss_function(self, t_initial, model):
        """
        Implementierung der Verlustfunktion, die die Abweichung vom Startzustand beschreibt, über automatische Differenzierung.

        :param t_initial: Anfangszustand bestehend aus initialer Auslenkung und Auslenkungsgeschwindigkeit
        :param model: Das neuronale Netz
        :return: Gibt die Verlustfunktion zurück
        """

        # Startzustand generieren
        t = tf.zeros((1, 1))
        with tf.GradientTape() as tape:
            tape.watch(t)
            theta_initial_loss = model(t)
        d1theta_dt1_initial_loss = tape.gradient(theta_initial_loss, t)
        del tape

        return tf.reduce_mean(tf.square(theta_initial_loss - t_initial[0]) + tf.square(d1theta_dt1_initial_loss - t_initial[1]))
