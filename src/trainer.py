import keras
import tensorflow as tf
import numpy as np

class Trainer:
    def __init__(self):
        self.optimizer = keras.optimizers.Adam(learning_rate=0.001)
        self.l = 1
        self.g = 9.81

    def train_pinn(self, t_data, theta_data, t_phys, model, epochs=500):
        t_data = tf.cast(t_data, tf.float32)
        theta_data = tf.cast(theta_data, tf.float32)
        t_phys = tf.cast(t_phys, tf.float32)

        for epoch in range(epochs):
            print(f"\nStart der Epoche {epoch}")

            with tf.GradientTape() as tape:
                physics_loss = self.physic_loss_function(t_phys, model)
                data_loss = tf.reduce_mean(tf.square(model(t_data) - theta_data))

                total_loss = 10 * data_loss + 1 * physics_loss

            gradients = tape.gradient(total_loss, model.trainable_variables)
            self.optimizer.apply_gradients(zip(gradients, model.trainable_variables))


    def physic_loss_function(self, t, model):
        with tf.GradientTape() as tape1:
            tape1.watch(t)
            with tf.GradientTape() as tape2:
                tape2.watch(t)
                theta = model(t)
            dtheta_dt = tape2.gradient(theta, t)
        d2theta_dt2 = tape1.gradient(dtheta_dt, t)
        del tape1, tape2

        pendel_physic_loss = d2theta_dt2 + self.g / self.l * tf.sin(theta)

        return tf.reduce_mean(tf.square(pendel_physic_loss))

