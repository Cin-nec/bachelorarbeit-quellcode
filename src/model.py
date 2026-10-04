import keras
from keras import layers

class PendelFNN(keras.Model):
    def __init__(self, hidden_layer_count=3, input_dim=1, activation_function="tanh", neurons_per_layer=20):
        super().__init__()
        self.hiddenLayers = []
        for i in range(hidden_layer_count):
            self.hiddenLayers.append(layers.Dense(neurons_per_layer, activation=activation_function))

        self.outputLayer = layers.Dense(1)

    def call(self, inputs):
        x = inputs

        for layer in self.hiddenLayers:
            x = layer(x)

        return self.outputLayer(x)