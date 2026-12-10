import keras
from keras import layers

class PendelFNN(keras.Model):
    """
    Einfaches Feedforward-Modell. Auch die Grundlage für das PINN.
    """

    def __init__(self, hidden_layer_count=4, activation_function="tanh", neurons_per_layer=50):
        """
        Initialisierung eines einfachen FNN

        :param hidden_layer_count: Anzahl an versteckten Schichten
        :param activation_function: Art der Aktivierungsfunktion
        :param neurons_per_layer: Anzahl der Neuronen pro Schicht
        """
        super().__init__()

        # Versteckte Schichten
        self.hiddenLayers = []
        for i in range(hidden_layer_count):
            self.hiddenLayers.append(layers.Dense(neurons_per_layer, activation=activation_function))

        # Ausgabeschicht
        self.outputLayer = layers.Dense(1)

    def call(self, inputs):
        """
        Implementierung der call-Methode. Reicht die Eingabe der vorherigen Schicht an die nächste Schicht nach vorne weiter.

        :param inputs: Eingabe der vorherigen Schicht
        :return: Ausgabewert
        """
        x = inputs

        for layer in self.hiddenLayers:
            x = layer(x)

        return self.outputLayer(x)