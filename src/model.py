import keras
from keras import layers

class PendelFNN(keras.Model):
    """
    Einfaches Feedforward-Modell. Grundlage für das KNN und PINN.
    """

    def __init__(self, hidden_layer_count=4, activation_function="tanh", neurons_per_layer=50):
        """
        Initialisierung eines einfachen Feedforward-Netzes

        :param hidden_layer_count: Anzahl an versteckten Schichten
        :param activation_function: Art der Aktivierungsfunktion
        :param neurons_per_layer: Anzahl der Neuronen pro Schicht
        """
        super().__init__()

        # Versteckte Schichten
        self.hiddenLayers = []
        for i in range(hidden_layer_count):
            self.hiddenLayers.append(layers.Dense(neurons_per_layer, activation=activation_function))

        # Ausgabe Schicht
        self.outputLayer = layers.Dense(1)

    def call(self, inputs):
        """
        Implementierung der call-Methode. Reicht die Eingabe an die nächsten Schichten nach vorne weiter.

        :param inputs: Eingabe der vorherigen Schicht
        :return: Ausgabewert
        """
        x = inputs

        for layer in self.hiddenLayers:
            x = layer(x)

        return self.outputLayer(x)