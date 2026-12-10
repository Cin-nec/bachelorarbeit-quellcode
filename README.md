# Digitaler Anhang der Bachelorarbeit
Dies ist der Quelltext der Bachelorarbeit von Maurice Rösler. Hier werden die Architektur und verwendeten Bibliotheken beschrieben.

## Code-Architektur
`train.py`: Diese Datei bildet den Einstiegspunkt und startet beim Ausführen die Testszenarien. Über das Auskommentieren können die jeweils gewünschten Testszenarien gestartet werden.

`data`:
- `data_szen_four.txt`: Enthält die Trainingsergebnisse aus Szenario 4.
- `data_szen_one.txt`: Enthält die Trainingsergebnisse aus Szenario 1.
- `data_szen_three.txt`: Enthält die Trainingsergebnisse aus Szenario 3.
- `data_szen_two.txt`: Enthält die Trainingsergebnisse aus Szenario 2.

`src`:
  - `data_generation.py`: Implementiert die Datengenerierung aus dem ungedämpften, nichtlinearen Fadenpendel. Über die Methode generate_pendel_data können die Daten erzeugt werden. Über die Methode add_gauss_rauschen kann ein Rauschen hinzugefügt werden.
  - `data_visualization.py`: Enthält die gesamte Generierung der MatPlot-Diagramme. Diese werden nach dem Generieren angezeigt und im Downloads-Verzeichnis gespeichert.
  - `model.py`: In dieser Datei befindet sich die Klasse PendelFNN. Sie enthält die Implementierung des Feedforward-Netzwerkes.
  - `trainer.py`: In dieser Datei liegt die Klasse Trainer. Sie enthält die zusammengesetzte Verlustfunktion des PINN. Hier ist auch der Sonderfall von null Trainingspunkten implementiert. 
  - `szenarios`:
    - `basisfall_szenario.py`: Implementiert in der Klasse BasisfallSzenario das Szenario 1: Basisfall. Über die Methode solve_basisfall kann das Szenario ausgeführt werden.
    - `data_reduction_szenario.py`: Implementiert in der Klasse DataReductionSzenario das Szenario 3: Datenknappheit. Über die Methode solve_data_reduction kann das Szenario ausgeführt werden. Der Sonderfall von null Trainingspunkten muss separat über die Methode solve_with_zero_data behandelt werden.
    - `rausch_szenario.py`: Implementiert in der Klasse RauschSzenario das Szenario 2: Rauschintensität. Über die Methode solve_rausch_einfluss kann das Szenario ausgeführt werden.
    - `szenario_creator.py`: Enthält die Basisklasse von der alle Szenarien erben. Fasst die wiederverwendbaren Methoden und Attribute zentral zusammen.
    - `trainingsaufwand_szenario.py`: Implementiert in der Klasse TrainingsmessungSzenario das Szenario 4: Trainingsaufwand. Die Zeitmessung für das FNN kann über die Methode solve_trainingstime_feedforward und für das PINN über solve_trainingstime_pinn aufgerufen werden.
    - `datenklassen`:
      - `mittelwert_ergebnis.py`: Enthält die Klasse MittelwertErgebnis. Diese ist eine Datenstruktur für die anderen Szenarien und speichert Mittelwert und Standardabweichung.

Die Ergebnisse können aufgrund der zufälligen Initialisierungen der Netze leicht von den Ergebnissen aus der Arbeit abweichen. Die verwendeten Ergebnisse wurden daher im data-Verzeichnis gespeichert.

## Bibliotheken und Hardware
Das verwendete Betriebssystem ist Windows 11. Die CPU ist die Intel(R) Core(TM) i5-9300H und der Arbeitsspeicher hat eine Größe von 8 GB. Das Training der neuronalen Netze findet auf der CPU statt.
Als Python-Version kommt Python 3.14 zum Einsatz. Die wichtigsten Software-Bibliotheken sind TensorFlow in Version 2.22.0rc0, SciPy in Version 1.18.1 und NumPy in Version 2.5.3. Für die graphischen Darstellungen wurde die Bibliothek Matplotlib herangezogen. 
