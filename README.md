# Star Type Classification

Classifying stars into six types from their physical measurements, using a random forest and a Kaggle dataset of 240 stars.

## Dataset
[Star Type Classification](https://www.kaggle.com/datasets/brsdincer/star-type-classification/data)

| Column | Meaning |
|---|---|
| Temperature | Surface temperature (K) |
| L | Luminosity relative to the Sun |
| R | Radius relative to the Sun |
| A_M | Absolute magnitude |
| Color | Observed colour |
| Spectral_Class | Spectral class (O, B, A, F, G, K, M) |
| Type | Star type (0–5), the target |

The model currently uses only Temperature and R.

## Results
- About 95% accuracy under repeated 5-fold cross-validation.
- On a single test split, 3 of 80 stars were misclassified, mostly Brown Dwarfs predicted as Red Dwarfs.

## Findings
- Radius alone scores about the same as radius plus temperature.
- Temperature is a weaker feature because stars of very different sizes can have similar temperatures.
- Red and Brown Dwarfs overlap in both temperature and radius, which causes confusion between them.

## Limitations
The dataset is small and clean, so the model may struggle with larger, messier data.

## How to run
Put `Stars.csv` in the same folder as the script, then:

    pip install pandas numpy seaborn matplotlib scikit-learn
    python SimulationSandBox.py

## Next steps
- Compare other classification models.
- Add more visualisations, including a Hertzsprung-Russell diagram.
