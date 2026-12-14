# Parkinson's disease from voice: random split vs split by person

How much does a careless train/test split inflate results in medical machine learning? This project measures it on the public UCI Parkinsons voice dataset.

Each person in the dataset gave about six recordings. With a random split, recordings of the same person land in both training and test data, and the model can learn to recognise voices instead of the disease. Splitting by person removes that leak.

![Balanced accuracy with a random split and a split by person](figures/parkinson_1_split_comparison.png)

## Results

Balanced accuracy, mean of 10 repeated 5-fold cross-validations:

| Model | Random split | Split by person | Difference |
| --- | --- | --- | --- |
| k-nearest neighbours (k = 1) | 93.0% | 63.1% | −29.9 points |
| Random forest | 85.3% | 63.5% | −21.8 points |
| Logistic regression | 77.5% | 68.1% | −9.4 points |
| SVM (RBF) | 75.2% | 64.8% | −10.4 points |

- For 157 of 195 recordings (81%), the closest other recording (Euclidean distance on standardised features) comes from the same person.
- 147 of 195 recordings come from people with Parkinson's, so plain accuracy is misleading. Always predicting "Parkinson's" gives 75% accuracy but 50% balanced accuracy.
- The recording names contain 32 distinct subject codes, while the dataset description mentions 31 people. Recordings are grouped by the codes as they appear.

![Recordings of each person cluster together](figures/parkinson_2_recordings_per_person.png)

## Run it

1. Download `parkinsons.data` from the [UCI dataset page](https://archive.ics.uci.edu/dataset/174/parkinsons) and put it in this folder.
2. Install the dependencies and run the script:

```bash
pip install -r requirements.txt
python parkinson_split.py
```

## Data

UCI Parkinsons dataset, created by Max Little et al. 195 sustained-vowel recordings, 22 voice measures, CC BY 4.0. The data file is not included in this repository.

## Limitations

This is not a diagnostic tool. The dataset is small (31 people, one study), and the voice measures were computed in advance. The point of the project is the evaluation method, not the classifier.

## Next steps

- [ ] Leave-one-subject-out evaluation and per-person (majority vote) scores
- [ ] Feature extraction from raw audio with Praat / parselmouth
- [ ] Unit tests for the subject-id parsing and the split
- [ ] A Colab notebook version

## Licence

Code under the MIT licence. See [LICENSE](LICENSE).
