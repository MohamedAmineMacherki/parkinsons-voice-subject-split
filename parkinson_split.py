# Parkinson's voice dataset: random split vs split by person
# Data: parkinsons.data from https://archive.ics.uci.edu/dataset/174/parkinsons
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold, cross_val_predict
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

df = pd.read_csv("parkinsons.data")
X = df.drop(columns=["name", "status"]).values
y = df["status"].values                                  # 1 = Parkinson's, 0 = healthy
person = df["name"].str.rsplit("_", n=1).str[0].values   # "phon_R01_S01_1" -> "phon_R01_S01"

models = {
    "k-nearest neighbours": lambda s: make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=1)),
    "Random forest":        lambda s: RandomForestClassifier(n_estimators=200, random_state=s),
    "Logistic regression":  lambda s: make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
    "SVM":                  lambda s: make_pipeline(StandardScaler(), SVC()),
}

for name, make in models.items():
    random_split, person_split = [], []
    for seed in range(10):
        cv = StratifiedKFold(5, shuffle=True, random_state=seed)
        p = cross_val_predict(make(seed), X, y, cv=cv)
        random_split.append(balanced_accuracy_score(y, p))
        cv = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
        p = cross_val_predict(make(seed), X, y, groups=person, cv=cv)
        person_split.append(balanced_accuracy_score(y, p))
    print(f"{name:22s} random split {np.mean(random_split):.1%}   split by person {np.mean(person_split):.1%}")
