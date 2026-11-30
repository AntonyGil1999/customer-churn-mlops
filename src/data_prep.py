"""Prétraitement commun du dataset Telco Customer Churn.

Ce module est partagé par les deux membres du binôme : il garantit le même
nettoyage, le même encodage et le même découpage train / validation / test
pour l'optimisation de la Random Forest et de la Logistic Regression.

Utilisation dans un script d'optimisation :

    from data_prep import get_datasets
    X_train, X_val, X_test, y_train, y_val, y_test = get_datasets()

Pour l'évaluation finale (section 6 du TP : réentraînement sur train + validation) :

    from data_prep import get_final_datasets
    X_train_full, X_test, y_train_full, y_test = get_final_datasets()
"""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"

TARGET = "Churn"
RANDOM_STATE = 42
TEST_SIZE = 0.20  # 20 % du dataset pour le test final
VAL_SIZE = 0.20   # 20 % du dataset pour la validation (utilisée par Optuna)

# Variables numériques continues à normaliser.
# SeniorCitizen est déjà binaire (0/1) : on ne la normalise pas.
NUMERIC_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]


def load_data(path=DATA_PATH):
    """Charge le CSV brut."""
    return pd.read_csv(path)


def clean_data(df):
    """Nettoie les données et encode les variables.

    - supprime l'identifiant client (aucune information prédictive) ;
    - convertit TotalCharges en nombre : 11 lignes contiennent un espace vide,
      ce sont des clients avec tenure = 0 (pas encore facturés), on met donc 0 ;
    - encode la cible Churn : Yes -> 1, No -> 0 ;
    - encode les variables catégorielles en one-hot (drop_first pour éviter
      la colinéarité parfaite, utile pour la Logistic Regression).
    """
    df = df.copy()
    df = df.drop(columns=["customerID"])

    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)

    df[TARGET] = df[TARGET].map({"Yes": 1, "No": 0}).astype(int)

    categorical_cols = df.select_dtypes(include=["object", "string"]).columns.tolist()
    df = pd.get_dummies(df, columns=categorical_cols, drop_first=True, dtype=int)

    return df


def split_data(df):
    """Découpage stratifié 60 / 20 / 20 en train / validation / test."""
    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    # VAL_SIZE est exprimé par rapport au dataset complet
    val_ratio = VAL_SIZE / (1 - TEST_SIZE)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_ratio, stratify=y_temp, random_state=RANDOM_STATE
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def scale(X_fit, *others):
    """Normalise les variables numériques.

    Le StandardScaler est ajusté uniquement sur X_fit puis appliqué aux autres
    ensembles, pour éviter toute fuite d'information depuis la validation ou le test.
    """
    scaler = StandardScaler()
    X_fit = X_fit.copy()
    X_fit[NUMERIC_COLS] = scaler.fit_transform(X_fit[NUMERIC_COLS])

    scaled = []
    for X in others:
        X = X.copy()
        X[NUMERIC_COLS] = scaler.transform(X[NUMERIC_COLS])
        scaled.append(X)
    return (X_fit, *scaled)


def get_datasets(path=DATA_PATH):
    """Ensembles pour l'optimisation Optuna (scaler ajusté sur train)."""
    df = clean_data(load_data(path))
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)
    X_train, X_val, X_test = scale(X_train, X_val, X_test)
    return X_train, X_val, X_test, y_train, y_val, y_test


def get_final_datasets(path=DATA_PATH):
    """Ensembles pour l'évaluation finale : train + validation fusionnés, test inchangé.

    Le test est exactement le même que dans get_datasets() (même découpage),
    il n'a jamais été vu pendant l'optimisation.
    """
    df = clean_data(load_data(path))
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)
    X_train_full = pd.concat([X_train, X_val])
    y_train_full = pd.concat([y_train, y_val])
    X_train_full, X_test = scale(X_train_full, X_test)
    return X_train_full, X_test, y_train_full, y_test


if __name__ == "__main__":
    X_train, X_val, X_test, y_train, y_val, y_test = get_datasets()
    print(f"Features : {X_train.shape[1]}")
    for name, X, y in [("train", X_train, y_train), ("val", X_val, y_val), ("test", X_test, y_test)]:
        print(f"{name:5s} : {X.shape[0]:5d} lignes, taux de churn = {y.mean():.3f}")
