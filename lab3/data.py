# Подготовка данных: синтетические выборки A, B, C и датасет Iris
import os
import numpy as np
import pandas as pd
from sklearn.datasets import load_iris

SEED = 67


def make_synthetic(seed=SEED):
    rng = np.random.default_rng(seed)
    A = rng.normal(0, 1, 1000)               # N(0, 1)
    B = rng.uniform(-3, 3, 1000)             # равномерное на [-3, 3]
    C = np.concatenate([rng.normal(-2, 0.5, 500),
                        rng.normal(2, 0.5, 500)])
    rng.shuffle(C)                           # перемешиваем две группы
    return A, B, C


def save_synthetic(A, B, C, folder="data"):
    os.makedirs(folder, exist_ok=True)
    for name, x in [("A", A), ("B", B), ("C", C)]:
        np.savetxt(f"{folder}/{name}.csv", x, fmt="%.6f")


def load_iris_df():
    iris = load_iris(as_frame=True)
    df = iris.frame.copy()
    df.columns = ["sepal_length", "sepal_width", "petal_length",
                  "petal_width", "species"]
    # номера классов 0, 1, 2 заменяем на названия видов
    df["species"] = df["species"].map(lambda k: iris.target_names[k])
    return df


FEATURES = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
