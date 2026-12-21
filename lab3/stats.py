# Числовые характеристики выборок
import numpy as np
import pandas as pd


def describe(x):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]                      # только доступные наблюдения
    q25 = np.quantile(x, 0.25)
    q75 = np.quantile(x, 0.75)
    return {
        "n": len(x),
        "min": x.min(),
        "max": x.max(),
        "mean": x.mean(),
        "median": np.median(x),
        "std": x.std(ddof=1),                # выборочное, делим на n-1
        "Q25": q25,
        "Q75": q75,
        "R": x.max() - x.min(),
        "IQR": q75 - q25,
    }


def summary_table(samples):
    # samples: словарь {имя: массив}; строки таблицы - выборки
    return pd.DataFrame({name: describe(x) for name, x in samples.items()}).T


def ecdf(x):
    # эмпирическая функция распределения: точки скачков и высоты ступенек
    xs = np.sort(x)
    ys = np.arange(1, len(xs) + 1) / len(xs)
    return xs, ys


def bootstrap(x, n_boot=1000, seed=67):
    rng = np.random.default_rng(seed)
    x = np.asarray(x)
    n = len(x)
    means, medians = [], []
    for _ in range(n_boot):
        s = rng.choice(x, size=n, replace=True)   # выбор с возвращением
        means.append(s.mean())
        medians.append(np.median(s))
    return pd.DataFrame({"mean": means, "median": medians})
