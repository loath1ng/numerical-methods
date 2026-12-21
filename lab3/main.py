# Лабораторная работа 3: статистика и визуализация. Запуск: python3 main.py
import os
import numpy as np
import pandas as pd

from data import make_synthetic, save_synthetic, load_iris_df, FEATURES
from stats import summary_table, ecdf, bootstrap
import plots

pd.set_option("display.width", 120)
pd.set_option("display.precision", 3)
os.makedirs("tables", exist_ok=True)

# ===== 1. Подготовка данных =====
A, B, C = make_synthetic()
save_synthetic(A, B, C)
samples = {"A": A, "B": B, "C": C}

df = load_iris_df()
print("=== 1. Iris ===")
print(df.head())
print("размер:", df.shape)
print(df.dtypes)
print("пропуски:\n", df.isna().sum())
print("по видам:\n", df["species"].value_counts())

# ===== 2. Базовые характеристики =====
print("\n=== 2.1-2.2 Синтетические выборки ===")
t_syn = summary_table(samples)
print(t_syn)
t_syn.to_csv("tables/synthetic.csv")

print("\n=== 2.1-2.2 Признаки Iris ===")
t_iris = summary_table({f: df[f] for f in FEATURES})
print(t_iris)
t_iris.to_csv("tables/iris.csv")

print("\n=== 2.3 petal_length по видам ===")
t_pl = df.groupby("species")["petal_length"].agg(
    n="count", mean="mean", median="median", std="std")
print(t_pl)

print("\n=== 2.4 Вариационный ряд A ===")
a_sorted = np.sort(A)
print("первые 5:", np.round(a_sorted[:5], 3))
print("последние 5:", np.round(a_sorted[-5:], 3))
print("наибольшее std среди A, B, C:", t_syn["std"].idxmax())
print("наибольший IQR среди признаков Iris:", t_iris["IQR"].idxmax())

# ===== 3. Графики =====
edges = plots.hist_abc(samples)
print("\n=== 3.1 общие границы интервалов:", round(edges[0], 3),
      "...", round(edges[-1], 3), ", ширина", round(edges[1] - edges[0], 3))
plots.hist_c_bins(C)
plots.bar_species(df)
plots.box_petal(df)

# IQR petal_length по видам - для сравнения с высотой ящиков
print("\n=== 3.4 IQR petal_length по видам ===")
for s, part in df.groupby("species")["petal_length"]:
    q25, q75 = np.quantile(part, [0.25, 0.75])
    print(f"{s}: Q25={q25:.3f}, Q75={q75:.3f}, IQR={q75 - q25:.3f}")

plots.scatter(df, "petal_length", "petal_width", "scatter_petal")

corr = df[FEATURES].corr()                    # Пирсон, только 4 признака
print("\n=== 3.6 Корреляции ===")
print(corr.round(2))
plots.corr_heatmap(corr)

# 3.7 пара разных признаков с наибольшим |r|
best, best_r = None, 0
for i in range(4):
    for j in range(i + 1, 4):
        r = corr.iloc[i, j]
        if abs(r) > abs(best_r):
            best, best_r = (FEATURES[i], FEATURES[j]), r
print("\n=== 3.7 наибольший |r|:", best, round(best_r, 3))
if best != ("petal_length", "petal_width"):
    plots.scatter(df, best[0], best[1], "scatter_best")

plots.ecdf_abc(samples)
plots.ecdf_petal(df)
print("\n=== 3.8(c) доля растений с petal_length <= 4 см ===")
for s, part in df.groupby("species")["petal_length"]:
    k = (part <= 4).sum()
    print(f"{s}: {k} из {len(part)} = {k / len(part):.2f}")
print("\n=== 3.8(d) медианы и значение ЭФР в них ===")
for name, x in list(samples.items()) + [
        (s, p.values) for s, p in df.groupby("species")["petal_length"]]:
    m = np.median(x)
    print(f"{name}: медиана={m:.3f}, F(медиана)={np.mean(x <= m):.3f}, "
          f"доля строго меньше={np.mean(x < m):.3f}")

# ===== 5. Бутстреп =====
SPECIES = "versicolor"
x = df.loc[df["species"] == SPECIES, "petal_length"].values
mean0, median0 = x.mean(), np.median(x)
print(f"\n=== 5. Бутстреп, вид {SPECIES}, n = {len(x)} ===")
print(f"исходные: среднее = {mean0:.3f}, медиана = {median0:.3f}")
boot = bootstrap(x, n_boot=1000, seed=67)
boot.to_csv("tables/bootstrap.csv", index=False)
print(boot.describe().round(3))
# округляем до 0.01 см: данные даны с точностью 0.1, а у float бывают
# хвосты вида 4.199999..., из-за которых одно значение считается дважды
med = boot["median"].round(2)
print("число разных значений: средних", boot["mean"].nunique(),
      ", медиан", med.nunique())
print("частоты медиан:\n", med.value_counts().sort_index())
plots.boot_hist(boot, mean0, median0,
                f"Бутстреп (1000 выборок), petal_length вида {SPECIES}")
