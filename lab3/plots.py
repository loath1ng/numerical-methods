# Графики: Matplotlib -> PNG в plots/, Plotly -> HTML в html/
import os
import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from stats import ecdf

os.makedirs("plots", exist_ok=True)
os.makedirs("html", exist_ok=True)

COLORS = {"setosa": "tab:blue", "versicolor": "tab:orange",
          "virginica": "tab:green"}


def save_html(fig, name):
    # include_plotlyjs=True - библиотека встраивается в файл,
    # поэтому HTML открывается без интернета
    fig.write_html(f"html/{name}.html", include_plotlyjs=True)


# ---------- 3.1 Гистограммы A, B, C (обе библиотеки) ----------
def hist_abc(samples):
    all_x = np.concatenate(list(samples.values()))
    edges = np.linspace(all_x.min(), all_x.max(), 21)   # 20 общих интервалов

    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for ax, (name, x) in zip(axes, samples.items()):
        ax.hist(x, bins=edges, color="lightsteelblue", edgecolor="black")
        ax.axvline(x.mean(), color="red", label=f"среднее = {x.mean():.2f}")
        ax.axvline(np.median(x), color="green", linestyle="--",
                   label=f"медиана = {np.median(x):.2f}")
        ax.set_title(f"Выборка {name}")
        ax.set_xlabel("значение, усл. ед.")
        ax.legend(fontsize=8, loc="upper left")
    axes[0].set_ylim(0, 190)                  # место сверху под легенду
    axes[0].set_ylabel("число наблюдений")
    fig.suptitle("Гистограммы выборок A, B, C (20 общих интервалов)")
    fig.tight_layout()
    fig.savefig("plots/hist_abc.png", dpi=150)
    plt.close(fig)

    # то же в Plotly
    fig = make_subplots(rows=1, cols=3, shared_yaxes=True,
                        subplot_titles=[f"Выборка {n}" for n in samples])
    size = edges[1] - edges[0]
    for i, (name, x) in enumerate(samples.items(), start=1):
        fig.add_trace(go.Histogram(x=x, xbins=dict(start=edges[0],
                                                   end=edges[-1], size=size),
                                   name=name, marker_color="lightsteelblue",
                                   marker_line=dict(color="black", width=1)),
                      row=1, col=i)
        fig.add_vline(x=x.mean(), line_color="red", row=1, col=i)
        fig.add_vline(x=np.median(x), line_color="green", line_dash="dash",
                      row=1, col=i)
        fig.update_xaxes(title_text="значение, усл. ед.", row=1, col=i)
    fig.update_yaxes(title_text="число наблюдений", row=1, col=1)
    fig.update_layout(title="Гистограммы выборок A, B, C "
                            "(красная линия - среднее, зелёная - медиана)",
                      showlegend=False)
    save_html(fig, "hist_abc")
    return edges


# ---------- 3.2 Выборка C при 5, 15, 40 интервалах ----------
def hist_c_bins(C):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, k in zip(axes, [5, 15, 40]):
        edges = np.linspace(C.min(), C.max(), k + 1)
        ax.hist(C, bins=edges, color="lightsteelblue", edgecolor="black")
        ax.set_title(f"{k} интервалов")
        ax.set_xlabel("значение, усл. ед.")
    axes[0].set_ylabel("число наблюдений")
    fig.suptitle("Выборка C при разном числе интервалов")
    fig.tight_layout()
    fig.savefig("plots/hist_c_bins.png", dpi=150)
    plt.close(fig)


# ---------- 3.3 Столбчатая диаграмма видов ----------
def bar_species(df):
    counts = df["species"].value_counts().sort_index()
    n = counts.sum()
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(counts.index, counts.values,
                  color=[COLORS[s] for s in counts.index])
    for b, c in zip(bars, counts.values):
        ax.text(b.get_x() + b.get_width() / 2, c + 1,
                f"{c} ({c / n:.1%})", ha="center")
    ax.set_ylim(0, counts.max() * 1.2)
    ax.set_xlabel("вид ириса")
    ax.set_ylabel("число растений")
    ax.set_title("Количество растений каждого вида в Iris")
    fig.tight_layout()
    fig.savefig("plots/bar_species.png", dpi=150)
    plt.close(fig)


# ---------- 3.4 Ящик с усами ----------
def box_petal(df):
    species = sorted(df["species"].unique())
    data = [df.loc[df["species"] == s, "petal_length"] for s in species]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.boxplot(data, whis=1.5)                # усы: 1.5 IQR (правило Тьюки)
    ax.set_xticks([1, 2, 3], species)
    ax.set_xlabel("вид ириса")
    ax.set_ylabel("длина лепестка, см")
    ax.set_title("Длина лепестка (petal_length) по видам")
    fig.tight_layout()
    fig.savefig("plots/box_petal.png", dpi=150)
    plt.close(fig)


# ---------- 3.5 / 3.7 Диаграмма рассеяния (обе библиотеки) ----------
def scatter(df, fx, fy, fname):
    fig, ax = plt.subplots(figsize=(7, 5))
    for s in sorted(df["species"].unique()):
        part = df[df["species"] == s]
        ax.scatter(part[fx], part[fy], label=s, color=COLORS[s],
                   alpha=0.7, edgecolor="black", linewidth=0.3)
    ax.set_xlabel(f"{fx}, см")
    ax.set_ylabel(f"{fy}, см")
    ax.set_title(f"Диаграмма рассеяния {fx} и {fy}")
    ax.legend(title="вид")
    fig.tight_layout()
    fig.savefig(f"plots/{fname}.png", dpi=150)
    plt.close(fig)

    fig = go.Figure()
    for s in sorted(df["species"].unique()):
        part = df[df["species"] == s]
        fig.add_trace(go.Scatter(x=part[fx], y=part[fy], mode="markers",
                                 name=s, marker=dict(color=COLORS[s][4:])))
    fig.update_layout(title=f"Диаграмма рассеяния {fx} и {fy}",
                      xaxis_title=f"{fx}, см", yaxis_title=f"{fy}, см",
                      legend_title="вид")
    save_html(fig, fname)


# ---------- 3.6 Корреляционная матрица (обе библиотеки) ----------
def corr_heatmap(corr):
    names = list(corr.columns)
    fig = go.Figure(go.Heatmap(z=corr.values, x=names, y=names,
                               zmin=-1, zmax=1, colorscale="RdBu_r",
                               text=np.round(corr.values, 2),
                               texttemplate="%{text:.2f}"))
    fig.update_layout(title="Корреляции Пирсона признаков Iris",
                      yaxis_autorange="reversed")
    save_html(fig, "corr_heatmap")

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    for i in range(len(names)):
        for j in range(len(names)):
            r = corr.values[i, j]
            ax.text(j, i, f"{r:.2f}", ha="center", va="center",
                    color="white" if abs(r) > 0.6 else "black")
    ax.set_xticks(range(len(names)), names, rotation=30)
    ax.set_yticks(range(len(names)), names)
    fig.colorbar(im, ax=ax, label="коэффициент корреляции")
    ax.set_title("Корреляции Пирсона признаков Iris")
    fig.tight_layout()
    fig.savefig("plots/corr_heatmap.png", dpi=150)
    plt.close(fig)


# ---------- 3.8 Эмпирические функции распределения ----------
def ecdf_abc(samples):
    fig, ax = plt.subplots(figsize=(8, 5))
    for (name, x), col in zip(samples.items(),
                              ["tab:blue", "tab:orange", "tab:green"]):
        xs, ys = ecdf(x)
        # добавляем точку (x_min, 0), чтобы был виден первый скачок с нуля
        ax.step(np.r_[xs[0], xs], np.r_[0, ys], where="post", label=name,
                color=col)
        m = np.median(x)
        ax.plot(m, 0.5, "o", color=col)       # медиана на уровне 0.5
    ax.axhline(0.5, color="gray", linestyle=":", label="уровень 0.5")
    ax.set_xlabel("значение, усл. ед.")
    ax.set_ylabel("накопленная доля наблюдений")
    ax.set_ylim(0, 1.02)
    ax.set_title("Эмпирические функции распределения A, B, C "
                 "(точки - медианы)")
    ax.legend()
    fig.tight_layout()
    fig.savefig("plots/ecdf_abc.png", dpi=150)
    plt.close(fig)


def ecdf_petal(df):
    fig, ax = plt.subplots(figsize=(8, 5))
    for s in sorted(df["species"].unique()):
        x = df.loc[df["species"] == s, "petal_length"].values
        xs, ys = ecdf(x)                      # доля внутри своего вида
        ax.step(np.r_[xs[0], xs], np.r_[0, ys], where="post", label=s,
                color=COLORS[s])
        ax.plot(np.median(x), 0.5, "o", color=COLORS[s])
    ax.axhline(0.5, color="gray", linestyle=":", label="уровень 0.5")
    ax.axvline(4, color="black", linestyle="--", label="4 см")
    ax.set_xlabel("длина лепестка, см")
    ax.set_ylabel("накопленная доля растений вида")
    ax.set_ylim(0, 1.02)
    ax.set_title("ЭФР petal_length по видам (точки - медианы)")
    ax.legend()
    fig.tight_layout()
    fig.savefig("plots/ecdf_petal.png", dpi=150)
    plt.close(fig)


# ---------- 5 Бутстреп ----------
def boot_hist(boot, mean0, median0, title):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, col, v, label in [(axes[0], "mean", mean0, "средние"),
                              (axes[1], "median", median0, "медианы")]:
        lo = min(boot["mean"].min(), boot["median"].min())
        hi = max(boot["mean"].max(), boot["median"].max())
        edges = np.linspace(lo, hi, 31)       # одинаковые интервалы
        ax.hist(boot[col], bins=edges, color="lightsteelblue",
                edgecolor="black")
        ax.axvline(v, color="red", label=f"исходная = {v:.3f}")
        ax.set_title(f"Бутстреп-{label}")
        ax.set_xlabel("длина лепестка, см")
        ax.legend()
    axes[0].set_ylabel("число бутстреп-выборок")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig("plots/bootstrap.png", dpi=150)
    plt.close(fig)
