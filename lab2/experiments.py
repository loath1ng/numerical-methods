# Лабораторная работа 2. Эксперименты
# Гусев Роман, J3124
#
# Запуск: python experiments.py   (графики сохраняются в plots/)

import os

import matplotlib.pyplot as plt

from methods import *
from functions import FUNCS, dist, g, c

os.makedirs("plots", exist_ok=True)
A, B = -2.0, 2.0
METHODS = [grid, dichotomy, golden, fibonacci]


def show(res, fstar, xs):
    if res["x"] is None:
        return f"{res['method']:16s} Nf={res['nf']} (теор.)  {res['reason']}"
    ex = dist(res["x"], xs)
    ef = res["fx"] - fstar
    return (f"{res['method']:16s} Nf={res['nf']:6d} L={res['L']:.2e} x={res['x']:.7f} "
            f"Ex={ex:.2e} Ef={ef:.2e} {res['reason']}")


# ------------------------------------------------------------------
def task3():
    print("=== Задание 3: длина интервала, f = (x-0.37)^2, eps = 1e-6 ===")
    f = FUNCS["f3"][0]
    plt.figure(figsize=(11, 4))
    for m, mark in zip([dichotomy, golden, fibonacci], ["o", "s", "^"]):
        res = m(f, A, B, eps=1e-6)
        L = [h[1] - h[0] for h in res["hist"]]
        rk = [L[i + 1] / L[i] for i in range(len(L) - 1)]
        print(res["method"], "итераций:", res["iters"], "Nf:", res["nf"])
        print("   первые r_k:", [round(x, 4) for x in rk[:3]], " последние:", [round(x, 4) for x in rk[-4:]])
        plt.subplot(1, 2, 1)
        plt.semilogy(L, marker=mark, markersize=3, label=res["method"])
        plt.subplot(1, 2, 2)
        plt.plot(rk, marker=mark, markersize=3, label=res["method"])
    plt.subplot(1, 2, 1)
    plt.xlabel("k")
    plt.ylabel("L_k")
    plt.title("Длина интервала")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.subplot(1, 2, 2)
    plt.axhline(T, color="gray", ls="--", lw=1)
    plt.xlabel("k")
    plt.ylabel("r_k = L_(k+1) / L_k")
    plt.title("Коэффициент сокращения")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig("plots/t3_Lk_rk.png", dpi=150)
    plt.close()

    # дихотомия без остановки по точности, разные delta
    plt.figure(figsize=(11, 4))
    for delta in [1e-2, 1e-4, 1e-6]:
        res = dichotomy(f, A, B, delta=delta, max_iter=30)
        L = [h[1] - h[0] for h in res["hist"]]
        rk = [L[i + 1] / L[i] for i in range(len(L) - 1)]
        print(f"дихотомия delta={delta}: L_30={L[-1]:.4e} (2*delta={2 * delta}), r_29={rk[-1]:.4f}")
        plt.subplot(1, 2, 1)
        plt.semilogy(L, marker="o", markersize=3, label=f"δ = {delta}")
        plt.subplot(1, 2, 2)
        plt.plot(rk, marker="o", markersize=3, label=f"δ = {delta}")
    plt.subplot(1, 2, 1)
    plt.xlabel("k")
    plt.ylabel("L_k")
    plt.title("Дихотомия: L_k -> 2δ")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.subplot(1, 2, 2)
    plt.xlabel("k")
    plt.ylabel("r_k")
    plt.title("Дихотомия: r_k -> 1")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig("plots/t3_dichotomy.png", dpi=150)
    plt.close()


# ------------------------------------------------------------------
def task4():
    print("=== Задание 4: f0 = 1 и (x-2)^2, eps = 1e-4 ===")
    for name, f, fstar, xs in [("f0", lambda x: 1.0, 1.0, (A, B)),
                               ("(x-2)^2", lambda x: (x - 2) ** 2, 0.0, (2.0, 2.0))]:
        for m in METHODS:
            print(name, show(m(f, A, B, eps=1e-4), fstar, xs))

    print("=== Задание 4: заданная точность ===")
    for name, (f, fstar, xs) in FUNCS.items():
        for eps in [1e-2, 1e-4, 1e-6]:
            for m in METHODS:
                print(name, eps, show(m(f, A, B, eps=eps), fstar, xs))

    print("=== Задание 4: заданный бюджет ===")
    for name in ["f3", "f6"]:
        f, fstar, xs = FUNCS[name]
        for N in [10, 20, 40]:
            for m in METHODS:
                print(name, N, show(m(f, A, B, N=N), fstar, xs))

    # графики
    f, fstar, xs = FUNCS["f3"]
    epss = [1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8]
    plt.figure(figsize=(6, 4))
    for m, mark in zip(METHODS, ["o", "s", "^", "D"]):
        plt.loglog(epss, [m(f, A, B, eps=e)["nf"] for e in epss], marker=mark, label=m(f, A, B, eps=0.1)["method"])
    plt.axhline(1e5, color="red", ls=":", lw=1)
    plt.gca().invert_xaxis()
    plt.xlabel("ε")
    plt.ylabel("Nf")
    plt.title("Число вычислений от точности (f3)\nу сетки после 1e5 — теоретическое")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig("plots/t4_nf_eps.png", dpi=150)
    plt.close()

    Ns = list(range(6, 61, 2))
    plt.figure(figsize=(11, 4))
    for m, mark in zip(METHODS, ["o", "s", "^", "D"]):
        res = [m(f, A, B, N=N) for N in Ns]
        plt.subplot(1, 2, 1)
        plt.semilogy(Ns, [r["L"] for r in res], marker=mark, markersize=3, label=res[0]["method"])
        plt.subplot(1, 2, 2)
        plt.semilogy(Ns, [max(dist(r["x"], xs), 1e-17) for r in res], marker=mark, markersize=3,
                     label=res[0]["method"])
    plt.subplot(1, 2, 1)
    plt.xlabel("бюджет N")
    plt.ylabel("итоговая длина L")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.subplot(1, 2, 2)
    plt.xlabel("бюджет N")
    plt.ylabel("ошибка Ex")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("plots/t4_budget.png", dpi=150)
    plt.close()


# ------------------------------------------------------------------
def task5():
    print("=== Задание 5: неунимодальная g ===")
    for a, b in [(-2.0, 2.0), (0.5, 2.0)]:
        for m in METHODS:
            res = m(g, a, b, eps=1e-4)
            print(f"[{a}, {b}]", show(res, 0.0, (1.2, 1.2)))
            for k, h in enumerate(res["hist"][1:], 1):
                if not (h[0] <= 1.2 <= h[1]):
                    print(f"     1.2 выброшено на шаге {k}: c={h[2]:.5f} d={h[3]:.5f} "
                          f"g(c)={h[4]:.5f} g(d)={h[5]:.5f} -> [{h[0]:.5f}, {h[1]:.5f}]")
                    break
    res = golden(g, A, B, eps=1e-4)
    print("первые шаги золотого сечения:")
    for h in res["hist"][1:9]:
        print(f"   c={h[2]:.5f} d={h[3]:.5f} g(c)={h[4]:.5f} g(d)={h[5]:.5f} -> [{h[0]:.5f}, {h[1]:.5f}]")

    xs = [-2 + 4 * i / 1000 for i in range(1001)]
    plt.figure(figsize=(6, 4))
    plt.plot(xs, [g(x) for x in xs], label="g(x)")
    plt.axvline(res["x"], color="green", ls="--", label="ответ золотого сечения")
    plt.plot([1.2], [0], "ro", label="глобальный минимум")
    plt.xlabel("x")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.title("g(x) на [-2, 2]")
    plt.tight_layout()
    plt.savefig("plots/t5_g.png", dpi=150)
    plt.close()


# ------------------------------------------------------------------
def task6():
    import mpmath
    mpmath.mp.dps = 50
    print("=== Задание 6: f~ = A f + B, золотое сечение, eps = 1e-6 ===")
    for name, p in [("f3", 2), ("f5", 4)]:
        f, fstar, xs = FUNCS[name]
        base = golden(f, A, B, eps=1e-6)
        for Ak in [1e-12, 1.0, 1e12]:
            for Bk in [0.0, 1e16]:
                ft = lambda x: Ak * f(x) + Bk
                res = golden(ft, A, B, eps=1e-6)
                ex = dist(res["x"], xs)
                ef = f(res["x"]) - fstar                  # по исходной f
                ef_bad = (res["fx"] - Bk) / Ak            # через f~ - так делать нельзя
                diff = None
                for k, (h1, h2) in enumerate(zip(base["hist"][1:], res["hist"][1:]), 1):
                    if (h1[0], h1[1]) != (h2[0], h2[1]):
                        diff = k
                        break
                print(f"{name} A={Ak:g} B={Bk:g}: x={res['x']:.8f} L={res['L']:.2e} Nf={res['nf']} "
                      f"Ex={ex:.2e} Ef(по f)={ef:.2e} Ef(через f~)={ef_bad:.2e} первое расхождение: {diff}")
                if diff:
                    h = res["hist"][diff]
                    cc, dd = h[2], h[3]
                    ec = mpmath.mpf(Ak) * (mpmath.mpf(cc) - mpmath.mpf(c)) ** p
                    ed = mpmath.mpf(Ak) * (mpmath.mpf(dd) - mpmath.mpf(c)) ** p
                    print(f"     шаг {diff}: в double f~(c) = {ft(cc)!r}, f~(d) = {ft(dd)!r};"
                          f" точно f~(c)-B = {mpmath.nstr(ec, 6)}, f~(d)-B = {mpmath.nstr(ed, 6)}")


# ------------------------------------------------------------------
def task7():
    print("=== Задание 7: Брент и золотое сечение ===")
    for name in ["f3", "f4", "f5"]:
        f, fstar, xs = FUNCS[name]
        for eps in [1e-4, 1e-6]:
            r1 = golden(f, A, B, eps=eps)
            r2 = brent(f, A, B, eps)
            print(name, eps, show(r1, fstar, xs))
            print(name, eps, show(r2, fstar, xs), "шаги:", r2["steps"])


if __name__ == "__main__":
    task3()
    task4()
    task5()
    task6()
    task7()
