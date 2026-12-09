# Лабораторная работа 1. Эксперименты
# Гусев Роман, J3124
#
# Запуск: python experiments.py
# Графики сохраняются в папку plots/

import os
import random
import time
import timeit

import matplotlib.pyplot as plt

from models import *

os.makedirs("plots", exist_ok=True)


def measure(f, a, b, c):
    # время одного вызова: несколько повторов, берём минимум
    t = time.perf_counter()
    f(a, b, c)
    t = time.perf_counter() - t
    if t > 2:
        return t
    number = max(1, int(0.2 / max(t, 1e-6)))
    return min(timeit.repeat(lambda: f(a, b, c), number=number, repeat=5)) / number


def slope(xs, ys):
    # наклон прямой в log-log по первой и последней точке
    import math
    return math.log10(ys[-1] / ys[0]) / math.log10(xs[-1] / xs[0])


# ------------------------------------------------------------------
def check_table():
    print("=== Проверочная таблица ===")
    table = [(2, 7, 4, 2), (2, 7, 3, 0), (3, 11, 1, 1), (0, 7, 0, 1), (0, 7, 1, 1)]
    for a, b, c, expected in table:
        res = (count_naive(a, b, c), count_fastpow(a, b, c), count_iter(a, b, c))
        powers = [pow(a, y, b) for y in range(b)]
        print(f"a={a} b={b} c={c}: ожидается {expected}, получено {res}, степени {powers}")

    # случайная проверка совпадения трёх реализаций
    random.seed(1)
    ok = 0
    for _ in range(1000):
        b = random.randint(2, 60)
        a, c = random.randrange(b), random.randrange(b)
        if count_naive(a, b, c) == count_fastpow(a, b, c) == count_iter(a, b, c):
            ok += 1
    print(f"случайные точки: совпало {ok} из 1000")


# ------------------------------------------------------------------
def timing_full():
    print("=== Время, полный диапазон (a=2, c=1) ===")
    bs = [100, 300, 1000, 3000, 10000]
    funcs = {"naive": count_naive, "fastpow": count_fastpow, "iter": count_iter}
    times = {name: [] for name in funcs}
    for b in bs:
        for name, f in funcs.items():
            times[name].append(measure(f, 2, b, 1))
        print(b, "  ".join(f"{name}={times[name][-1]:.6f}" for name in funcs))

    for name in funcs:
        print(f"наклон {name}: {slope(bs, times[name]):.2f}")
    print(f"naive / iter при b=1e4: {times['naive'][-1] / times['iter'][-1]:.0f} раз")
    print(f"прогноз naive для b=1e5: {times['naive'][-1] * 100:.0f} с")

    plt.figure(figsize=(6, 4))
    for name, m in zip(funcs, ["o", "s", "^"]):
        plt.loglog(bs, times[name], marker=m, label=f"{name} (наклон {slope(bs, times[name]):.2f})")
    plt.xlabel("b")
    plt.ylabel("время, с")
    plt.title("Полный диапазон, a = 2, c = 1")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig("plots/timing_full.png", dpi=150)
    plt.close()


# ------------------------------------------------------------------
def sensitivity():
    print("=== Задание 7.2.1: N(a,b,c) для всех c ===")
    jumps = 0
    for b in [7, 11, 13, 17]:
        for a in [2, 3, 5]:
            row = [count_iter(a, b, c) for c in range(b)]
            print(f"a={a} b={b}: {row}")
            jumps += sum(1 for c in range(b) if row[c] != row[(c + 1) % b])
    print("случаев, где c -> c+1 меняет N:", jumps, "из", 3 * (7 + 11 + 13 + 17))

    print("=== Задание 7.2.2: при скольких c меняется N ===")
    for b in [7, 11, 13, 17]:
        for a in [2, 3, 5]:
            counts = {}
            for c in range(b):
                n0 = count_iter(a, b, c)
                for name, q in neighbors(a, b, c):
                    if count_iter(*q) != n0:
                        counts[name] = counts.get(name, 0) + 1
            print(f"a={a} b={b}:", {k: counts.get(k, 0) for k in ["c+1", "c-1", "a+1", "a-1", "b+1", "b-1"]})

    print("=== Задание 7.2.3: kappa в 10 точках ===")
    points = [(2, 7, 4), (2, 7, 3), (3, 11, 1), (2, 13, 1), (5, 13, 8),
              (3, 17, 1), (2, 17, 3), (2, 17, 2), (0, 7, 0), (6, 7, 1)]
    for p in points:
        k, Np, rows = kappa(count_iter, *p)
        print(p, "N =", Np, "kappa =", round(k, 3), [(r[0], r[2], None if r[3] is None else round(r[3], 2)) for r in rows])

    print("=== Задание 7.2.4: N = 0, а у соседа N > 0 ===")
    for p in [(2, 7, 3), (2, 7, 0), (3, 7, 0), (5, 11, 2)]:
        k, Np, rows = kappa(count_iter, *p)
        for name, q, Nq, s in rows:
            if Nq > 0:
                print(p, name, q, "N' =", Nq, "S_строгая = inf", "S_рег =", round(s, 3))


# ------------------------------------------------------------------
def study_b50():
    print("=== Задание 7.2.5: все точки b <= 50 ===")
    total = zero = ge2 = 0
    best = (0, None)
    stable = []
    hist = {}
    frac = []
    for b in range(2, 51):
        changed = 0
        for a in range(b):
            for c in range(b):
                k, n, rows = kappa(count_iter, a, b, c)
                total += 1
                zero += n == 0
                ge2 += n >= 2
                hist[n] = hist.get(n, 0) + 1
                if k > best[0]:
                    best = (k, (a, b, c))
                if all(r[2] == n for r in rows):
                    stable.append((a, b, c))
                else:
                    changed += 1
        frac.append(changed / b ** 2)
    print("всего точек:", total)
    print("N = 0:", zero, f"({zero / total:.1%})", " N >= 2:", ge2, f"({ge2 / total:.1%})")
    print("максимальная kappa:", best)
    print("устойчивых точек:", len(stable), "например", [s for s in stable if s[1] > 10][:5])

    plt.figure(figsize=(6, 3.5))
    xs = sorted(hist)
    plt.bar(xs, [hist[x] for x in xs])
    plt.yscale("log")
    plt.xlabel("N")
    plt.ylabel("число точек")
    plt.title("Гистограмма N, b <= 50")
    plt.tight_layout()
    plt.savefig("plots/hist_N.png", dpi=150)
    plt.close()

    plt.figure(figsize=(6, 3.5))
    plt.plot(range(2, 51), frac, marker="o", markersize=3)
    plt.ylim(0, 1.05)
    plt.xlabel("b")
    plt.ylabel("доля точек с ΔN ≠ 0")
    plt.title("Доля точек, где хотя бы одно возмущение меняет N")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("plots/frac_changed.png", dpi=150)
    plt.close()


# ------------------------------------------------------------------
def sparse():
    print("=== 8.3.1: проверка разреженных реализаций ===")
    random.seed(2)
    for b in [10, 100, 499, 500, 1000, 10000, 100000]:
        ys = sparse_set(b)
        y0 = ys[len(ys) // 3]
        for a, c in [(2 % b, 1), (3, pow(3, y0, b)), (random.randrange(b), random.randrange(b))]:
            r = (count_sp_naive(a, b, c), count_sp_fastpow(a, b, c), count_sp_iter(a, b, c))
            print(f"b={b} a={a} c={c}: {r}", "OK" if len(set(r)) == 1 else "ОШИБКА")

    print("=== 8.3.2: время разреженной модели (a=2, c=1) ===")
    funcs = {"naive": count_sp_naive, "fastpow": count_sp_fastpow, "iter": count_sp_iter}
    bs = [10 ** 3, 10 ** 5, 10 ** 7, 10 ** 9, 10 ** 12, 10 ** 15]
    res = {name: {} for name in funcs}
    for name, f in funcs.items():
        last = None
        for b in bs:
            # время naive и iter растёт пропорционально b -> оцениваем по прошлому замеру
            if last is not None and name != "fastpow":
                estimate = last[1] * b / last[0]
                if estimate > 60:
                    res[name][b] = f"не выполнять (~{estimate:.0f} с)"
                    print(name, b, res[name][b])
                    continue
            t = measure(f, 2, b, 1)
            last = (b, t)
            res[name][b] = f"{t:.4f} с" if t <= 60 else f"{t:.0f} с > 60 с"
            print(name, b, res[name][b])

    print("=== 8.3.3: kappa разреженной модели ===")
    for b in [10 ** 6, 10 ** 9, 10 ** 12]:
        y0 = sparse_set(b)[137]
        for a, c in [(2, 1), (3, 1), (7, pow(7, y0, b))]:
            k, Np, rows = kappa(count_sp_fastpow, a, b, c)
            print(f"b={b:.0e} a={a} c={c}: N={Np} kappa={k:.3g}",
                  [(r[0], r[2], f"{r[3]:.3g}") for r in rows])

    print("=== 8.3.4: c = 1, b = 1e12 ===")
    b = 10 ** 12
    print("первые элементы Y(b):", sparse_set(b)[:4])
    random.seed(3)
    ones = sum(1 for _ in range(1000) if count_sp_fastpow(random.randrange(b), b, 1) == 1)
    print("случайных a с N_sp = 1:", ones, "из 1000")
    for a in [1, b - 1, 2, 3, 7]:
        print(f"a={a}: N_sp = {count_sp_fastpow(a, b, 1)}")


if __name__ == "__main__":
    check_table()
    timing_full()
    sensitivity()
    study_b50()
    sparse()
