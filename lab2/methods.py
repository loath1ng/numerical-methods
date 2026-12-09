# Лабораторная работа 2. Поиск минимума без производной
# Гусев Роман, J3124

import math

T = (math.sqrt(5) - 1) / 2  # 0.618... (золотое сечение)


class Counter:
    # считает настоящие вычисления f и запоминает уже посчитанные значения
    def __init__(self, f):
        self.f = f
        self.cache = {}
        self.nf = 0

    def __call__(self, x):
        if x not in self.cache:
            self.cache[x] = self.f(x)
            self.nf += 1
        return self.cache[x]


def finish(name, F, a, b, it, reason, hist, x=None):
    # в конце возвращаем середину интервала и f в ней
    if x is None:
        x = (a + b) / 2
    return {"method": name, "x": x, "fx": F(x), "a": a, "b": b, "L": b - a,
            "iters": it, "nf": F.nf, "reason": reason, "hist": hist}


# ---------------- равномерная сетка ----------------
def grid(f, a, b, eps=None, N=None):
    if N is not None:
        n = N - 2                                # N-3 внутренних узла
    else:
        # узлов чуть больше, чем (b-a)/eps: иначе из-за округления дробей
        # итоговый интервал может выйти чуть длиннее 2*eps
        n = math.ceil((b - a) / eps * (1 + 1e-9))
    if n + 1 > 10 ** 5:
        return {"method": "сетка", "x": None, "nf": n + 1, "reason": "превышен лимит"}
    F = Counter(f)
    F(a), F(b)
    h = (b - a) / n
    xs = [a + i * h for i in range(n)] + [b]
    vals = [F(x) for x in xs]
    j = vals.index(min(vals))                    # первый узел с минимальным значением
    lo, hi = xs[max(j - 1, 0)], xs[min(j + 1, n)]
    reason = "бюджет" if N is not None else "точность"
    x = xs[j] if 0 < j < n else None             # для внутреннего узла середина = x_j
    return finish("сетка", F, lo, hi, 1, reason, [(a, b), (lo, hi)], x)


# ---------------- дихотомия ----------------
def dichotomy(f, a, b, eps=None, N=None, delta=None, max_iter=1000):
    if delta is None:
        delta = eps / 2 if eps else 1e-8
    F = Counter(f)
    F(a), F(b)
    hist = [(a, b)]
    it = 0
    reason = "макс. итераций"
    while it < max_iter:
        if eps is not None and b - a <= 2 * eps:
            reason = "точность"
            break
        if N is not None and F.nf + 2 > N - 1:   # 2 новых значения + 1 финальное
            reason = "бюджет"
            break
        m = (a + b) / 2
        c, d = m - delta, m + delta
        if not (a < c < d < b):
            reason = "округление"
            break
        fc, fd = F(c), F(d)
        if fc <= fd:
            b = d
        else:
            a = c
        it += 1
        hist.append((a, b, c, d, fc, fd))
    return finish("дихотомия", F, a, b, it, reason, hist)


# ---------------- золотое сечение ----------------
def golden(f, a, b, eps=None, N=None, max_iter=1000):
    F = Counter(f)
    F(a), F(b)
    hist = [(a, b)]
    c = b - T * (b - a)
    d = a + T * (b - a)
    it = 0
    reason = "макс. итераций"
    while it < max_iter:
        if eps is not None and b - a <= 2 * eps:
            reason = "точность"
            break
        need = 2 if it == 0 else 1               # потом одна точка берётся с прошлого шага
        if N is not None and F.nf + need > N - 1:
            reason = "бюджет"
            break
        if not (a < c < d < b):
            reason = "округление"
            break
        fc, fd = F(c), F(d)
        c0, d0 = c, d
        if fc <= fd:                              # оставляем [a, d], старая c -> новая d
            b, d = d, c
            c = b - T * (b - a)
        else:                                     # оставляем [c, b], старая d -> новая c
            a, c = c, d
            d = a + T * (b - a)
        it += 1
        hist.append((a, b, c0, d0, fc, fd))
    return finish("золотое сечение", F, a, b, it, reason, hist)


# ---------------- Фибоначчи ----------------
def fib_list(n):
    F = [1, 1]                                    # F0 = F1 = 1
    while len(F) <= n:
        F.append(F[-1] + F[-2])
    return F


def fibonacci(f, a, b, eps=None, N=None, delta=None):
    if delta is None:
        delta = eps / 2 if eps else 1e-8
    if N is not None:
        m = N - 3                                 # число внутренних вычислений
    else:
        m = 2                                     # минимальное m: L0/F_m + delta <= 2 eps
        while (b - a) / fib_list(m)[m] + delta > 2 * eps:
            m += 1
    Fib = fib_list(max(m, 2))
    F = Counter(f)
    F(a), F(b)
    hist = [(a, b)]
    it = 0
    p = None
    if m >= 3:
        # точки на долях F(m-2)/F(m) и F(m-1)/F(m) от длины отрезка
        c = a + Fib[m - 2] / Fib[m] * (b - a)
        d = a + Fib[m - 1] / Fib[m] * (b - a)
        # на каждом этапе j длина умножается на F(j-1)/F(j),
        # а одна старая точка оказывается ровно там, где нужна новая
        for j in range(m, 2, -1):                 # этапы j = m, ..., 3
            fc, fd = F(c), F(d)
            c0, d0 = c, d
            if fc <= fd:
                b = d
                p = d = c                         # старая c становится правой точкой
                # новая левая точка: доля F(j-3)/F(j-1) нового отрезка
                c = a + Fib[j - 3] / Fib[j - 1] * (b - a)
            else:
                a = c
                p = c = d                         # старая d становится левой точкой
                # новая правая точка: доля F(j-2)/F(j-1) нового отрезка
                d = a + Fib[j - 2] / Fib[j - 1] * (b - a)
            it += 1
            hist.append((a, b, c0, d0, fc, fd))
    elif m == 2:
        p = (a + b) / 2
    if p is not None:
        # последний шаг: точки совпали бы в середине, поэтому вторую ставим на delta правее
        q = p + delta
        fp, fq = F(p), F(q)
        if fp <= fq:
            b = q
        else:
            a = p
        it += 1
        hist.append((a, b, p, q, fp, fq))
    if N is not None:
        reason = "бюджет"
    else:
        reason = "точность" if b - a <= 2 * eps else "округление"
    return finish("Фибоначчи", F, a, b, it, reason, hist)


# ---------------- метод Брента ----------------
def parabola_min(x1, f1, x2, f2, x3, f3):
    # вершина параболы через три точки (через разделённые разности)
    if x1 == x2 or x2 == x3 or x1 == x3:
        return None
    d12 = (f2 - f1) / (x2 - x1)
    d23 = (f3 - f2) / (x3 - x2)
    A = (d23 - d12) / (x3 - x1)                   # коэффициент при t^2
    if A <= 0:
        return None                               # ветви вниз - минимума нет
    return (x1 + x2) / 2 - d12 / (2 * A)


def brent(f, a, b, eps, max_iter=1000):
    CG = 1 - T                                    # 0.381966
    F = Counter(f)
    F(a), F(b)
    tol = eps / 2
    # x - лучшая найденная точка, w - вторая по качеству, v - третья
    # (по ним строится парабола); сначала все три совпадают
    x = w = v = a + CG * (b - a)
    fx = fw = fv = F(x)
    # d - длина последнего шага, e - длина предпоследнего
    d = e = 0.0
    steps = []
    hist = [(a, b)]
    it = 0
    reason = "макс. итераций"
    while it < max_iter:
        m = (a + b) / 2
        if max(x - a, b - x) <= eps:              # весь интервал в eps-окрестности x
            reason = "точность"
            break
        kind = "З"
        if abs(e) > tol:
            u = parabola_min(x, fx, w, fw, v, fv)
            # берём параболу, только если вершина внутри (a, b)
            # и шаг меньше половины позапрошлого (иначе интервал может не сокращаться)
            if u is not None and a < u < b and abs(u - x) < abs(e) / 2:
                e, d = d, u - x
                kind = "П"
                if u - a < 2 * tol or b - u < 2 * tol:
                    d = tol if x < m else -tol
        if kind == "З":                           # шаг золотого сечения в большую половину
            e = (a - x) if x >= m else (b - x)
            d = CG * e
        # новая точка u = x + d; слишком близко к x считать бессмысленно
        if abs(d) < tol:                          # слишком маленький шаг
            d = tol if d > 0 else -tol
            kind = "М"
        u = x + d
        fu = F(u)
        steps.append(kind)
        # как в остальных методах: сравниваем две точки и выкидываем часть отрезка
        if fu <= fx:
            if u >= x:
                a = x
            else:
                b = x
            v, fv, w, fw, x, fx = w, fw, x, fx, u, fu   # u - новая лучшая, остальные сдвигаются
        else:
            if u < x:
                a = u
            else:
                b = u
            # u не лучше x, но может оказаться второй или третьей по качеству
            if fu <= fw or w == x:
                v, fv, w, fw = w, fw, u, fu
            elif fu <= fv or v == x or v == w:
                v, fv = u, fu
        it += 1
        hist.append((a, b, x))
    res = finish("Брент", F, a, b, it, reason, hist, x)
    res["steps"] = "".join(steps)
    return res
