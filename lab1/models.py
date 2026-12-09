# Лабораторная работа 1. Число решений сравнения a^y = c (mod b)
# Гусев Роман, J3124

K = 500  # размер разреженного набора


# ---------- полный диапазон y = 0..b-1 ----------

def count_naive(a, b, c):
    # для каждого y считаем a^y mod b заново, делая y умножений
    cnt = 0
    for y in range(b):
        r = 1 % b
        for _ in range(y):
            r = r * a % b
        if r == c:
            cnt += 1
    return cnt


def count_fastpow(a, b, c):
    # pow(a, y, b) - быстрое возведение в степень (двоичное), O(log y)
    cnt = 0
    for y in range(b):
        if pow(a, y, b) == c:
            cnt += 1
    return cnt


def count_iter(a, b, c):
    # a^(y+1) = a^y * a, поэтому на каждый y одно умножение
    cnt = 0
    r = 1 % b  # a^0
    for y in range(b):
        if r == c:
            cnt += 1
        r = r * a % b
    return cnt


# ---------- разреженная модель ----------

def sparse_set(b, k=K):
    # Y(b) = { floor(i*(b-1)/(k-1)), i = 0..k-1 }
    return sorted(set(i * (b - 1) // (k - 1) for i in range(k)))


def count_sp_naive(a, b, c):
    cnt = 0
    for y in sparse_set(b):
        r = 1 % b
        for _ in range(y):
            r = r * a % b
        if r == c:
            cnt += 1
    return cnt


def count_sp_fastpow(a, b, c):
    cnt = 0
    for y in sparse_set(b):
        if pow(a, y, b) == c:
            cnt += 1
    return cnt


def count_sp_iter(a, b, c):
    # идём по всем y подряд, но проверяем только y из Y(b)
    ys = set(sparse_set(b))
    cnt = 0
    r = 1 % b
    for y in range(b):
        if y in ys and r == c:
            cnt += 1
        r = r * a % b
    return cnt


# ---------- чувствительность ----------

def neighbors(a, b, c):
    # шесть возмущений "один параметр на +-1"
    res = [
        ("a+1", ((a + 1) % b, b, c)),
        ("a-1", ((a - 1) % b, b, c)),
        ("c+1", (a, b, (c + 1) % b)),
        ("c-1", (a, b, (c - 1) % b)),
    ]
    res.append(("b+1", (a % (b + 1), b + 1, c % (b + 1))))
    if b - 1 >= 2:
        res.append(("b-1", (a % (b - 1), b - 1, c % (b - 1))))
    return res


def S(p, q, Np, Nq):
    # регуляризованная чувствительность, dp = q - p
    top = abs(Nq - Np) / max(Np, 1)
    bottom = max(abs(q[i] - p[i]) / max(abs(p[i]), 1) for i in range(3))
    if bottom == 0:
        return None
    return top / bottom


def kappa(model, a, b, c):
    # возвращает kappa_lab, N(p) и список (имя, p', N(p'), S)
    p = (a, b, c)
    Np = model(a, b, c)
    best = 0
    rows = []
    for name, q in neighbors(a, b, c):
        Nq = model(*q)
        s = S(p, q, Np, Nq)
        rows.append((name, q, Nq, s))
        if s is not None and s > best:
            best = s
    return best, Np, rows
