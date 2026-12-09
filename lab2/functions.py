# Тестовые функции и то, что нужно для проверки ответа (f* и X*)
# Гусев Роман, J3124

c = 0.37
r = 0.4

# имя: (функция, f*, X* = [alpha, beta])
FUNCS = {
    "f1": (lambda x: x, -2.0, (-2.0, -2.0)),
    "f2": (lambda x: -x, -2.0, (2.0, 2.0)),
    "f3": (lambda x: (x - c) ** 2, 0.0, (c, c)),
    "f4": (lambda x: abs(x - c), 0.0, (c, c)),
    "f5": (lambda x: (x - c) ** 4, 0.0, (c, c)),
    "f6": (lambda x: max(abs(x - c) - r, 0) ** 2, 0.0, (c - r, c + r)),
}


def dist(x, xs):
    # расстояние от x до отрезка X* = [alpha, beta]
    alpha, beta = xs
    return max(alpha - x, x - beta, 0)


def g(x):
    # неунимодальная функция (задание 5)
    return min((x - 1.2) ** 2, (x + 0.8) ** 2 + 0.15)
