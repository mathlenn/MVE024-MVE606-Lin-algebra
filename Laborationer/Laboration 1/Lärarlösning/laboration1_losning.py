"""
Laboration 1 -- Vektorer och linjära ekvationssystem
MVE024/MVE611 Linjär algebra, Chalmers

LÄRARLÖSNING. Delas inte ut till studenterna.
Kör:  python laboration1_losning.py
"""
import time
import numpy as np
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------
# Uppgift 1: vektoroperationer utan färdiga kommandon
# ---------------------------------------------------------------------
def skalarprodukt(u, v):
    """Skalärprodukten u . v för två vektorer av samma längd."""
    u = np.asarray(u, dtype=float)
    v = np.asarray(v, dtype=float)
    if u.ndim != 1 or u.shape != v.shape:
        raise ValueError("Vektorerna måste vara endimensionella och lika långa.")
    s = 0.0
    for i in range(len(u)):
        s += u[i] * v[i]
    return s


def norm(u):
    """Längden ||u|| = sqrt(u . u)."""
    return np.sqrt(skalarprodukt(u, u))


def projektion(u, v):
    """Ortogonala projektionen P_u(v) av v på u (u får inte vara nollvektorn)."""
    u = np.asarray(u, dtype=float)
    uu = skalarprodukt(u, u)
    if uu == 0:
        raise ValueError("Kan inte projicera på nollvektorn.")
    return skalarprodukt(v, u) / uu * u


def kryssprodukt(u, v):
    """Kryssprodukten u x v för u, v i R^3."""
    u = np.asarray(u, dtype=float)
    v = np.asarray(v, dtype=float)
    if u.shape != (3,) or v.shape != (3,):
        raise ValueError("Kryssprodukten är bara definierad i R^3.")
    return np.array([u[1] * v[2] - u[2] * v[1],
                     u[2] * v[0] - u[0] * v[2],
                     u[0] * v[1] - u[1] * v[0]])


def avstand_punkt_plan(P, Q, n):
    """Avståndet från punkten P till planet genom Q med normalvektorn n,
    samt planets närmaste punkt H."""
    P, Q, n = (np.asarray(x, dtype=float) for x in (P, Q, n))
    t = skalarprodukt(P - Q, n) / skalarprodukt(n, n)
    H = P - t * n
    return abs(t) * norm(n), H


# ---------------------------------------------------------------------
# Uppgift 2: Gausselimination med partiell pivotering
# ---------------------------------------------------------------------
def bakatsubstitution(U, y):
    """Löser Ux = y för en övre triangulär matris U med nollskild diagonal."""
    U = np.asarray(U, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(y)
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (y[i] - U[i, i + 1:] @ x[i + 1:]) / U[i, i]
    return x


def gauss_los(A, b, tol=1e-12):
    """Löser Ax = b med Gausselimination med partiell pivotering.
    Ger ValueError om A är (numeriskt) singulär."""
    A = np.array(A, dtype=float)       # kopior, så att indata inte ändras
    b = np.array(b, dtype=float)
    n = A.shape[0]
    if A.shape != (n, n) or b.shape != (n,):
        raise ValueError("A måste vara n x n och b ha längden n.")
    skala = np.max(np.abs(A)) if A.size else 1.0
    for k in range(n - 1):
        # välj pivotrad: största beloppet i kolonn k från rad k och nedåt
        p = k + np.argmax(np.abs(A[k:, k]))
        if abs(A[p, k]) <= tol * skala:
            raise ValueError("Matrisen är singulär (eller nästan singulär).")
        if p != k:
            A[[k, p]] = A[[p, k]]
            b[[k, p]] = b[[p, k]]
        for i in range(k + 1, n):
            m = A[i, k] / A[k, k]
            A[i, k:] -= m * A[k, k:]
            b[i] -= m * b[k]
    if abs(A[n - 1, n - 1]) <= tol * skala:
        raise ValueError("Matrisen är singulär (eller nästan singulär).")
    return bakatsubstitution(A, b)


# ---------------------------------------------------------------------
# Uppgift 3: stationär värmeledning i en stav
# ---------------------------------------------------------------------
def varmeledning_system(n, u_vanster, u_hoger, f=None):
    """Bygger Au = b för -u'' = f på (0,1) med n inre noder och givna
    randvärden. Ekvationen i nod i är 2u_i - u_{i-1} - u_{i+1} = h^2 f(x_i)."""
    h = 1.0 / (n + 1)
    x = np.linspace(h, 1 - h, n)
    A = 2 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)
    b = np.zeros(n) if f is None else h**2 * f(x)
    b[0] += u_vanster
    b[-1] += u_hoger
    return A, b, x


# ---------------------------------------------------------------------
# Kontroller
# ---------------------------------------------------------------------
def kontrollera_uppgift1():
    u, v = np.array([1.0, 2, 3]), np.array([4.0, -1, 2])
    assert np.isclose(skalarprodukt(u, v), 8)
    assert np.isclose(norm([2, 1, 2]), 3)
    assert np.allclose(projektion([2, -1, 2], [3, 1, 4]), 13 / 9 * np.array([2, -1, 2]))
    assert np.allclose(kryssprodukt([2, 1, -1], [1, 3, 2]), [5, -5, 5])
    d, H = avstand_punkt_plan([3, 1, 4], [0, -3, 0], [2, -1, 2])
    assert np.isclose(d, 10 / 3) and np.allclose(H, np.array([7, 19, 16]) / 9)
    rng = np.random.default_rng(1)
    for _ in range(100):
        a, c = rng.standard_normal(3), rng.standard_normal(3)
        assert np.isclose(skalarprodukt(a, c), np.dot(a, c))
        assert np.allclose(kryssprodukt(a, c), np.cross(a, c))
    print("Uppgift 1: alla kontroller godkända.")


def kontrollera_uppgift2():
    A = np.array([[1.0, 1, 1], [2, -1, 1], [1, 2, -1]])
    assert np.allclose(gauss_los(A, [6, 3, 2]), [1, 2, 3])
    A = np.array([[0.0, 2, 1], [1, 1, 1], [2, 1, -1]])      # kräver radbyte
    assert np.allclose(gauss_los(A, [1, 4, 0]), [2, -1, 3])
    rng = np.random.default_rng(2)
    for n in [1, 2, 5, 20, 100]:
        A = rng.standard_normal((n, n))
        b = rng.standard_normal(n)
        assert np.allclose(gauss_los(A, b), np.linalg.solve(A, b))
    try:
        gauss_los([[1.0, 2], [2, 4]], [1, 2])
        raise AssertionError("Singulär matris upptäcktes inte.")
    except ValueError:
        pass
    eps = 1e-20                                               # pivotering behövs
    assert np.allclose(gauss_los([[eps, 1], [1, 1]], [1, 2]), [1, 1])
    print("Uppgift 2: alla kontroller godkända.")


def uppgift3():
    A, b, _ = varmeledning_system(3, 0, 40)
    u = gauss_los(A, b)
    print("Uppgift 3a: u =", u)                   # [10, 20, 30]
    assert np.allclose(u, [10, 20, 30])

    f = lambda x: 100 * np.ones_like(x)
    exakt = lambda x: -50 * x**2 + 90 * x        # -u'' = 100, u(0)=0, u(1)=40
    fig, ax = plt.subplots()
    for n in [3, 9, 49]:
        A, b, x = varmeledning_system(n, 0, 40, f)
        u = gauss_los(A, b)
        print(f"Uppgift 3b: n = {n:3d}, max fel = {np.max(np.abs(u - exakt(x))):.2e}")
        ax.plot(np.r_[0, x, 1], np.r_[0, u, 40], "o-", ms=3, label=f"n = {n}")
    xx = np.linspace(0, 1, 200)
    ax.plot(xx, exakt(xx), "k--", label="exakt")
    ax.set_xlabel("x"); ax.set_ylabel("u(x)"); ax.legend()
    ax.set_title("Stationär värmeledning med värmekälla f = 100")
    fig.savefig("uppgift3.png", dpi=120)


def uppgift4():
    rng = np.random.default_rng(3)
    nn = [25, 50, 100, 200, 400]
    t_egen, t_numpy = [], []
    for n in nn:
        A = rng.standard_normal((n, n)); b = rng.standard_normal(n)
        t0 = time.perf_counter(); gauss_los(A, b); t_egen.append(time.perf_counter() - t0)
        t0 = time.perf_counter(); np.linalg.solve(A, b); t_numpy.append(time.perf_counter() - t0)
    for n, a, c in zip(nn, t_egen, t_numpy):
        print(f"Uppgift 4: n = {n:4d}  egen: {a:.4f} s   numpy: {c:.6f} s")
    p = np.polyfit(np.log(nn[2:]), np.log(t_egen[2:]), 1)[0]
    print(f"Uppgift 4: uppskattad lutning (egen kod) = {p:.2f}")
    fig, ax = plt.subplots()
    ax.loglog(nn, t_egen, "o-", label="gauss_los")
    ax.loglog(nn, t_numpy, "s-", label="numpy.linalg.solve")
    ax.loglog(nn, t_egen[-1] * (np.array(nn) / nn[-1])**3, "k--", label="$\\propto n^3$")
    ax.loglog(nn, t_egen[-1] * (np.array(nn) / nn[-1])**2, "k:", label="$\\propto n^2$")
    ax.set_xlabel("n"); ax.set_ylabel("tid (s)"); ax.legend()
    fig.savefig("uppgift4.png", dpi=120)


if __name__ == "__main__":
    kontrollera_uppgift1()
    kontrollera_uppgift2()
    uppgift3()
    uppgift4()
