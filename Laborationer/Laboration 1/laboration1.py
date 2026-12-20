"""
Laboration 1 -- Vektorer och linjära ekvationssystem
MVE024/MVE611 Linjär algebra, Chalmers

Mall för studenterna. Fyll i funktionerna markerade med TODO.
Kör:  python laboration1.py
Kontrollfunktionerna längst ned testar din kod; ändra inte i dem.
"""
import time
import numpy as np
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------
# Uppgift 1: vektoroperationer utan färdiga kommandon
# ---------------------------------------------------------------------
def skalarprodukt(u, v):
    """Skalärprodukten u . v för två vektorer av samma längd."""
    # TODO: beräkna summan av u[i]*v[i] med en for-loop (inte np.dot). Kontrollera att längderna stämmer.
    raise NotImplementedError



def norm(u):
    """Längden ||u|| = sqrt(u . u)."""
    # TODO: använd skalarprodukt.
    raise NotImplementedError



def projektion(u, v):
    """Ortogonala projektionen P_u(v) av v på u (u får inte vara nollvektorn)."""
    # TODO: P_u(v) = (v.u)/(u.u) u. Ge ValueError om u är nollvektorn.
    raise NotImplementedError



def kryssprodukt(u, v):
    """Kryssprodukten u x v för u, v i R^3."""
    # TODO: komponentformeln för u x v (inte np.cross).
    raise NotImplementedError



def avstand_punkt_plan(P, Q, n):
    """Avståndet från punkten P till planet genom Q med normalvektorn n,
    samt planets närmaste punkt H."""
    # TODO: returnera (avstånd, H). Projicera P - Q på normalen n.
    raise NotImplementedError



# ---------------------------------------------------------------------
# Uppgift 2: Gausselimination med partiell pivotering
# ---------------------------------------------------------------------
def bakatsubstitution(U, y):
    """Löser Ux = y för en övre triangulär matris U med nollskild diagonal."""
    # TODO: loopa baklänges från sista raden: x[i] = (y[i] - sum_{j>i} U[i,j] x[j]) / U[i,i].
    raise NotImplementedError



def gauss_los(A, b, tol=1e-12):
    """Löser Ax = b med Gausselimination med partiell pivotering.
    Ger ValueError om A är (numeriskt) singulär."""
    # TODO: för k = 0, ..., n-2: välj pivotrad p (största |A[i,k]|, i >= k), byt rader i A och b,
    #       eliminera under pivotelementet. Avsluta med bakatsubstitution.
    #       Ge ValueError om ett pivotelement är (nästan) noll.
    raise NotImplementedError



# ---------------------------------------------------------------------
# Uppgift 3: stationär värmeledning i en stav
# ---------------------------------------------------------------------
def varmeledning_system(n, u_vanster, u_hoger, f=None):
    """Bygger Au = b för -u'' = f på (0,1) med n inre noder och givna
    randvärden. Ekvationen i nod i är 2u_i - u_{i-1} - u_{i+1} = h^2 f(x_i)."""
    # TODO: returnera (A, b, x). A är tridiagonal med 2 på diagonalen och -1 bredvid;
    #       b innehåller h^2 f(x_i) och randvärdena i första och sista komponenten.
    raise NotImplementedError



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
