"""
Laboration 4 -- Glesa system och iterativa metoder: värmeledning i en platta
MVE024/MVE611 Linjär algebra, Chalmers

LÄRARLÖSNING. Delas inte ut till studenterna.
Kör:  python laboration4_losning.py
"""
import time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------
# Uppgift 1: den glesa systemmatrisen
# ---------------------------------------------------------------------
def laplace1d(n):
    """Gles n x n-matris tridiag(-1, 2, -1)."""
    return sp.diags([-np.ones(n - 1), 2 * np.ones(n), -np.ones(n - 1)], [-1, 0, 1], format="csr")


def laplace2d(n):
    """Gles N x N-matris (N = n^2) för femstjärnan på ett n x n-nät av inre noder:
    A = T kron I + I kron T med T = tridiag(-1, 2, -1). Nodernas ordning är radvis."""
    T = laplace1d(n)
    I = sp.identity(n, format="csr")
    return (sp.kron(T, I) + sp.kron(I, T)).tocsr()


def platta_system(n, f):
    """Systemet A u = b för -Laplace(u) = f på enhetskvadraten med u = 0 på randen.
    Returnerar (A, b, X, Y) där X, Y är nodernas koordinater som n x n-matriser."""
    h = 1.0 / (n + 1)
    x = np.linspace(h, 1 - h, n)
    X, Y = np.meshgrid(x, x)
    A = laplace2d(n)
    b = h**2 * f(X, Y).ravel()
    return A, b, X, Y


# ---------------------------------------------------------------------
# Uppgift 2: iterativa metoder
# ---------------------------------------------------------------------
def jacobi(A, b, x0=None, tol=1e-8, maxiter=100_000):
    """Jacobis metod x <- x + D^{-1}(b - A x). Avbryter när ||r|| <= tol ||b||.
    Returnerar (x, lista med relativa residualnormer)."""
    x = np.zeros_like(b) if x0 is None else x0.astype(float).copy()
    d = A.diagonal()
    nb = np.linalg.norm(b)
    hist = []
    for _ in range(maxiter):
        r = b - A @ x
        hist.append(np.linalg.norm(r) / nb)
        if hist[-1] <= tol:
            break
        x += r / d
    return x, hist


def gauss_seidel(A, b, x0=None, tol=1e-8, maxiter=100_000):
    """Gauss-Seidels metod: (D + L) x_{k+1} = b - U x_k, med D + L = nedre
    triangeln av A. Varje steg är en gles framåtsubstitution."""
    x = np.zeros_like(b) if x0 is None else x0.astype(float).copy()
    DL = sp.tril(A, format="csr")
    U = sp.triu(A, k=1, format="csr")
    nb = np.linalg.norm(b)
    hist = []
    for _ in range(maxiter):
        hist.append(np.linalg.norm(b - A @ x) / nb)
        if hist[-1] <= tol:
            break
        x = spla.spsolve_triangular(DL, b - U @ x, lower=True)
    return x, hist


def konjugerade_gradienter(A, b, x0=None, tol=1e-8, maxiter=100_000):
    """Konjugerade gradient-metoden för symmetrisk positivt definit A."""
    x = np.zeros_like(b) if x0 is None else x0.astype(float).copy()
    r = b - A @ x
    p = r.copy()
    rr = r @ r
    nb = np.linalg.norm(b)
    hist = [np.sqrt(rr) / nb]
    for _ in range(maxiter):
        if hist[-1] <= tol:
            break
        Ap = A @ p
        alpha = rr / (p @ Ap)
        x += alpha * p
        r -= alpha * Ap
        rr_ny = r @ r
        p = r + (rr_ny / rr) * p
        rr = rr_ny
        hist.append(np.sqrt(rr) / nb)
    return x, hist


# ---------------------------------------------------------------------
# Kontroller och körningar
# ---------------------------------------------------------------------
def kontrollera_uppgift1():
    A = laplace2d(3)
    assert A.shape == (9, 9) and A.nnz == 9 * 5 - 4 * 3
    assert np.allclose(A.toarray(), A.toarray().T)
    assert np.allclose(A.toarray()[4], [0, -1, 0, -1, 4, -1, 0, -1, 0])
    print("Uppgift 1: alla kontroller godkända.")


def kontrollera_uppgift2():
    A = sp.csr_matrix([[4.0, 1, 0], [1, 4, 1], [0, 1, 4]])
    b = np.array([5.0, 6, 5])
    for metod in (jacobi, gauss_seidel, konjugerade_gradienter):
        x, hist = metod(A, b, tol=1e-12)
        assert np.allclose(x, [1, 1, 1]), metod.__name__
    x, hist = jacobi(A, b, tol=0, maxiter=2)
    assert np.allclose(x, [0.875, 0.875, 0.875])             # Övning 1 i Räkneövning 14
    x, hist = konjugerade_gradienter(sp.csr_matrix([[4.0, 1], [1, 3]]), np.array([1.0, 2]), tol=1e-14)
    assert len(hist) <= 3 and np.allclose(x, [1 / 11, 7 / 11])
    print("Uppgift 2: alla kontroller godkända.")


def uppgift1_figur():
    A = laplace2d(10)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.5))
    ax[0].spy(A, markersize=2); ax[0].set_title(f"laplace2d(10): {A.nnz} nollskilda av {A.shape[0]**2}")
    n = 40
    f = lambda X, Y: 100 * np.exp(-50 * ((X - 0.3)**2 + (Y - 0.6)**2))   # lokal värmekälla
    A, b, X, Y = platta_system(n, f)
    u = spla.spsolve(A.tocsc(), b)
    c = ax[1].contourf(X, Y, u.reshape(n, n), 20); fig.colorbar(c, ax=ax[1])
    ax[1].set_aspect("equal"); ax[1].set_title("temperatur, n = 40")
    fig.tight_layout(); fig.savefig("uppgift1.png", dpi=120)


def uppgift2_konvergens():
    n = 30
    f = lambda X, Y: np.ones_like(X)
    A, b, _, _ = platta_system(n, f)
    u_exakt = spla.spsolve(A.tocsc(), b)
    fig, ax = plt.subplots()
    for metod in (jacobi, gauss_seidel, konjugerade_gradienter):
        t0 = time.perf_counter()
        x, hist = metod(A, b, tol=1e-8)
        t = time.perf_counter() - t0
        print(f"Uppgift 2: {metod.__name__:24s} {len(hist) - 1:6d} iterationer, {t:7.3f} s, "
              f"fel {np.max(np.abs(x - u_exakt)):.1e}")
        ax.semilogy(hist, label=metod.__name__)
    ax.set_xlabel("iteration"); ax.set_ylabel("$\\|r_k\\| / \\|b\\|$"); ax.legend(); ax.set_title(f"n = {n}")
    fig.savefig("uppgift2.png", dpi=120)


def uppgift3_skalning():
    f = lambda X, Y: np.ones_like(X)
    print("Uppgift 3:     n       N   Jacobi   G-S    CG   rho(B_J) = cos(pi h)")
    for n in [8, 16, 32, 64]:
        A, b, _, _ = platta_system(n, f)
        it = [len(m(A, b, tol=1e-6)[1]) - 1 for m in (jacobi, gauss_seidel, konjugerade_gradienter)]
        print(f"Uppgift 3: {n:5d} {n * n:7d} {it[0]:8d} {it[1]:5d} {it[2]:5d}   {np.cos(np.pi / (n + 1)):.5f}")
    # tid och minne: gles direktlösare jämfört med tät
    for n in [20, 40]:
        A, b, _, _ = platta_system(n, f)
        t0 = time.perf_counter(); spla.spsolve(A.tocsc(), b); tg = time.perf_counter() - t0
        Ad = A.toarray()
        t0 = time.perf_counter(); np.linalg.solve(Ad, b); tt = time.perf_counter() - t0
        print(f"Uppgift 3: n = {n}: gles {tg:.4f} s ({A.nnz} element), tät {tt:.4f} s ({Ad.size} element)")


if __name__ == "__main__":
    kontrollera_uppgift1()
    kontrollera_uppgift2()
    uppgift1_figur()
    uppgift2_konvergens()
    uppgift3_skalning()
