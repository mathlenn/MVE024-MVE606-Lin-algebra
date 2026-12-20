"""
Laboration 3 -- Egenvärden och singulärvärdesuppdelning
MVE024/MVE611 Linjär algebra, Chalmers

LÄRARLÖSNING. Delas inte ut till studenterna.
Kör:  python laboration3_losning.py
"""
import numpy as np
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------
# Uppgift 1: potensmetoden och inversa potensmetoden
# ---------------------------------------------------------------------
def potensmetoden(A, x0, maxiter=500, tol=1e-10):
    """Potensmetoden med normering. Returnerar (lambda, v, historik), där lambda är
    Rayleighkvoten för den sista vektorn v (||v|| = 1) och historik är en lista med
    Rayleighkvoterna i varje iteration."""
    x = np.asarray(x0, dtype=float)
    x = x / np.linalg.norm(x)
    lam = x @ A @ x
    historik = [lam]
    for _ in range(maxiter):
        y = A @ x
        x = y / np.linalg.norm(y)
        lam_ny = x @ A @ x
        historik.append(lam_ny)
        if abs(lam_ny - lam) <= tol * abs(lam_ny):
            lam = lam_ny
            break
        lam = lam_ny
    return lam, x, historik


def inversa_potensmetoden(A, mu, x0, maxiter=500, tol=1e-10):
    """Inversa potensmetoden med skift mu: potensmetoden för (A - mu I)^{-1}.
    Varje steg löser (A - mu I) y = x. Returnerar (lambda, v, historik) där lambda
    är Rayleighkvoten R_A(v) för A."""
    n = A.shape[0]
    B = A - mu * np.eye(n)
    x = np.asarray(x0, dtype=float)
    x = x / np.linalg.norm(x)
    lam = x @ A @ x
    historik = [lam]
    for _ in range(maxiter):
        y = np.linalg.solve(B, x)       # i praktiken: LU-faktorisera B en gång
        x = y / np.linalg.norm(y)
        lam_ny = x @ A @ x
        historik.append(lam_ny)
        if abs(lam_ny - lam) <= tol * max(1.0, abs(lam_ny)):
            lam = lam_ny
            break
        lam = lam_ny
    return lam, x, historik


# ---------------------------------------------------------------------
# Uppgift 2: PageRank
# ---------------------------------------------------------------------
# Länkar mellan 8 webbsidor: LANKAR[j] är listan över sidor som sida j länkar till.
LANKAR = {0: [1, 2], 1: [3], 2: [1, 4], 3: [0, 5], 4: [5, 6], 5: [7], 6: [7, 4], 7: [5, 3]}


def lankmatris(lankar, n):
    """Kolonnstokastisk matris P med P[i, j] = 1/(antal länkar från j) om j länkar till i."""
    P = np.zeros((n, n))
    for j, ut in lankar.items():
        for i in ut:
            P[i, j] = 1.0 / len(ut)
    return P


def googlematris(P, d=0.85):
    """G = d P + (1 - d)/n * (matris med bara ettor)."""
    n = P.shape[0]
    return d * P + (1 - d) / n * np.ones((n, n))


# ---------------------------------------------------------------------
# Uppgift 3: svängningar i ett system av massor och fjädrar
# ---------------------------------------------------------------------
def styvhetsmatris(n, k=1.0):
    """n lika massor (m = 1) i rad mellan två fasta väggar, förbundna med n + 1 lika fjädrar."""
    return k * (2 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1))


def egensvangningar(K):
    """Egenfrekvenser omega (stigande) och egenmoder (kolonner) för x'' + K x = 0."""
    lam, V = np.linalg.eigh(K)              # K symmetrisk: reella egenvärden, ON-bas
    return np.sqrt(lam), V


def modal_losning(K, x0, t):
    """Lösningen till x'' + K x = 0, x(0) = x0, x'(0) = 0, i tidpunkterna t.
    Returnerar en matris med x(t_k) som kolonner."""
    omega, V = egensvangningar(K)
    c = V.T @ x0                              # komponenter i egenbasen (V ortogonal)
    return V @ (c[:, None] * np.cos(np.outer(omega, t)))


# ---------------------------------------------------------------------
# Uppgift 4: bildkomprimering med SVD
# ---------------------------------------------------------------------
def las_bild():
    """Gråskalebild som matris med värden i [0, 1]."""
    try:
        import matplotlib.cbook as cbook
        with cbook.get_sample_data("grace_hopper.jpg") as f:
            bild = plt.imread(f, format="jpg")
        return bild.mean(axis=2) / 255.0
    except Exception:                         # reserv: syntetisk bild
        x, y = np.meshgrid(np.linspace(-1, 1, 400), np.linspace(-1, 1, 300))
        return 0.5 + 0.5 * np.sin(8 * x * y) * np.exp(-(x**2 + y**2)) + 0.3 * (x**2 + y**2 < 0.2)


def lag_rang(A, k):
    """Bästa approximationen av rang k, A_k = sum_{i<k} sigma_i u_i v_i^T."""
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    return (U[:, :k] * s[:k]) @ Vt[:k, :]


# ---------------------------------------------------------------------
# Kontroller och körningar
# ---------------------------------------------------------------------
def kontrollera_uppgift1():
    A = np.array([[2.0, 1], [1, 2]])
    lam, v, _ = potensmetoden(A, [1, 0])
    assert np.isclose(lam, 3) and np.isclose(abs(v @ [1, 1]) / np.sqrt(2), 1)
    lam, v, _ = inversa_potensmetoden(A, 0.9, [1, 0])
    assert np.isclose(lam, 1) and np.isclose(abs(v @ [1, -1]) / np.sqrt(2), 1)
    B = np.array([[4.0, -1, 6], [2, 1, 6], [2, -1, 8]])
    assert np.isclose(potensmetoden(B, [1, 0, 0])[0], 9)
    print("Uppgift 1: alla kontroller godkända.")


def uppgift1_konvergens():
    rng = np.random.default_rng(5)
    Q, _ = np.linalg.qr(rng.standard_normal((6, 6)))
    egv = np.array([10, 9, 5, 3, 2, 1.0])
    A = Q @ np.diag(egv) @ Q.T
    x0 = rng.standard_normal(6)
    _, _, h1 = potensmetoden(A, x0, maxiter=60, tol=0)
    _, _, h2 = inversa_potensmetoden(A, 9.2, x0, maxiter=60, tol=0)
    k = np.arange(61)
    fig, ax = plt.subplots()
    ax.semilogy(np.abs(np.array(h1) - 10), "o-", ms=3, label="potensmetoden")
    ax.semilogy(k, 10 * (9 / 10)**(2 * k), "k--", label="$(\\lambda_2/\\lambda_1)^{2k}$")
    ax.semilogy(np.abs(np.array(h2) - 9) + 1e-17, "s-", ms=3, label="inversa, $\\mu = 9{,}2$")
    ax.set_xlabel("iteration k"); ax.set_ylabel("fel i egenvärdet"); ax.legend()
    ax.set_ylim(1e-16, 1e2)
    fig.savefig("uppgift1.png", dpi=120)
    print(f"Uppgift 1: potensmetoden efter 60 steg: {h1[-1]:.10f}, inversa efter 10 steg: {h2[10]:.12f}")


def uppgift2_pagerank():
    n = 8
    G = googlematris(lankmatris(LANKAR, n))
    assert np.allclose(G.sum(axis=0), 1)
    _, v, h = potensmetoden(G, np.ones(n), tol=1e-14)
    r = v / v.sum()
    lam, V = np.linalg.eig(G)
    i = np.argmax(np.abs(lam))
    r2 = np.real(V[:, i]); r2 /= r2.sum()
    print("Uppgift 2: PageRank:", np.round(r, 4), " (", len(h) - 1, "iterationer)")
    print("           rangordning (bäst först):", np.argsort(-r))
    print("           avvikelse från numpy.linalg.eig:", f"{np.max(np.abs(r - r2)):.1e}")
    print("           |lambda_2| =", round(np.sort(np.abs(lam))[-2], 4))


def uppgift3_svangningar():
    K = styvhetsmatris(3)
    omega, V = egensvangningar(K)
    print("Uppgift 3: egenfrekvenser", np.round(omega, 4),
          " exakt:", np.round([np.sqrt(2 - np.sqrt(2)), np.sqrt(2), np.sqrt(2 + np.sqrt(2))], 4))
    print("           egenmoder (kolonner):\n", np.round(V, 4))
    t = np.linspace(0, 30, 600)
    X = modal_losning(K, np.array([1.0, 0, 0]), t)
    # kontroll: x'' + K x = 0 med centrala differenser
    dt = t[1] - t[0]
    res = (X[:, 2:] - 2 * X[:, 1:-1] + X[:, :-2]) / dt**2 + K @ X[:, 1:-1]
    print("           max residual i x'' + Kx (differenser):", f"{np.max(np.abs(res)):.1e}")
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for i in range(3):
        ax[0].plot([0, 1, 2, 3, 4], np.r_[0, V[:, i], 0], "o-", label=f"$\\omega = {omega[i]:.3f}$")
        ax[1].plot(t, X[i], label=f"massa {i + 1}")
    ax[0].set_title("egenmoder"); ax[0].legend(); ax[1].set_title("x(0) = [1, 0, 0]"); ax[1].legend()
    ax[1].set_xlabel("t")
    fig.tight_layout(); fig.savefig("uppgift3.png", dpi=120)


def uppgift4_svd():
    A = las_bild()
    m, n = A.shape
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    fig, ax = plt.subplots(2, 3, figsize=(11, 7))
    ax[0, 0].semilogy(s); ax[0, 0].set_title("singulärvärden")
    for a, k in zip(ax.flat[1:], [5, 20, 50, 100, None]):
        if k is None:
            a.imshow(A, cmap="gray"); a.set_title("original")
        else:
            Ak = lag_rang(A, k)
            fel = np.linalg.norm(A - Ak, 2)
            andel = k * (m + n + 1) / (m * n)
            a.imshow(np.clip(Ak, 0, 1), cmap="gray")
            a.set_title(f"k = {k}, lagring {100 * andel:.0f} %")
            assert np.isclose(fel, s[k])          # Eckart-Young: felet är sigma_{k+1}
            print(f"Uppgift 4: k = {k:3d}  ||A - A_k||_2 = {fel:.4f}  sigma_(k+1) = {s[k]:.4f}  lagring {100 * andel:.1f} %")
        a.axis("off")
    fig.tight_layout(); fig.savefig("uppgift4.png", dpi=120)


if __name__ == "__main__":
    kontrollera_uppgift1()
    uppgift1_konvergens()
    uppgift2_pagerank()
    uppgift3_svangningar()
    uppgift4_svd()
