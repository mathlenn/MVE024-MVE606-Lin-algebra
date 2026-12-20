"""
Laboration 2 -- Linjära avbildningar, QR-faktorisering och minstakvadratmetoden
MVE024/MVE611 Linjär algebra, Chalmers

LÄRARLÖSNING. Delas inte ut till studenterna.
Kör:  python laboration2_losning.py
"""
import numpy as np
import matplotlib.pyplot as plt

# Hörnen i ett "hus" i planet, som kolonner i en 2 x N-matris (första hörnet upprepas sist).
HUS = np.array([[0, 2, 2, 1, 0, 0],
                [0, 0, 2, 3, 2, 0]], dtype=float)


# ---------------------------------------------------------------------
# Uppgift 1: linjära avbildningar i planet
# ---------------------------------------------------------------------
def rotation(theta):
    """Standardmatrisen för rotation moturs med vinkeln theta."""
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]])


def spegling(u):
    """Standardmatrisen för spegling i linjen genom origo med riktningen u."""
    u = np.asarray(u, dtype=float)
    u = u / np.linalg.norm(u)
    return 2 * np.outer(u, u) - np.eye(2)


def skjuvning(k):
    """Skjuvning längs x-axeln: (x, y) -> (x + k y, y)."""
    return np.array([[1.0, k], [0.0, 1.0]])


def polygonarea(P):
    """Arean av polygonen med hörnen i kolonnerna i P (första hörnet upprepat sist),
    med skosnöreformeln. Positiv om hörnen går moturs."""
    x, y = P
    return 0.5 * np.sum(x[:-1] * y[1:] - x[1:] * y[:-1])


# ---------------------------------------------------------------------
# Uppgift 2: Gram-Schmidt och QR-faktorisering
# ---------------------------------------------------------------------
def gram_schmidt_klassisk(A):
    """Tunn QR-faktorisering A = QR med klassisk Gram-Schmidt."""
    A = np.asarray(A, dtype=float)
    m, n = A.shape
    Q = np.zeros((m, n)); R = np.zeros((n, n))
    for j in range(n):
        R[:j, j] = Q[:, :j].T @ A[:, j]          # projektionskoefficienter mot ORIGINALkolonnen
        v = A[:, j] - Q[:, :j] @ R[:j, j]
        R[j, j] = np.linalg.norm(v)
        Q[:, j] = v / R[j, j]
    return Q, R


def gram_schmidt_modifierad(A):
    """Tunn QR-faktorisering A = QR med modifierad Gram-Schmidt (algoritm 6.4)."""
    A = np.asarray(A, dtype=float)
    m, n = A.shape
    Q = np.zeros((m, n)); R = np.zeros((n, n))
    for j in range(n):
        v = A[:, j].copy()
        for i in range(j):
            R[i, j] = Q[:, i] @ v                 # projektion av den UPPDATERADE vektorn
            v -= R[i, j] * Q[:, i]
        R[j, j] = np.linalg.norm(v)
        if R[j, j] > 0:                           # annars är kolonnen beroende; Q-kolonnen lämnas noll
            Q[:, j] = v / R[j, j]
    return Q, R


# ---------------------------------------------------------------------
# Uppgift 3: minstakvadratmetoden
# ---------------------------------------------------------------------
def mk_normalekvationer(A, b):
    """Minstakvadratlösning via normalekvationerna A^T A x = A^T b."""
    return np.linalg.solve(A.T @ A, A.T @ b)


def mk_qr(A, b):
    """Minstakvadratlösning via QR: R x = Q^T b (bakåtsubstitution).
    Modifierad Gram-Schmidt körs på den utökade matrisen [A b]; sista kolonnen
    i R blir då Q^T b, beräknad på samma stabila sätt som R."""
    n = A.shape[1]
    _, Rb = gram_schmidt_modifierad(np.column_stack([A, b]))
    R, y = Rb[:n, :n], Rb[:n, n]
    n = len(y); x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (y[i] - R[i, i + 1:] @ x[i + 1:]) / R[i, i]
    return x


def vandermonde(t, grad):
    """Matrisen med kolonnerna 1, t, t^2, ..., t^grad."""
    return np.vander(t, grad + 1, increasing=True)


def matdata():
    """Syntetiska månadsmätningar av en koncentration under 10 år:
    linjär trend + årsvariation + brus."""
    rng = np.random.default_rng(2027)
    t = np.arange(120) / 12.0                     # tid i år
    y = 400 + 2.3 * t + 3.0 * np.cos(2 * np.pi * t) + 1.5 * np.sin(2 * np.pi * t) \
        + 0.6 * rng.standard_normal(t.size)
    return t, y


# ---------------------------------------------------------------------
# Kontroller och körningar
# ---------------------------------------------------------------------
def kontrollera_uppgift1():
    assert np.allclose(rotation(np.pi / 3) @ [2, 0], [1, np.sqrt(3)])
    assert np.allclose(spegling([1, 2]), np.array([[-3, 4], [4, 3]]) / 5)
    assert np.allclose(rotation(0.3) @ rotation(0.4), rotation(0.7))
    assert np.isclose(polygonarea(HUS), 5.0)
    for M in [rotation(1.0), spegling([1, 1]), skjuvning(1.5), np.array([[3.0, 1], [1, 2]])]:
        assert np.isclose(polygonarea(M @ HUS), np.linalg.det(M) * polygonarea(HUS))
    print("Uppgift 1: alla kontroller godkända.")


def uppgift1_figur():
    fig, axs = plt.subplots(1, 4, figsize=(14, 3.8))
    avb = {"rotation $\\pi/4$": rotation(np.pi / 4),
           "spegling i $y = 2x$": spegling([1, 2]),
           "skjuvning $k = 1$": skjuvning(1.0),
           "$RS$ resp. $SR$": None}
    for ax, (namn, M) in zip(axs, avb.items()):
        ax.fill(*HUS, alpha=0.3, label="original")
        if M is not None:
            ax.fill(*(M @ HUS), alpha=0.5, label="bild")
        else:
            R, S = rotation(np.pi / 2), spegling([1, 0])
            ax.fill(*(R @ S @ HUS), alpha=0.5, label="$RS$")
            ax.fill(*(S @ R @ HUS), alpha=0.5, label="$SR$")
        ax.set_aspect("equal"); ax.grid(True); ax.set_title(namn); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig("uppgift1.png", dpi=120)


def kontrollera_uppgift2():
    A = np.array([[1.0, 3], [2, 3], [2, 0]])
    for gs in (gram_schmidt_klassisk, gram_schmidt_modifierad):
        Q, R = gs(A)
        assert np.allclose(Q, np.array([[1, 2], [2, 1], [2, -2]]) / 3)
        assert np.allclose(R, [[3, 3], [0, 3]])
        B = np.random.default_rng(4).standard_normal((8, 5))
        Q, R = gs(B)
        assert np.allclose(Q @ R, B) and np.allclose(Q.T @ Q, np.eye(5))
        assert np.allclose(R, np.triu(R))
    print("Uppgift 2: alla kontroller godkända.")


def uppgift2_ortogonalitet():
    print("Uppgift 2: förlust av ortogonalitet ||Q^T Q - I|| för Vandermondematriser")
    print("  grad   cond(A)     klassisk     modifierad   numpy.qr")
    t = np.linspace(0, 1, 50)
    for grad in [4, 8, 12, 16]:
        A = vandermonde(t, grad)
        I = np.eye(grad + 1)
        e = [np.linalg.norm(gs(A)[0].T @ gs(A)[0] - I)
             for gs in (gram_schmidt_klassisk, gram_schmidt_modifierad)]
        Qn = np.linalg.qr(A)[0]
        print(f"  {grad:4d}  {np.linalg.cond(A):9.2e}  {e[0]:11.2e}  {e[1]:11.2e}  "
              f"{np.linalg.norm(Qn.T @ Qn - I):9.2e}")


def kontrollera_uppgift3():
    A = np.array([[1.0, 0], [1, 1], [1, 2], [1, 3]]); y = np.array([1.0, 3, 4, 4])
    assert np.allclose(mk_normalekvationer(A, y), [1.5, 1])
    assert np.allclose(mk_qr(A, y), [1.5, 1])
    print("Uppgift 3: alla kontroller godkända.")


def uppgift3_kurvanpassning():
    t, y = matdata()
    A = np.column_stack([np.ones_like(t), t, np.cos(2 * np.pi * t), np.sin(2 * np.pi * t)])
    c = mk_qr(A, y)
    r = y - A @ c
    print("Uppgift 3a: koefficienter c =", np.round(c, 3), "  ||r|| =", round(np.linalg.norm(r), 3))
    print("            residualen ortogonal mot kolonnerna: ||A^T r|| =", f"{np.linalg.norm(A.T @ r):.1e}")
    fig, ax = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    ax[0].plot(t, y, ".", ms=4, label="mätdata")
    ax[0].plot(t, A @ c, "-", label="anpassad modell")
    ax[0].plot(t, c[0] + c[1] * t, "--", label="trend")
    ax[0].legend(); ax[0].set_ylabel("koncentration")
    ax[1].plot(t, r, ".", ms=4); ax[1].axhline(0, color="k", lw=0.5)
    ax[1].set_xlabel("tid (år)"); ax[1].set_ylabel("residual")
    fig.tight_layout(); fig.savefig("uppgift3a.png", dpi=120)

    # b) noggrannhet: normalekvationer jämfört med QR för polynomanpassning
    print("Uppgift 3b: fel i koefficienterna för exakta data y = p(t) med kända koefficienter")
    print("  grad   cond(A)    normalekv.    QR (MGS)    numpy.lstsq")
    tt = np.linspace(0, 1, 100)
    for grad in [3, 6, 9, 12]:
        A = vandermonde(tt, grad)
        cex = np.ones(grad + 1)
        b = A @ cex
        fel = [np.linalg.norm(f(A, b) - cex) for f in (mk_normalekvationer, mk_qr)]
        fl = np.linalg.norm(np.linalg.lstsq(A, b, rcond=None)[0] - cex)
        print(f"  {grad:4d}  {np.linalg.cond(A):9.2e}  {fel[0]:11.2e}  {fel[1]:11.2e}  {fl:11.2e}")


if __name__ == "__main__":
    kontrollera_uppgift1()
    uppgift1_figur()
    kontrollera_uppgift2()
    uppgift2_ortogonalitet()
    kontrollera_uppgift3()
    uppgift3_kurvanpassning()
