# =============================================================================
# controllo_complex_scaling.py
# Controllo indipendente delle costanti nuove: E_R e Gamma calcolate con il
# complex scaling (stesso metodo di complex_scaling_passi.py), invece che con
# Numerov e il raccordo. Se il fit e' giusto, i due metodi danno gli stessi numeri.
#
# Uso:  python controllo_complex_scaling.py      (servono numpy e scipy; circa 20 s)
# Unita': energie in MeV, lunghezze in fm.
# =============================================================================
import numpy as np
import scipy.sparse as sp
from scipy.special import erf
from scipy.sparse.linalg import eigs

HBARC = 197.3269804
M_ALFA = 3727.379
ALFA_EM = 1.0 / 137.035999
R_ALFA = 1.44
H2M = HBARC**2 / M_ALFA                 # hbar^2 / (2 mu)
Z1Z2_E2 = 4.0 * ALFA_EM * HBARC


def V(z, p):
    """Potenziale in z = r e^{i theta}: nocciolo o buca (C1, Lambda0), termine NLO (C2, Lambda), Coulomb."""
    C1, L0, C2, L = p
    b, a = HBARC / L0, HBARC / L
    x2 = z**2 / a**2
    return (C1 * np.exp(-z**2 / (2 * b**2)) + C2 * (x2 - 3.0) * np.exp(-x2 / 2)
            + Z1Z2_E2 * erf(np.sqrt(3.0) * z / (2 * R_ALFA)) / z)


def risonanza(p, h, theta=0.4, R=300.0, sigma=0.0918):
    """E_R [keV] e Gamma [eV]: autovalore complesso E_R - i Gamma/2 dell'hamiltoniana ruotata."""
    N = int(round(R / h)) - 1
    z = h * np.arange(1, N + 1) * np.exp(1j * theta)
    uno = np.ones(N - 1)
    D2 = sp.diags([uno, -2 * np.ones(N), uno], [-1, 0, 1]) / h**2
    B = sp.diags([uno, 10 * np.ones(N), uno], [-1, 0, 1]) / 12.0
    A = (-H2M * np.exp(-2j * theta) * D2 + B @ sp.diags(V(z, p))).tocsc()
    E = eigs(A, k=8, M=B.tocsc(), sigma=sigma, which="LM", return_eigenvectors=False)
    # la risonanza e' l'autovalore quasi reale; gli altri sono il continuo ruotato
    candidati = E[(np.abs(E.imag) < 0.05 * E.real) & (E.real > 0)]
    e = candidati[np.argmin(np.abs(candidati.real - sigma))]
    return e.real * 1e3, -2.0 * e.imag * 1e6


SET = {                                   # (C1, Lambda0, C2, Lambda) in MeV
    "LO pubblicato":      (-12.538, 113.4, 0.0, 140.0),
    "NLO pubblicato":     (1.0e5, 443.851, -56.884, 140.0),
    "LO nuovo":           (-7.427196, 76.929, 0.0, 140.0),
    "NLO nuovo, L = 160": (1.0e5, 450.0, -73.56713, 160.0),
    "NLO nuovo, L = 170": (1.0e5, 375.0, -103.93395, 170.0),
    "NLO nuovo, L = 180": (1.0e5, 345.0, -153.60573, 180.0),
}

print("set                    E_R [keV]   Gamma [eV] con h = 0.01, 0.005 fm, e per h -> 0")
for nome, p in SET.items():
    E1, G1 = risonanza(p, 0.01)
    E2, G2 = risonanza(p, 0.005)
    G0 = G2 + (G2 - G1) / 15.0            # estrapolazione di Richardson (errore ~ h^4)
    print(f"{nome:20s}   {E2:8.4f}    {G1:.4f}  {G2:.4f}  {G0:.4f}")
print("(Numerov, da fit_costanti: 91.369/2.8614, 90.577/6.3379, 91.840/5.5700,")
print(" 91.840/5.7733, 91.840/5.7072, 91.840/5.6648)")
