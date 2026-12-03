# =============================================================================
# complex_scaling_passi.py
# Risonanza 0+ del 8Be (alfa-alfa, onda S) con il metodo del complex scaling
# Potenziale di Filandri et al., PRC 112, 044006 (2025), al LO e al NLO
# (stesse costanti e stessi parametri di alfa_alfa.py)
#
# Discretizzazione: Numerov "matriciale"
# (Pillai, Goglio, Walker, Am. J. Phys. 80, 1017 (2012)).
#
# Unita' di misura in tutto il file: energie in MeV, lunghezze in fm.
#
# Come in alfa_alfa.py: scegli l'ordine con ORDINE e accendi i passi con
# gli interruttori FAI_PASSO_... Ogni passo stampa valori di controllo con
# accanto il valore atteso.
#
# PIANO DEI PASSI
#   1. Numerov diventa una matrice (theta = 0, senza Coulomb)
#   2. Rotazione r -> r e^{i theta}: teorema ABC sullo stato legato
#   3. Con il Coulomb: lo spettro nel piano complesso e la risonanza isolata
#   4. E_R e Gamma dall'autovalore della risonanza, confronto con Numerov
#   5. Robustezza in theta, h, R (LO e NLO); l'errore di discretizzazione ruota con 4 theta
#   6. La funzione d'onda della risonanza: perche' la rotazione la rende normalizzabile
#   7. Sensibilita' ai parametri fisici (confronto con il passo 9 di alfa_alfa.py)
#   8. Ci sono altri poli? Ricerca degli autovalori che non dipendono da theta
# (25/11, sera: aggiunti 5 (e), la figura 5B, i controlli nei passi 3, 6 e 7 e il passo 8;
#  corretto il dizionario NUMEROV. Le righe nuove sono segnate con "# [25/11]".)
# =============================================================================


# -----------------------------------------------------------------------------
# LIBRERIE
# -----------------------------------------------------------------------------
import numpy as np

# erf accetta anche argomenti complessi: servira' dal passo 2, quando il
# potenziale sara' valutato in r e^{i theta}.
from scipy.special import erf

# scipy.sparse lavora con matrici "sparse": matrici quasi tutte di zeri, di
# cui il computer memorizza solo gli elementi diversi da zero.
# Le nostre matrici sono tridiagonali (solo diagonale principale e le due
# accanto): con N = 5000 punti una matrice piena avrebbe 25 milioni di
# elementi, la nostra ne ha circa 15 000.
import scipy.sparse as sp

# eigs trova ALCUNI autovalori di una matrice sparse (non tutti):
# quelli piu' vicini a un numero sigma scelto da noi. Vedi la nota al passo 1.
from scipy.sparse.linalg import eigs

# Nota: qui mpmath NON serve. Nel complex scaling non ci sono raccordi con
# le funzioni di Coulomb F0 e G0: e' uno dei vantaggi del metodo.
#Con il complex scaling ruoto la coordinata radiale in modo che l’onda uscente della risonanza decada a grande distanza.
#Posso così usare condizioni al contorno analoghe a quelle di uno stato legato e ricavare posizione e larghezza della risonanza dall’autovalore complesso dell’Hamiltoniana ruotata.


# -----------------------------------------------------------------------------
# SCELTE
# -----------------------------------------------------------------------------
ORDINE = "LO"              # "LO" oppure "NLO" (serve dal passo 4)

FAI_PASSO_1 = True        # Numerov matriciale: scatola e stato legato senza Coulomb
FAI_GRAFICO_1 = True      # grafico della funzione d'onda dello stato legato
FAI_PASSO_2 = True         # rotazione: potenziale complesso, teorema ABC, continuo ruotato
FAI_GRAFICO_2 = True      # spettro senza Coulomb nel piano complesso (theta = 0.2 e 0.4)
FAI_PASSO_3 = True         # con il Coulomb: dallo stato legato alla risonanza, spettro, dipendenza da R
FAI_FIGURA_3 = True       # spettro con il Coulomb (figure/cap4_cs_spettro.pdf)
FAI_PASSO_4 = True         # E_R e Gamma al LO e al NLO, confronto con Numerov
FAI_PASSO_5 = True         # robustezza in theta, R e h; valori estrapolati
FAI_FIGURA_5 = True       # E_R e Gamma in funzione di theta (figure/cap4_cs_theta.pdf)
FAI_FIGURA_5B = True      # [25/11] l'errore di discretizzazione ruota (figure/cap4_cs_errore.pdf)
FAI_PASSO_6 = True         # funzione d'onda della risonanza: ruotata contro theta = 0
FAI_FIGURA_6 = True       # figura della funzione d'onda (figure/cap4_cs_funzione_onda.pdf)
FAI_PASSO_7 = True         # sensibilita' ai parametri fisici (come passo 9 di alfa_alfa.py)
FAI_PASSO_8 = True        # [25/11] ci sono altri poli? (circa 20 s)
# -----------------------------------------------------------------------------
# COSTANTI FISICHE (identiche ad alfa_alfa.py)
# -----------------------------------------------------------------------------
HBARC = 197.3269804          # hbar*c [MeV fm]
M_ALFA = 3727.379            # massa della particella alfa [MeV]
ALFA_EM = 1.0 / 137.035999   # costante di struttura fine
R_ALFA = 1.44                # raggio del regolatore del Coulomb [fm]

H2M = HBARC**2 / M_ALFA      # hbar^2/(2 mu) = 10.4465 MeV fm^2
Z1Z2_E2 = 4.0 * ALFA_EM * HBARC   # 5.7599 MeV fm

# Risultati del Capitolo 4 (Numerov + raccordo), per il confronto al passo 4.
# [25/11] Gamma con 4 decimali, eq. (9) della prima parte (pendenza di cot(delta)):
# con 2.861 e 6.338 il confronto del passo 4 dava +1.8e-4 invece di +3.7e-5.
NUMEROV = {"LO": (91.369, 2.8614), "NLO": (90.577, 6.3379)}   # E_R [keV], Gamma [eV]

HBAR = 6.582119569e-22       # hbar [MeV s], per la vita media tau = hbar / Gamma

# -----------------------------------------------------------------------------
# PARAMETRI DEL POTENZIALE (come in alfa_alfa.py)
# -----------------------------------------------------------------------------
def imposta_ordine(ordine):
    """Imposta i parametri del potenziale per l'ordine "LO" o "NLO"."""
    global ORDINE, C1, LAMBDA0, C2, LAMBDA, A0, A
    if ordine == "LO":
        C1, LAMBDA0, C2, LAMBDA = -12.538, 113.4, 0.0, 140.0
    elif ordine == "NLO":
        C1, LAMBDA0, C2, LAMBDA = 1.0e5, 443.851, -56.884, 140.0
    else:
        raise ValueError(f"l'ordine deve essere 'LO' o 'NLO', non '{ordine}'")
    ORDINE = ordine
    A0 = HBARC / LAMBDA0     # 1.740 fm (LO), 0.4446 fm (NLO)
    A = HBARC / LAMBDA       # 1.4095 fm


imposta_ordine(ORDINE)


# -----------------------------------------------------------------------------
# IL POTENZIALE
# -----------------------------------------------------------------------------
# Stesse formule di alfa_alfa.py, con una differenza: l'argomento si chiama z
# e puo' essere un numero reale OPPURE complesso. Al passo 1 lo usiamo con
# z = r reale; dal passo 2 con z = r e^{i theta}.
# Per questo NON scriviamo np.asarray(z, dtype=float): toglierebbe la parte
# immaginaria.
#
# Il problema di r = 0 (lo 0/0 del Coulomb) che incontravo nel Numerov classico? Qui non c'e': nel Numerov
# matriciale le incognite sono solo i punti INTERNI r = h, 2h, ..., R - h.
# u(0) = 0 e u(R) = 0 sono condizioni al contorno e il potenziale in r = 0
# non viene mai calcolato. Agli estremi impongo le condizioni al contorno,
# nei punti interni invece l'equazione del moto. 

def V_coulomb(z):
    """Coulomb smussato 4 alfa hbar c erf(sqrt(3) z / 2 r_alfa) / z [MeV]."""
    return Z1Z2_E2 * erf(np.sqrt(3.0) * z / (2.0 * R_ALFA)) / z


def V_nucleare(z):
    """Parte nucleare: termine LO + termine NLO [MeV]."""
    termine_LO = C1 * np.exp(-z**2 / (2.0 * A0**2))
    x = z / A
    termine_NLO = C2 * (x**2 - 3.0) * np.exp(-x**2 / 2.0)
    return termine_LO + termine_NLO


def V_totale(z):
    """Coulomb smussato + nucleare [MeV]."""
    return V_coulomb(z) + V_nucleare(z)


# -----------------------------------------------------------------------------
# PASSO 1: NUMEROV DIVENTA UNA MATRICE
# -----------------------------------------------------------------------------
# Nel Capitolo 4 Numerov era una RICORRENZA: dati u(n-1) e u(n) si calcola
# u(n+1). Per u'' = f la formula di Numerov e'
#
#     u(n+1) - 2 u(n) + u(n-1) = (h^2/12) [ f(n+1) + 10 f(n) + f(n-1) ]      (1)
#
# (con f = Q u e' esattamente l'Eq. 4.3 del capitolo, solo riordinata).
#
# IDEA. Invece di usare la (1) per avanzare, la scriviamo per TUTTI i punti
# interni n = 1, ..., N contemporaneamente. Il membro di sinistra e' h^2 per
# la matrice D2, quello di destra e' h^2 per la matrice B applicata a f:
#
#     D2 = (1/h^2) tridiag(1, -2, 1),      B = (1/12) tridiag(1, 10, 1)
#
#     D2 u = B f                                                             (2)
#
# dove u = (u_1, ..., u_N) e' il vettore dei valori sulla griglia.
# Nell'equazione radiale u'' = (V - E) u / (hbar^2/2mu), quindi
# f = (V - E) u / (hbar^2/2mu). Sostituendo nella (2) e portando E a destra:
#
#     [ -(hbar^2/2mu) D2 + B V ] u = E B u                                   (3)
#
# con V = matrice diagonale con V(r_n) sulla diagonale.
# La (3) e' un problema agli autovalori GENERALIZZATO (A u = E B u, con B al
# posto dell'identita'). Gli autovalori E sono le energie, gli autovettori u
# le funzioni d'onda sulla griglia.
#
# CONDIZIONI AL CONTORNO. Nella prima riga (n = 1) compare u(0), nell'ultima
# (n = N) compare u(N+1) = u(R): mettendoli a zero quei termini spariscono,
# ed e' per questo che bastano matrici N x N. Fisicamente u(0) = 0 e' la
# regolarita'; u(R) = 0 equivale a chiudere il sistema in una scatola di
# raggio R. Per uno stato legato, che decade come e^{-kappa r}, va bene se R
# e' abbastanza grande. Per gli stati del continuo NO: in una scatola il
# continuo diventa una serie di livelli discreti. Il complex scaling
# (passo 2) risolve proprio questo.
#
# STESSA PRECISIONE DI NUMEROV. La (3) e' la ricorrenza (1) scritta in un
# altro modo, quindi l'errore e' ancora O(h^4). Il controllo (c) qui sotto lo
# mostra: l'autovalore della matrice coincide con l'energia per cui la
# ricorrenza di alfa_alfa.py, partita da u(0) = 0, arriva a u(R) = 0.
#
# PERCHE' eigs CON sigma (shift-invert). Con N ~ 5000 la matrice ha 5000
# autovalori, ma ce ne servono uno o pochi. eigs(A, M=B, sigma=s) risolve il
# problema per la matrice (A - s B)^{-1} B, i cui autovalori sono 1/(E - s):
# i piu' grandi corrispondono alle E piu' vicine a s, e il metodo iterativo
# (Arnoldi) li trova per primi. Basta un'idea di dove cercare (s = -2.1 MeV
# per lo stato legato, s = 0.09 MeV per la risonanza al passo 4).
#
# NOTA. La matrice A = -(hbar^2/2mu) D2 + B V NON e' simmetrica (B V non lo
# e'), per questo usiamo eigs e non eigsh (che e' per matrici simmetriche).
# A theta = 0 gli autovalori sono comunque reali: D2 e B commutano, quindi
# B^{-1} A = -(hbar^2/2mu) B^{-1} D2 + V e' simmetrica. eigs li restituisce
# lo stesso come numeri complessi, con parte immaginaria ~0.

def griglia_interna(h, R):
    """Punti interni r = h, 2h, ..., R - h [fm] (gli estremi 0 e R sono esclusi)."""
    N = int(round(R / h)) - 1
    return h * np.arange(1, N + 1)#h,2h,3h,...


def matrici_numerov(N, h):
    """Le matrici sparse D2 e B (N x N) del Numerov matriciale."""
    uno = np.ones(N - 1)              # le due diagonali accanto alla principale
    # sp.diags([d_sotto, d_principale, d_sopra], [-1, 0, 1]) costruisce una
    # matrice tridiagonale: -1, 0, +1 dicono dove va ciascuna diagonale.
    D2 = sp.diags([uno, -2.0 * np.ones(N), uno], [-1, 0, 1]) / h**2
    B = sp.diags([uno, 10.0 * np.ones(N), uno], [-1, 0, 1]) / 12.0
    return D2, B


def hamiltoniana(V_funzione, h, R, theta=0.0):
    """Le matrici A e B del problema A u = E B u, Eq. (3).
    V_funzione: funzione del potenziale (es. V_nucleare, V_totale).
    theta: angolo di rotazione [rad]. Al passo 1 theta = 0, quindi z = r e il
    fattore exp(-2 i theta) vale 1: e' la (3) cosi' come scritta sopra.
    Dal passo 2 theta > 0 (il significato lo vedremo li')."""
    r = griglia_interna(h, R)
    z = r * np.exp(1j * theta)        # 1j = unita' immaginaria; a theta = 0, z = r
    D2, B = matrici_numerov(len(r), h)
    V = sp.diags(V_funzione(z))       # matrice diagonale con V(z_n) sulla diagonale
    # "@" e' il prodotto tra matrici (B @ V = B per V); "*" per un numero
    # moltiplica tutti gli elementi.
    A = -H2M * np.exp(-2j * theta) * D2 + B @ V
    # .tocsc() converte nel formato sparse che eigs usa piu' velocemente.
    return r, A.tocsc(), B.tocsc()


def autovalori(V_funzione, h, R, sigma, k=1, theta=0.0, vettori=False):
    """I k autovalori del problema (3) piu' vicini a sigma [MeV], ordinati per
    distanza da sigma. Con vettori=True restituisce anche r e gli autovettori
    (una colonna per autovalore)."""
    r, A, B = hamiltoniana(V_funzione, h, R, theta)
    if vettori:
        E, U = eigs(A, k=k, M=B, sigma=sigma, which="LM")
    else:
        E = eigs(A, k=k, M=B, sigma=sigma, which="LM", return_eigenvectors=False)
    # np.argsort da' l'ordine degli indici che mette in fila i valori.
    ordine = np.argsort(np.abs(E - sigma))
    if vettori:
        return E[ordine], r, U[:, ordine]
    return E[ordine]


def numerov_avanti(Q, h, u0, u1):
    """La ricorrenza di Numerov di alfa_alfa.py (passo 2), copiata identica.
    Serve solo per il controllo (c)."""
    N = len(Q)
    u = np.zeros(N)
    u[0], u[1] = u0, u1
    for n in range(1, N - 1):
        numeratore = (2.0 * (1.0 + 5.0 * h**2 * Q[n] / 12.0) * u[n]
                      - (1.0 - h**2 * Q[n - 1] / 12.0) * u[n - 1])
        u[n + 1] = numeratore / (1.0 - h**2 * Q[n + 1] / 12.0)
    return u


def stato_legato_ricorrenza(h, R, E_basso, E_alto):
    """Energia dello stato legato con la RICORRENZA: si cerca, con la
    bisezione, l'energia per cui u(R) = 0 partendo da u(0) = 0, u(h) = h."""
    griglia = np.arange(int(round(R / h)) + 1) * h
    V = V_nucleare(griglia)           # qui r = 0 e' incluso: la gaussiana li' e' finita
    def u_in_R(E):
        return numerov_avanti((V - E) / H2M, h, 0.0, h)[-1]
    a, b = E_basso, E_alto
    fa = u_in_R(a)
    for n in range(60):               # 60 dimezzamenti: intervallo / 2^60 ~ 1e-19
        m = 0.5 * (a + b)
        fm = u_in_R(m)
        if np.sign(fm) == np.sign(fa):
            a, fa = m, fm
        else:
            b = m
    return 0.5 * (a + b)


if FAI_PASSO_1:
    print("=" * 66)
    print("PASSO 1 - Numerov matriciale, theta = 0, senza Coulomb")
    print("=" * 66)

    # (a) PARTICELLA IN UNA SCATOLA: V = 0, u(0) = u(R) = 0.
    # Soluzioni esatte u = sin(n pi r / R), energie E_n = (hbar^2/2mu) (n pi / R)^2.
    # E' l'analogo del test della particella libera di alfa_alfa.py:
    # dimezzando h l'errore deve calare di 2^4 = 16 volte.
    R_scatola = 10.0
    esatte = H2M * (np.arange(1, 6) * np.pi / R_scatola)**2
    print(f"(a) Scatola R = {R_scatola:.0f} fm, V = 0. Energie esatte [MeV]:")
    print("    " + "  ".join(f"{E:.6f}" for E in esatte))
    print("    (atteso 1.031025  4.124099  9.279224  16.496398  25.775621)")
    print("    errore sul 5o livello:")
    errore_precedente = None
    for h_test in [0.1, 0.05, 0.025]:
        # "lambda z: 0.0 * z" e' il potenziale nullo (0.0 * z da' un array di
        # zeri della stessa lunghezza di z).
        E = autovalori(lambda z: 0.0 * z, h_test, R_scatola, sigma=0.0, k=5)
        E = np.sort(E.real)           # in ordine crescente: E[4] e' il 5o livello
        errore = abs(E[4] - esatte[4])
        testo = f"    h = {h_test:.3f} fm:  E_5 = {E[4]:.8f} MeV,  errore = {errore:.2e}"
        if errore_precedente is not None:
            testo += f",  rapporto = {errore_precedente / errore:.1f}  (atteso 16)"
        print(testo)
        errore_precedente = errore
    print("    (atteso errore 6.54e-05, 4.09e-06, 2.55e-07)")

    # (b) STATO LEGATO DELLA SOLA GAUSSIANA LO (senza Coulomb).
    # La buca LO da sola lega le due alfa. Il Coulomb (passo 3) spingera'
    # questo livello sopra la soglia: diventera' la risonanza a +91 keV.
    imposta_ordine("LO")
    print("(b) Gaussiana LO senza Coulomb, R = 50 fm:")
    E_precedente, differenza_precedente = None, None
    for h_test in [0.08, 0.04, 0.02, 0.01]:
        E = autovalori(V_nucleare, h_test, 50.0, sigma=-2.1)[0]
        testo = f"    h = {h_test:.2f} fm:  E = {E.real:.10f} MeV  (Im E = {E.imag:+.0e})"
        if E_precedente is not None:
            differenza = E.real - E_precedente
            testo += f"   variazione {differenza:+.2e}"
            if differenza_precedente is not None:
                testo += f", rapporto {differenza_precedente / differenza:.1f}"
            differenza_precedente = differenza
        print(testo)
        E_precedente = E.real
    print("    (atteso -2.1467170762 a h = 0.01; rapporto delle variazioni circa 16)")
    print("    dipendenza da R (h = 0.01 fm):")
    for R_test in [20.0, 30.0, 50.0]:
        E = autovalori(V_nucleare, 0.01, R_test, sigma=-2.1)[0]
        print(f"    R = {R_test:.0f} fm:  E = {E.real:.10f} MeV")
    print("    (atteso -2.1467165164, -2.1467170762, -2.1467170762: lo stato")
    print("     decade come exp(-kappa r), kappa = 0.453 fm^-1, e a 30 fm non sente piu' la parete)")

    # (c) MATRICE E RICORRENZA DANNO LO STESSO NUMERO.
    E_matrice = autovalori(V_nucleare, 0.01, 50.0, sigma=-2.1)[0].real
    E_ricorrenza = stato_legato_ricorrenza(0.01, 50.0, -2.2, -2.1)
    print("(c) Stesso h = 0.01 fm e R = 50 fm, due modi:")
    print(f"    autovalore della matrice:        E = {E_matrice:.12f} MeV")
    print(f"    ricorrenza + bisezione su u(R):  E = {E_ricorrenza:.12f} MeV")
    print(f"    differenza = {abs(E_matrice - E_ricorrenza):.0e} MeV"
          "   (atteso ~1e-11: solo arrotondamento)")


if FAI_GRAFICO_1:
    import matplotlib.pyplot as plt
    imposta_ordine("LO")
    E, r_g, U = autovalori(V_nucleare, 0.01, 30.0, sigma=-2.1, vettori=True)
    u = U[:, 0].real                   # a theta = 0 l'autovettore e' reale
    u = u / np.sqrt(np.sum(u**2) * 0.01)   # normalizzazione: integrale di u^2 = 1
    if u[np.argmax(np.abs(u))] < 0:    # eigs sceglie il segno a caso:
        u = -u                         # lo fissiamo positivo
    kappa = np.sqrt(-E[0].real / H2M)
    plt.plot(r_g, u, label=f"stato legato, E = {E[0].real:.4f} MeV")
    # Coda asintotica attesa: proporzionale a exp(-kappa r), raccordata a 10 fm.
    i10 = int(round(10.0 / 0.01)) - 1
    plt.plot(r_g, u[i10] * np.exp(-kappa * (r_g - r_g[i10])), "--",
             label=r"$\propto e^{-\kappa r}$")
    plt.xlabel("r [fm]")
    plt.ylabel("u(r)  [fm$^{-1/2}$]")
    plt.ylim(-0.05, 0.8)
    plt.legend()
    plt.show()

# -----------------------------------------------------------------------------
# PASSO 2: LA ROTAZIONE r -> r e^{i theta}
# -----------------------------------------------------------------------------
# PERCHE' SERVE. Una risonanza e' una soluzione con SOLA ONDA USCENTE
# (funzione di Gamow): per r grande
#
#     u(r) ~ G0 + i F0 ~ exp[ +i (k r - eta ln(2 k r) + ...) ]
#
# con energia complessa E = E_R - i Gamma/2. Allora anche k e' complesso:
# k = |k| e^{-i phi}, con phi ~ Gamma / (4 E_R) ~ 1e-5 per il 8Be. Il modulo
#
#     |e^{i k r}| = e^{|k| sin(phi) r}
#
# CRESCE con r: la funzione di Gamow non e' normalizzabile e nella scatola
# del passo 1 non puo' comparire come autovalore.
#
# LA ROTAZIONE. Scriviamo r = rho e^{i theta}, con rho reale (la nostra
# griglia h, 2h, ..., R - h). Allora
#
#     |e^{i k r}|  = e^{-|k| rho sin(theta - phi)}   -> DECADE se theta > phi
#     |e^{-i k r}| = e^{+|k| rho sin(theta + phi)}   -> l'onda entrante CRESCE
#
# Imporre u = 0 lontano lungo la retta ruotata scarta l'onda entrante e
# lascia solo quella uscente. E' la stessa informazione che nel Capitolo 4
# ricavavamo raccordando u con F0 e G0, ma qui la da' la condizione al
# contorno da sola: non serve conoscere la forma asintotica. Il termine
# eta ln(2kr) del Coulomb cambia solo la FASE (e' un fattore r^{+-i eta}), non
# l'andamento esponenziale: la conclusione resta la stessa. Ecco perche' il
# complex scaling non ha bisogno di F0, G0 e di mpmath.
#
# L'EQUAZIONE RUOTATA. Con r = rho e^{i theta} si ha d/dr = e^{-i theta} d/drho:
#
#     -(hbar^2/2mu) e^{-2 i theta} u''(rho) + V(rho e^{i theta}) u = E u
#
# Nel codice cambiano solo due cose, gia' pronte in hamiltoniana():
# il potenziale si calcola in z = rho e^{i theta} e D2 e' moltiplicata per
# e^{-2 i theta}. La matrice diventa complessa (e non hermitiana): i suoi
# autovalori possono essere complessi.
#
# TEOREMA ABC (Aguilar, Balslev, Combes):
#   - gli stati legati NON cambiano: restano autovalori reali       -> (b)
#   - il continuo ruota sulla retta arg E = -2 theta                -> (c)
#     (E = (hbar^2/2mu) k^2 con k = |k| e^{-i theta})
#   - le risonanze con |arg E| < 2 theta compaiono come autovalori
#     isolati E_R - i Gamma/2, indipendenti da theta                -> passi 3 e 4
#
# CONDIZIONE SUL POTENZIALE. V(z) deve essere analitico e comportarsi bene
# lungo tutta la retta ruotata:
#   - gaussiana: |exp(-z^2/2a^2)| = exp(-rho^2 cos(2 theta) / 2a^2)
#     decade solo se cos(2 theta) > 0, cioe' theta < pi/4;
#   - Coulomb smussato: erf(c z) -> 1 (quindi V -> 5.76/z) solo se theta < pi/4;
#     oltre, erf(c z) ~ exp(-c^2 z^2) esplode come la gaussiana.
# Quindi per il nostro potenziale 0 < theta < pi/4 = 0.785.          -> (a)

def scatola_nulla(z):
    """Potenziale nullo (particella libera nella scatola)."""
    return 0.0 * z


if FAI_PASSO_2:
    print("=" * 66)
    print("PASSO 2 - rotazione r -> r e^{i theta}, senza Coulomb")
    print("=" * 66)
    imposta_ordine("LO")

    # (a) IL POTENZIALE SULLA RETTA RUOTATA, a rho = 20 fm.
    # Sull'asse reale (theta = 0) deve dare gli stessi numeri di alfa_alfa.py.
    V10 = V_totale(10.0 + 0.0j)
    print(f"(a) theta = 0: V_totale(10 fm) = {V10.real:.4f} {V10.imag:+.0e}i MeV"
          "   (atteso 0.5760, come alfa_alfa.py)")
    print("    rho = 20 fm:   theta    |V_nucleare|     |V_coulomb|")
    for th in [0.0, 0.3, 0.6, 0.75, 0.8, 0.9]:
        z = 20.0 * np.exp(1j * th)
        print(f"                  {th:4.2f}    {abs(V_nucleare(z)):10.2e}    {abs(V_coulomb(z)):10.2e}")
    print("    (atteso: per theta < pi/4 = 0.785 la gaussiana e' trascurabile e il")
    print("     Coulomb vale 5.76/20 = 0.288 MeV; oltre pi/4 entrambi esplodono:")
    print("     a theta = 0.9 gaussiana 4e7 MeV, Coulomb 3e12 MeV)")

    # (b) TEOREMA ABC SULLO STATO LEGATO: E non deve dipendere da theta.
    print("(b) Stato legato della gaussiana LO, h = 0.01 fm, R = 50 fm:")
    for th in [0.0, 0.2, 0.4, 0.6, 0.7]:
        E = autovalori(V_nucleare, 0.01, 50.0, sigma=-2.1, theta=th)[0]
        print(f"    theta = {th:.1f}:  E = {E.real:.10f} {E.imag:+.1e}i MeV")
    print("    (atteso -2.146717076 per ogni theta, |Im E| sotto 1e-9 MeV;")
    print("     le differenze di 1e-10 sono l'errore O(h^4) del passo 1)")
    # [25/11] Anche la parte immaginaria e' l'errore O(h^4): sulla griglia ruotata
    # l'errore c h^4 della griglia reale diventa c h^4 e^{4 i theta} (passo 5 (e)).
    # Qui c h^4 = [E(0.02) - E(0.01)]/15 = -1.07e-10 MeV (passo 1 (b)), quindi
    # Im E = -1.07e-10 sin(4 theta): -7.7e-11, -1.07e-10, -7.2e-11, -3.6e-11 MeV
    # a theta = 0.2, 0.4, 0.6, 0.7, contro -7.5e-11, -1.1e-10, -7.0e-11, -3.5e-11
    # stampati (c e' noto solo al 3%: le energie hanno dieci decimali).

    # (c) IL CONTINUO RUOTA. Cerchiamo i livelli vicini a sigma = 0.5 e^{-2 i theta},
    # cioe' sulla retta arg E = -2 theta, e guardiamo arg E / theta (atteso -2).
    th = 0.3
    sigma_retta = 0.5 * np.exp(-2j * th)
    print(f"(c) Continuo discretizzato, theta = {th}: arg(E)/theta (atteso -2)")
    E = autovalori(scatola_nulla, 0.02, 50.0, sigma=sigma_retta, k=1, theta=th)[0]
    print(f"    V = 0,        R =  50 fm:  E = {E.real:.4f} {E.imag:+.4f}i MeV,"
          f"  arg(E)/theta = {np.angle(E) / th:.5f}")
    for R_test in [50.0, 100.0, 200.0, 400.0]:
        E = autovalori(V_nucleare, 0.02, R_test, sigma=sigma_retta, k=1, theta=th)[0]
        print(f"    gaussiana LO, R = {R_test:3.0f} fm:  E = {E.real:.4f} {E.imag:+.4f}i MeV,"
              f"  arg(E)/theta = {np.angle(E) / th:.5f}")
    print("    (atteso: V = 0 esattamente -2; con la gaussiana -2.135, -2.063,")
    print("     -2.031, -2.016: lo scarto da -2 si dimezza raddoppiando R)")
    # PERCHE' LO SCARTO VA COME 1/R. Nella scatola i livelli soddisfano circa
    # k R e^{i theta} + delta(k) = n pi. A bassa energia delta ~ -k a_s (a_s =
    # lunghezza di scattering, positiva perche' c'e' uno stato legato), quindi
    # k (R e^{i theta} - a_s) = n pi: la fase di k si sposta di ~ a_s sin(theta)/R.
    # E' un effetto della scatola finita, non del metodo: per R -> infinito il
    # continuo sta esattamente sulla retta. Per noi conta che la risonanza
    # (passo 3) NON segue questa regola: non sta sulla retta e non dipende da R.


if FAI_GRAFICO_2:
    import matplotlib.pyplot as plt
    imposta_ordine("LO")
    fig, ax = plt.subplots(figsize=(6.3, 4.2))
    for th, colore in [(0.2, "#7a7a7a"), (0.4, "#1f5fa8")]:
        # Tre centri di ricerca lungo la retta, 15 autovalori ciascuno, piu'
        # lo stato legato. np.unique toglie i doppioni (punti trovati due volte).
        E = np.concatenate([autovalori(V_nucleare, 0.02, 100.0, sigma=s * np.exp(-2j * th),
                                       k=15, theta=th) for s in [0.3, 1.0, 2.0]])
        E = np.unique(np.round(E, 10))
        E_legato = autovalori(V_nucleare, 0.02, 100.0, sigma=-2.1, theta=th)[0]
        ax.plot(E.real, E.imag, "o", ms=3.5, mfc="white", mec=colore,
                label=rf"$\theta = {th}$")
        ax.plot(E_legato.real, E_legato.imag, "o", ms=6, color=colore)
        x = np.linspace(0.0, 3.0, 50)
        ax.plot(x, -np.tan(2 * th) * x, color=colore, lw=0.8, ls=":")   # Im E = -tan(2 theta) Re E
    ax.annotate("stato legato\n(fermo)", xy=(-2.147, 0.0), xytext=(-2.0, -1.2),
                fontsize=8, arrowprops=dict(arrowstyle="->", linewidth=0.8))
    ax.axhline(0.0, color="#bbbbbb", lw=0.8, zorder=0)
    ax.axvline(0.0, color="#bbbbbb", lw=0.8, zorder=0)
    ax.set_xlim(-2.5, 3.0)
    ax.set_ylim(-2.5, 0.3)
    ax.set_xlabel(r"Re $E$ [MeV]")
    ax.set_ylabel(r"Im $E$ [MeV]")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, loc="lower left")
    fig.tight_layout()
    plt.show()

# -----------------------------------------------------------------------------
# PASSO 3: CON IL COULOMB - LA RISONANZA NEL PIANO COMPLESSO
# -----------------------------------------------------------------------------
# Ora usiamo il potenziale completo V_totale (Coulomb smussato + gaussiana LO).
#
# (a) DALLO STATO LEGATO ALLA RISONANZA. Moltiplichiamo il Coulomb per un
#     parametro lam e lo accendiamo piano piano, da lam = 0 (passo 2: stato
#     legato a -2.147 MeV) a lam = 1 (potenziale vero). Il livello sale; quando
#     supera la soglia E = 0 puo' "uscire" attraversando la barriera e diventa
#     una risonanza: compare la parte immaginaria Im E = -Gamma/2.
#     A ogni lam cerchiamo vicino all'autovalore trovato al lam precedente
#     (sigma = E precedente): cosi' seguiamo sempre lo stesso livello.
#
# (b) COME SI RICONOSCE LA RISONANZA. Vicino a 91 keV la matrice ha anche
#     molti livelli del continuo discretizzato. La risonanza e' quello con
#     |Im E| piu' piccolo: Gamma/2 ~ 1e-6 MeV, mentre il continuo ha
#     Im E ~ -(0.01 - 0.1) MeV. In altre parole arg E ~ 0 per la risonanza e
#     arg E tra -theta e -2 theta per il continuo.
#
#     PERCHE' TRA -theta E -2 theta (e non esattamente -2 theta come al passo 2)?
#     Nell'Hamiltoniana ruotata l'energia cinetica e' moltiplicata per
#     e^{-2 i theta}, il Coulomb per e^{-i theta} (perche' 1/z = e^{-i theta}/rho).
#     Senza Coulomb, lontano dalla buca resta solo la cinetica e arg E = -2 theta.
#     Con il Coulomb, nella scatola un livello del continuo a bassa energia
#     "vede" anche il Coulomb, che pesa quanto la cinetica fino al punto di
#     inversione r_t = 5.76 MeV fm / E (63 fm a 91 keV): la sua fase sta tra
#     -theta e -2 theta, e si avvicina a -2 theta solo per R -> infinito.
#     E' il motivo per cui il continuo coulombiano converge lentamente con R.
#     Alla risonanza questo non importa: non e' un livello della scatola.
#
# (c) LA RISONANZA NON DIPENDE DA R (e da theta). I livelli del continuo
#     dipendono dalla scatola: cambiando R si spostano. La risonanza no.

def potenziale_con_lam(lam):
    """Restituisce la FUNZIONE z -> V_nucleare(z) + lam * V_coulomb(z).
    In Python una funzione puo' restituire un'altra funzione: qui "V" e'
    costruita con il valore di lam scelto e poi passata ad autovalori()."""
    def V(z):
        return V_nucleare(z) + lam * V_coulomb(z)
    return V


def autovalore_risonanza(V_funzione, h, R, theta, sigma=0.0914, k=6):
    """Tra i k autovalori piu' vicini a sigma, quello con |Im E| piu' piccolo
    (la risonanza, o lo stato legato se E < 0). Restituisce un numero complesso [MeV]."""
    E = autovalori(V_funzione, h, R, sigma=sigma, k=k, theta=theta)
    return E[np.argmin(np.abs(E.imag))]


if FAI_PASSO_3:
    print("=" * 66)
    print("PASSO 3 - con il Coulomb: la risonanza nel piano complesso (LO)")
    print("=" * 66)
    imposta_ordine("LO")

    # (a) Accensione del Coulomb, theta = 0.4, h = 0.01 fm, R = 300 fm.
    print("(a) Coulomb moltiplicato per lam, theta = 0.4:")
    print("     lam      Re E [MeV]      Gamma = -2 Im E")
    E_prec = -2.1
    per_gamow = {}                    # [25/11] autovalori per il controllo qui sotto
    for lam in [0.0, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 0.96, 0.98, 0.99, 1.0]:
        E = autovalore_risonanza(potenziale_con_lam(lam), 0.01, 300.0, 0.4, sigma=E_prec)
        print(f"    {lam:4.2f}    {E.real:+.7f}     {-2 * E.imag * 1e6:10.3e} eV")
        E_prec = E
        per_gamow[lam] = E
    print("    (atteso: Re E da -2.1467 a +0.0914 MeV, passa lo zero tra 0.95 e 0.96;")
    print("     fino a lam = 0.96 Gamma ~ 1e-4 eV: non e' una larghezza ma l'errore O(h^4),")
    print("     ruotato di 4 theta (Im E ~ 1e-10 MeV, come al passo 2; vedi passo 5 (e));")
    print("     poi 8.2e-3 eV a 0.98, 0.29 eV a 0.99, 2.861 eV a 1.00)")
    # La crescita rapidissima di Gamma con E e' il fattore di Gamow: piu' il
    # livello sta in basso, piu' la barriera e' spessa e la penetrabilita' piccola.
    # [25/11] CONTROLLO QUANTITATIVO (Cap. 2, eq. (48); Cap. 3, eq. (22)):
    # Gamma ~ k C_eta^2 / |r0~| e k C_eta^2 = 2 pi (lam k_C) / (exp(2 pi eta) - 1),
    # con eta = lam k_C / k: moltiplicare il Coulomb per lam moltiplica k_C per lam.
    # Trascurando il cambiamento di r0~ con lam, Gamma ~ lam / (exp(2 pi eta) - 1).
    k_C = Z1Z2_E2 / (2.0 * H2M)       # 1/k_C = 3.627 fm, raggio di Bohr
    def fattore_gamow(lam, E):
        eta = lam * k_C / np.sqrt(E.real / H2M)
        return lam / np.expm1(2.0 * np.pi * eta)
    for lam in [0.98, 0.99]:
        calcolato = per_gamow[1.0].imag / per_gamow[lam].imag
        previsto = fattore_gamow(1.0, per_gamow[1.0]) / fattore_gamow(lam, per_gamow[lam])
        print(f"    Gamma(1)/Gamma({lam}) = {calcolato:6.2f},  previsto dal fattore di Gamow: {previsto:6.2f}")
    print("    (atteso circa 347.3 contro 350.90 e 9.76 contro 9.74: accordo entro l'1%.")
    print("     L'ultima cifra di 347.3 cambia un po' da un'esecuzione all'altra: eigs parte da un")
    print("     vettore casuale, e a lam = 0.98 Im E vale solo 4e-9 MeV)")

    # (b) Lo spettro vicino a 91 keV per due angoli.
    for th in [0.2, 0.4]:
        E = autovalori(V_totale, 0.01, 300.0, sigma=0.0914, k=6, theta=th)
        E = E[np.argsort(E.real)]          # in ordine di Re E crescente
        print(f"(b) theta = {th}: i 6 autovalori piu' vicini a 0.0914 MeV")
        for e in E:
            nota = "   <- risonanza" if abs(e.imag) < 1e-4 else ""
            print(f"    E = {e.real:.7f} {e.imag:+.4e}i MeV,  arg(E)/theta = {np.angle(e) / th:+.5f}{nota}")
    print("    (atteso: risonanza 0.0913689 -1.43e-06i a ENTRAMBI gli angoli,")
    print("     arg(E)/theta = -8e-5 e -4e-5, cioe' arg E = -Gamma/(2 E_R) = -1.6e-5 rad;")
    print("     il continuo ha arg(E)/theta tra -1.2 e -1.6, non -2: vedi il commento (b))")

    # (c) Dipendenza dalla scatola, theta = 0.4.
    print("(c) theta = 0.4, h = 0.01 fm: risonanza e livello del continuo piu' vicino")
    for R_test in [150.0, 300.0, 600.0]:
        E = autovalori(V_totale, 0.01, R_test, sigma=0.0914, k=6, theta=0.4)
        i_ris = np.argmin(np.abs(E.imag))
        risonanza = E[i_ris]
        continuo = np.delete(E, i_ris)       # tutti gli altri
        vicino = continuo[np.argmin(np.abs(continuo - risonanza))]
        print(f"    R = {R_test:3.0f} fm:  risonanza {risonanza.real:.8f} {risonanza.imag:+.5e}i,"
              f"   continuo {vicino.real:.4f} {vicino.imag:+.4f}i")
    print("    (atteso: Re E identica in tutte le cifre; Im E uguale a 300 e 600 fm, a 150 fm")
    print("     differisce di 4e-4 in valore relativo; il continuo invece si sposta di qualche centesimo di MeV)")
    # Perche' a R = 150 fm Im E cambia un po': la coda della funzione di Gamow
    # ruotata decade come exp(-k rho sin(theta)), con k = 0.0935 fm^-1 a 91 keV.
    # A theta = 0.4 e rho = 150 fm vale exp(-5.5) ~ 4e-3: la parete u(R) = 0
    # taglia ancora un pezzetto di coda. Lo studieremo per bene al passo 5.


if FAI_FIGURA_3:
    import os
    import matplotlib.pyplot as plt
    print("Figura dello spettro con il Coulomb (pochi secondi)...")
    imposta_ordine("LO")
    fig, ax = plt.subplots(figsize=(6.3, 4.2))
    for th, colore in [(0.2, "#7a7a7a"), (0.4, "#1f5fa8")]:
        # h = 0.02 fm basta per il disegno; piu' centri di ricerca per coprire la finestra.
        E = np.concatenate([autovalori(V_totale, 0.02, 300.0, sigma=s, k=25, theta=th)
                            for s in [0.05, 0.2, 0.4, 0.6]])
        E = np.unique(np.round(E, 10))
        continuo = E[np.abs(E.imag) > 1e-4]
        ax.plot(continuo.real, continuo.imag, "o", ms=3.5, mfc="white", mec=colore,
                label=rf"continuo, $\theta = {th}$")
        x = np.linspace(0.0, 0.8, 50)
        ax.plot(x, -np.tan(2 * th) * x, color=colore, lw=0.8, ls=":")   # retta arg E = -2 theta
    E_ris = autovalore_risonanza(V_totale, 0.01, 300.0, 0.4)
    ax.plot(E_ris.real, E_ris.imag, "*", ms=13, color="#c0392b",
            label=rf"risonanza: $E_R = {E_ris.real * 1e3:.3f}$ keV, "
                  rf"$\Gamma = {-2 * E_ris.imag * 1e6:.2f}$ eV")
    ax.axhline(0.0, color="#bbbbbb", lw=0.8, zorder=0)
    ax.set_xlim(0.0, 0.6)
    ax.set_ylim(-0.45, 0.03)
    ax.set_xlabel(r"Re $E$ [MeV]")
    ax.set_ylabel(r"Im $E$ [MeV]")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout()
    os.makedirs("figure", exist_ok=True)
    fig.savefig("figure/cap4_cs_spettro.pdf")
    print("  salvata figure/cap4_cs_spettro.pdf")
    plt.show()

    # -----------------------------------------------------------------------------
# PASSO 4: E_R E GAMMA DALL'AUTOVALORE, CONFRONTO CON NUMEROV
# -----------------------------------------------------------------------------
# L'autovalore della risonanza e' E = E_R - i Gamma/2, quindi
#
#     E_R = Re E,        Gamma = -2 Im E,        tau = hbar / Gamma
#
# Un solo problema agli autovalori al posto di: integrazione di Numerov,
# raccordo con F0 e G0, scansione + bisezione per E_R, derivata di cot(delta)
# per Gamma (passi 2-7 di alfa_alfa.py). In piu' non serve scegliere un passo
# dE per la derivata: Gamma esce direttamente.
#
# Parametri di riferimento: theta = 0.4, h = 0.01 fm, R = 300 fm.
#   - theta = 0.4 sta al centro della finestra in cui il NLO e' stabile (passo 5);
#   - R = 300 fm: la coda della funzione di Gamow ruotata, exp(-k rho sin theta)
#     con k = 0.0935 fm^-1, a 300 fm vale exp(-10.9) ~ 2e-5 (passo 5);
#   - h = 0.01 fm come nel Capitolo 4. N = 29 999 punti interni.

THETA_RIF, H_RIF, R_RIF = 0.4, 0.01, 300.0


def risonanza_cs(ordine, theta=THETA_RIF, h=H_RIF, R=R_RIF):
    """E_R [MeV] e Gamma [MeV] della risonanza con il complex scaling."""
    imposta_ordine(ordine)
    E = autovalore_risonanza(V_totale, h, R, theta)
    return E.real, -2.0 * E.imag


if FAI_PASSO_4:
    import time                       # per misurare il tempo di calcolo
    print("=" * 66)
    print(f"PASSO 4 - E_R e Gamma, theta = {THETA_RIF}, h = {H_RIF} fm, R = {R_RIF:.0f} fm")
    print("=" * 66)
    ordine_iniziale = ORDINE
    risultati = {}                    # li teniamo per il rapporto NLO/LO
    for ordine in ["LO", "NLO"]:
        t0 = time.perf_counter()      # orologio prima del calcolo [s]
        E_R, Gamma = risonanza_cs(ordine)
        durata = time.perf_counter() - t0
        risultati[ordine] = (E_R, Gamma)
        ER_num, G_num = NUMEROV[ordine]
        print(f"{ordine}:  E_R = {E_R * 1e3:.6f} keV,  Gamma = {Gamma * 1e6:.5f} eV,"
              f"  tau = {HBAR / Gamma:.2e} s   ({durata:.2f} s di calcolo)")
        print(f"      Numerov: E_R = {ER_num:.3f} keV, Gamma = {G_num:.4f} eV"
              f"  ->  Delta E_R = {(E_R * 1e3 - ER_num) * 1e3:+.2f} eV,"
              f"  Delta Gamma / Gamma = {Gamma * 1e6 / G_num - 1:+.1e}")
    imposta_ordine(ordine_iniziale)
    print("(atteso LO  91.368938 keV, 2.86151 eV, tau 2.30e-16 s;")
    print("        NLO 90.576897 keV, 6.33875 eV, tau 1.04e-16 s;")
    print(" Delta E_R entro l'arrotondamento di Numerov (0.5 eV); Delta Gamma / Gamma")
    print(" +4e-5 al LO e +1.3e-4 al NLO: e' l'errore O(h^4), vedi passo 5 (c))")
    rapporto = risultati["NLO"][1] / risultati["LO"][1]
    print(f"Gamma(NLO) / Gamma(LO) = {rapporto:.3f}   (atteso 2.215, come con Numerov)")


# -----------------------------------------------------------------------------
# PASSO 5: ROBUSTEZZA IN theta, R E h
# -----------------------------------------------------------------------------
# Nel complex scaling ci sono tre scelte numeriche. Per ciascuna sappiamo
# che cosa ci si aspetta:
#
# (a) theta. Il teorema ABC dice che l'autovalore esatto NON dipende da theta.
#     Il risultato numerico si', per due motivi opposti:
#     - theta piccolo: la coda della funzione di Gamow ruotata decade come
#       exp(-k rho sin theta); se a rho = R non e' ancora trascurabile, la
#       parete u(R) = 0 la taglia e Gamma cambia. Rimedio: R piu' grande (b).
#       Regola pratica dai numeri qui sotto: k R sin(theta) >~ 10.
#     - theta vicino a pi/4: il potenziale ruotato peggiora (passo 2, (a)).
#       Al LO non succede nulla fino a 0.78. Al NLO il nocciolo da 1e5 MeV,
#       ruotato, decade come exp(-rho^2 cos(2 theta) / 2 a0^2): per theta >~ 0.55
#       si allarga fino a 3-4 fm come potenziale complesso enorme e oscillante,
#       e il risultato perde precisione. Diminuire h NON aiuta (a theta = 0.6
#       h = 0.0025 fm va peggio di h = 0.01 fm): non e' un errore di
#       discretizzazione ma di arrotondamento.
#     Si cerca quindi un PLATEAU: un intervallo di theta in cui E_R e Gamma
#     non cambiano. Al NLO: 0.3 <= theta <= 0.5.
#
# (b) R. Fissato theta, aumentando R il risultato deve smettere di cambiare.
#
# (c) h. Numerov: errore O(h^4), le variazioni si dividono per 16 a ogni
#     dimezzamento di h. Allora si puo' ESTRAPOLARE a h -> 0 (Richardson):
#         X(h) = X_0 + c h^4   =>   X_0 = X(h) + [X(h) - X(2h)] / 15
#     NOTA: E_R praticamente non dipende da h, Gamma si'. L'errore assoluto
#     sull'autovalore complesso e' simile per Re E e Im E (~1e-9 MeV a h = 0.02),
#     ma Gamma/2 e' 30 000 volte piu' piccolo di E_R: in valore RELATIVO
#     l'errore su Gamma e' 30 000 volte piu' grande.

# (e) [25/11] PERCHE' Gamma DIPENDE DA h ED E_R QUASI NO: L'ERRORE RUOTA CON 4 theta.
#     I punti della griglia ruotata sono r_n = n h e^{i theta}: e' la griglia di
#     Numerov con un passo COMPLESSO h e^{i theta}. L'errore O(h^4) diventa
#         E(h) - E_0 = c (h e^{i theta})^4 = c h^4 e^{4 i theta},
#     con lo stesso c della griglia reale. A theta = 0.4, 4 theta = 1.6 rad ~ 92 gradi:
#     l'errore e' quasi tutto immaginario, cioe' su Gamma, e quasi niente su E_R.
#     Verifica: c(theta) = (16/15) [E(0.02) - E(0.01)] e^{-4 i theta} deve essere
#     lo stesso a ogni theta e uguale a quello di Numerov sull'asse reale (prima
#     parte, Tab. 6: E_R(0.02) - E_R(0.01) = -7.2e-4 eV al LO e -6.2e-3 eV al NLO,
#     quindi c h^4 = (16/15) x quei numeri = -7.7e-4 e -6.6e-3 eV per h = 0.02 fm).
#     Il fattore 16/15 viene da E(2h) - E(h) = 15 c h^4: E(2h) - E_0 = 16 c h^4.
#     Il raggio R non conta: l'effetto della parete e' lo stesso ai due passi e si
#     cancella nella differenza (per theta piccolo si usa comunque R = 1000 fm).
C_NUMEROV = {"LO": -7.68e-4, "NLO": -6.61e-3}    # eV, c h^4 per h = 0.02 fm, theta = 0


def errore_ruotato(ordine, theta):
    """Errore E(h = 0.02) - E_0 [eV], stimato con Richardson, e c = errore * e^{-4 i theta}."""
    R_e = 1000.0 if theta < 0.25 else R_RIF
    imposta_ordine(ordine)
    E2 = autovalore_risonanza(V_totale, 0.02, R_e, theta)
    E1 = autovalore_risonanza(V_totale, 0.01, R_e, theta)
    dE = (16.0 / 15.0) * (E2 - E1) * 1e6      # da MeV a eV
    return dE, dE * np.exp(-4j * theta)


if FAI_PASSO_5:
    print("=" * 66)
    print("PASSO 5 - robustezza in theta, R e h")
    print("=" * 66)
    ordine_iniziale = ORDINE

    # (a) Traiettoria in theta.
    print(f"(a) theta, con h = {H_RIF} fm e R = {R_RIF:.0f} fm:")
    print("     theta    LO: E_R [keV]   Gamma [eV]     NLO: E_R [keV]   Gamma [eV]")
    for th in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]:
        riga = f"     {th:4.1f}  "
        for ordine in ["LO", "NLO"]:
            E_R, Gamma = risonanza_cs(ordine, theta=th)
            riga += f"   {E_R * 1e3:12.7f}   {Gamma * 1e6:10.5f}  "
        print(riga)
    print("    (atteso: LO stabile da 0.3 a 0.7 (2.8615 eV); NLO stabile da 0.3 a 0.5")
    print("     (6.3387 eV), 6.468 a 0.6 e risultato senza senso a 0.7;")
    print("     a theta = 0.1 Gamma e' troppo piccola dell'1.3% in entrambi: vedi (b))")

    # (b) theta piccolo: e' un problema di R.
    print("(b) theta = 0.1: Gamma [eV] al crescere di R (h = 0.01 fm)")
    k_R = np.sqrt(0.0914 / H2M)       # numero d'onda alla risonanza, 0.0935 fm^-1
    for R_test in [300.0, 600.0, 1000.0]:
        G_LO = risonanza_cs("LO", theta=0.1, R=R_test)[1]
        G_NLO = risonanza_cs("NLO", theta=0.1, R=R_test)[1]
        print(f"    R = {R_test:5.0f} fm (k R sin theta = {k_R * R_test * np.sin(0.1):4.1f}):"
              f"   LO {G_LO * 1e6:.5f}   NLO {G_NLO * 1e6:.5f}")
    print("    (atteso: LO 2.82274, 2.86139, 2.86144; NLO 6.25746, 6.33797, 6.33825:")
    print("     con R = 1000 fm si torna al plateau. Lo scarto residuo dal valore a")
    print("     theta = 0.4 (2e-5 al LO) e' l'errore O(h^4), che dipende un po' da theta)")
    print(f"    dipendenza da R a theta = {THETA_RIF}:")
    for R_test in [100.0, 150.0, 200.0, 300.0, 500.0]:
        E_LO, G_LO = risonanza_cs("LO", R=R_test)
        E_NLO, G_NLO = risonanza_cs("NLO", R=R_test)
        print(f"    R = {R_test:3.0f} fm (k R sin theta = {k_R * R_test * np.sin(THETA_RIF):4.1f}):"
              f"   LO {E_LO * 1e3:.7f} keV {G_LO * 1e6:.6f} eV"
              f"   NLO {E_NLO * 1e3:.7f} keV {G_NLO * 1e6:.6f} eV")
    print("    (atteso: da R = 300 fm in poi nessuna cifra cambia)")

    # (c) Convergenza in h ed estrapolazione.
    print(f"(c) h, con theta = {THETA_RIF} e R = {R_RIF:.0f} fm:")
    estrapolati = {}
    for ordine in ["LO", "NLO"]:
        G_prec, var_prec = None, None
        for h_test in [0.04, 0.02, 0.01, 0.005]:
            E_R, Gamma = risonanza_cs(ordine, h=h_test)
            testo = (f"    {ordine:3s} h = {h_test:5.3f} fm:  E_R = {E_R * 1e3:.7f} keV,"
                     f"  Gamma = {Gamma * 1e6:.6f} eV")
            if G_prec is not None:
                variazione = Gamma - G_prec
                testo += f",  variazione {variazione * 1e6:+.2e}"
                if var_prec is not None:
                    testo += f", rapporto {var_prec / variazione:.1f}"
                var_prec = variazione
            print(testo)
            G_prec = Gamma
        # Richardson con le ultime due righe (h = 0.01 e 0.005 fm).
        G_h, G_2h = Gamma, risonanza_cs(ordine, h=0.01)[1]
        estrapolati[ordine] = (E_R, G_h + (G_h - G_2h) / 15.0)
    print("    (atteso: rapporti circa 16; E_R ferma alla settima cifra)")

    # (d) Riepilogo: complex scaling estrapolato contro Numerov.
    print("(d) Confronto finale (complex scaling: theta = 0.4, R = 300 fm, h -> 0):")
    for ordine in ["LO", "NLO"]:
        E_R, G0 = estrapolati[ordine]
        ER_num, G_num = NUMEROV[ordine]
        print(f"    {ordine:3s}  complex scaling: E_R = {E_R * 1e3:.4f} keV, Gamma = {G0 * 1e6:.4f} eV"
              f"     Numerov: {ER_num:.3f} keV, {G_num:.4f} eV")
        print(f"         (per il registro: E_R = {E_R * 1e3:.7f} keV, Gamma = {G0 * 1e6:.6f} eV)")
    print("    (atteso LO 91.3689 keV e 2.8614 eV, NLO 90.5769 keV e 6.3379 eV:")
    print("     accordo in tutte le cifre di Numerov; registro LO 2.861407, NLO 6.337918 eV)")

    # (e) [25/11] L'errore di discretizzazione ruota con 4 theta (commento sopra il passo).
    print("(e) errore ruotato: E(h = 0.02) - E_0 e c = (E(h = 0.02) - E_0) e^{-4 i theta}  [eV]")
    for ordine in ["LO", "NLO"]:
        for th in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]:
            if ordine == "NLO" and th > 0.55:
                continue                  # fuori dal plateau del NLO
            dE, c = errore_ruotato(ordine, th)
            print(f"    {ordine:3s} theta = {th:.1f}:  E(0.02) - E_0 = {dE.real:+.2e} {dE.imag:+.2e}i,"
                  f"   c = {c.real:+.3e} {c.imag:+.1e}i   (Numerov, theta = 0: {C_NUMEROV[ordine]:+.2e})")
    print("    (atteso: c reale e quasi costante: LO da -7.62e-4 a -7.78e-4, NLO da")
    print("     -6.564e-3 a -6.576e-3 eV, come Numerov sull'asse reale; a theta = 0.4")
    print("     l'errore e' quasi tutto su Im E: +3e-5 eV su E_R, -7.7e-4i eV su E)")
    imposta_ordine(ordine_iniziale)


if FAI_FIGURA_5:
    import os
    import matplotlib.pyplot as plt
    print("Figura della traiettoria in theta: circa due minuti...")
    ordine_iniziale = ORDINE
    theta_lista = np.arange(0.05, 0.701, 0.05)        # 0.05, 0.10, ..., 0.70
    fig, (ax_E, ax_G) = plt.subplots(2, 1, figsize=(6.3, 5.6), sharex=True)
    stili = [("LO", "#7a7a7a", "s"), ("NLO", "#1f5fa8", "o")]
    for ordine, colore, simbolo in stili:
        ER_rif = risonanza_cs(ordine)[0]               # E_R a theta = 0.4, R = 300 fm
        G_num = NUMEROV[ordine][1]
        for R_test, linea, pieno in [(300.0, "-", True), (1000.0, "--", False)]:
            dE, dG = [], []
            # Al NLO ci fermiamo a theta = 0.6: oltre il risultato non ha senso (passo 5 (a)).
            theta_ordine = theta_lista if ordine == "LO" else theta_lista[theta_lista < 0.61]
            for th in theta_ordine:
                E_R, Gamma = risonanza_cs(ordine, theta=th, R=R_test)
                dE.append((E_R - ER_rif) * 1e9)        # MeV -> meV
                dG.append(100.0 * (Gamma * 1e6 / G_num - 1.0))   # in %
            mfc = colore if pieno else "white"
            for asse, y in [(ax_E, dE), (ax_G, dG)]:
                asse.plot(theta_ordine, y, color=colore, linestyle=linea, linewidth=1.2,
                          marker=simbolo, markersize=4.5, markerfacecolor=mfc,
                          markeredgecolor=colore, label=f"{ordine}, R = {R_test:.0f} fm")
    imposta_ordine(ordine_iniziale)
    ax_E.set_ylabel(r"$E_R - E_R^{\theta=0.4}$ [meV]")
    ax_E.set_ylim(-5, 20)
    ax_G.set_ylabel(r"$\Gamma/\Gamma_\mathrm{Numerov} - 1$ [%]")
    ax_G.set_ylim(-2.0, 2.5)
    ax_G.set_xlabel(r"$\theta$ [rad]")
    for asse in [ax_E, ax_G]:
        asse.axhline(0.0, color="#bbbbbb", linewidth=0.8, zorder=0)
        asse.axvspan(0.3, 0.5, color="#1f5fa8", alpha=0.07, zorder=0)   # plateau NLO
        asse.spines["top"].set_visible(False)
        asse.spines["right"].set_visible(False)
    ax_G.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    os.makedirs("figure", exist_ok=True)
    fig.savefig("figure/cap4_cs_theta.pdf")
    print("  salvata figure/cap4_cs_theta.pdf")
    plt.show()

if FAI_FIGURA_5B:                     # [25/11]
    import os
    import matplotlib.pyplot as plt
    print("Figura dell'errore ruotato (circa mezzo minuto)...")
    ordine_iniziale = ORDINE
    fig, ax = plt.subplots(figsize=(4.6, 4.6))
    fi = np.linspace(0.0, 2.0 * np.pi, 400)
    ax.plot(np.cos(fi), np.sin(fi), color="#cccccc", linewidth=0.8, zorder=0)   # cerchio |c| = 1
    ax.axhline(0.0, color="#dddddd", linewidth=0.6, zorder=0)
    ax.axvline(0.0, color="#dddddd", linewidth=0.6, zorder=0)
    for ordine, colore, simbolo in [("LO", "#7a7a7a", "s"), ("NLO", "#1f5fa8", "o")]:
        theta_e = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6] if ordine == "LO" else [0.1, 0.2, 0.3, 0.4, 0.5]
        punti = np.array([errore_ruotato(ordine, th)[0] for th in theta_e]) / abs(C_NUMEROV[ordine])
        ax.plot(punti.real, punti.imag, linestyle="none", marker=simbolo, markersize=6,
                markerfacecolor="white", markeredgecolor=colore, markeredgewidth=1.3,
                label=f"{ordine} (|c| = {abs(C_NUMEROV[ordine]):.2g} eV)")
        if ordine == "LO":
            for th, z in zip(theta_e, punti):
                ax.annotate(rf"$\theta={th}$", xy=(z.real, z.imag), xytext=(1.13 * z.real, 1.13 * z.imag),
                            fontsize=7, ha="center", va="center")
    ax.plot([-1.0], [0.0], marker="*", markersize=12, color="#c0392b", linestyle="none",
            label=r"Numerov, $\theta = 0$")
    ax.set_xlim(-1.35, 1.35)
    ax.set_ylim(-1.35, 1.35)
    ax.set_aspect("equal")
    ax.set_xlabel(r"Re $[E(h) - E_0]\,/\,|c|h^4$")
    ax.set_ylabel(r"Im $[E(h) - E_0]\,/\,|c|h^4$")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    imposta_ordine(ordine_iniziale)
    fig.tight_layout()
    os.makedirs("figure", exist_ok=True)
    fig.savefig("figure/cap4_cs_errore.pdf")
    print("  salvata figure/cap4_cs_errore.pdf")
    plt.show()


# -----------------------------------------------------------------------------
# PASSO 6: LA FUNZIONE D'ONDA DELLA RISONANZA
# -----------------------------------------------------------------------------
# Il passo 2 spiegava a parole perche' la rotazione rende la risonanza
# normalizzabile. Qui lo vediamo.
#
# theta > 0: l'autovettore della risonanza (eigs con vettori=True), in modulo,
#     in funzione di rho. Fuori dalla barriera deve decadere circa come
#     exp(-k rho sin theta), k = 0.0935 fm^-1 (piu' una correzione lenta dovuta
#     al Coulomb, il fattore r^{i eta} del passo 2).
#
# theta = 0: la funzione di Gamow vera, cioe' la soluzione regolare
#     all'energia COMPLESSA E = E_R - i Gamma/2 presa dal complex scaling.
#     La calcoliamo con la ricorrenza di Numerov di alfa_alfa.py, solo con
#     numeri complessi. A quell'energia la soluzione regolare e' pura onda
#     uscente: fuori dalla barriera (oltre ~63 fm) |u| resta costante (cresce
#     come exp(k r sin phi) con k sin phi ~ 7e-7 fm^-1: invisibile). Non decade:
#     non e' normalizzabile, e nessuna scatola la puo' contenere.
#
# Tutte le curve sono divise per il loro massimo nella buca (rho < 8 fm).
# Il rapporto buca/esterno a theta = 0 (circa 400) e' l'amplificazione
# della Figura 10 di alfa_alfa.py.

def numerov_avanti_complesso(Q, h, u0, u1):
    """Come numerov_avanti, ma con numeri complessi (Q complesso perche' E e' complessa)."""
    N = len(Q)
    u = np.zeros(N, dtype=complex)    # dtype=complex: l'array contiene numeri complessi
    u[0], u[1] = u0, u1
    for n in range(1, N - 1):
        numeratore = (2.0 * (1.0 + 5.0 * h**2 * Q[n] / 12.0) * u[n]
                      - (1.0 - h**2 * Q[n - 1] / 12.0) * u[n - 1])
        u[n + 1] = numeratore / (1.0 - h**2 * Q[n + 1] / 12.0)
    return u


def onda_ruotata(theta, h=H_RIF, R=R_RIF):
    """rho [fm] e |u(rho)| della risonanza a theta > 0, normalizzata al massimo nella buca."""
    E, r, U = autovalori(V_totale, h, R, sigma=0.0914, k=6, theta=theta, vettori=True)
    i = np.argmin(np.abs(E.imag))     # la colonna della risonanza
    modulo = np.abs(U[:, i])
    return r, modulo / modulo[r < 8.0].max()


def onda_gamow(E_complessa, h=H_RIF, R=R_RIF):
    """r [fm] e |u(r)| a theta = 0 all'energia complessa, normalizzata come sopra."""
    griglia = np.arange(int(round(R / h)) + 1) * h
    r_sicuro = np.where(griglia > 0, griglia, 1.0)          # r = 0 come in alfa_alfa.py:
    V = np.where(griglia > 0, V_totale(r_sicuro).real, 0.0)  # Q[0] moltiplica u[0] = 0
    u = numerov_avanti_complesso((V - E_complessa) / H2M, h, 0.0, h)
    modulo = np.abs(u)
    return griglia, modulo / modulo[griglia < 8.0].max()


if FAI_PASSO_6:
    print("=" * 66)
    print("PASSO 6 - funzione d'onda della risonanza (LO), R = 300 fm")
    print("=" * 66)
    imposta_ordine("LO")
    k_R = np.sqrt(0.0914 / H2M)
    E_ris = autovalore_risonanza(V_totale, H_RIF, R_RIF, THETA_RIF)
    r0, u0 = onda_gamow(E_ris)
    def valore(r, u, x):              # |u| nel punto di griglia piu' vicino a x
        return u[np.argmin(np.abs(r - x))]
    print("    theta     |u(63 fm)|   |u(100 fm)|  |u(200 fm)|   pendenza 100-200   k sin(theta)")
    print(f"    0 (Gamow)  {valore(r0, u0, 63):.2e}    {valore(r0, u0, 100):.2e}     {valore(r0, u0, 200):.2e}")
    for th in [0.1, 0.2, 0.4]:
        r, u = onda_ruotata(th)
        u100, u200 = valore(r, u, 100), valore(r, u, 200)
        pendenza = np.log(u100 / u200) / 100.0   # da |u| ~ exp(-p rho):  p = ln(u100/u200) / 100 fm
        print(f"    {th:.1f}        {valore(r, u, 63):.2e}    {u100:.2e}     {u200:.2e}"
              f"     {pendenza:.4f} fm^-1      {k_R * np.sin(th):.4f} fm^-1")
    print("    (atteso: theta = 0 fermo a ~2.5e-3 da 100 fm in poi, onda uscente non normalizzabile;")
    print("     theta = 0.2 e 0.4: pendenza 0.020 e 0.039 fm^-1, vicina a k sin(theta) = 0.019 e 0.036;")
    print("     theta = 0.1: la coda non si e' smorzata e la parete la riflette (oscillazioni")
    print("     nella figura): e' l'origine del -1.3% su Gamma del passo 5)")
    # [25/11] AMPLIFICAZIONE NELLA BUCA. Oltre il punto di inversione r_t la funzione di
    # Gamow e' G0 + i F0 e il suo modulo tende a 1 lentamente: nell'approssimazione WKB
    # vale (k / k_locale)^(1/2) = (1 - r_t / r)^(-1/4). Correggendo per questo fattore
    # il rapporto buca/esterno deve dare l'amplificazione della prima parte (sez. 7.4: 430 al LO).
    r_t = Z1Z2_E2 / E_ris.real
    for x in [200.0, 300.0]:
        ux = valore(r0, u0, x)
        fattore = (1.0 - r_t / x) ** (-0.25)
        print(f"    theta = 0, r = {x:.0f} fm: |u| = {ux:.4e},  1/|u| = {1 / ux:.0f},"
              f"  fattore WKB = {fattore:.4f},  amplificazione = {fattore / ux:.0f}")
    print("    (atteso 391 e 405, fattori 1.0993 e 1.0607, amplificazione 430 in entrambi i casi)")


if FAI_FIGURA_6:
    import os
    import matplotlib.pyplot as plt
    imposta_ordine("LO")
    k_R = np.sqrt(0.0914 / H2M)
    E_ris = autovalore_risonanza(V_totale, H_RIF, R_RIF, THETA_RIF)
    fig, ax = plt.subplots(figsize=(6.3, 4.0))
    r0, u0 = onda_gamow(E_ris)
    ax.plot(r0, u0, color="black", linewidth=1.6, label=r"$\theta = 0$ (funzione di Gamow)")
    for th, colore, linea in [(0.1, "#b0b0b0", "-"), (0.2, "#7a7a7a", "-"), (0.4, "#1f5fa8", "-")]:
        r, u = onda_ruotata(th)
        ax.plot(r, u, color=colore, linestyle=linea, linewidth=1.4, label=rf"$\theta = {th}$")
    # Guida: exp(-k rho sin theta) per theta = 0.4, attaccata alla curva a 100 fm.
    r, u = onda_ruotata(0.4)
    i100 = np.argmin(np.abs(r - 100.0))
    ax.plot(r[r > 60], u[i100] * np.exp(-k_R * np.sin(0.4) * (r[r > 60] - 100.0)), color="#1f5fa8",
            linestyle=":", linewidth=1.0, label=r"$\propto e^{-k\rho\sin\theta}$ ($\theta = 0.4$)")
    ax.axvline(Z1Z2_E2 / 0.0914, color="#cccccc", linewidth=0.8, zorder=0)
    ax.text(Z1Z2_E2 / 0.0914 + 3, 0.2, r"$r_t \simeq 63$ fm", fontsize=8, color="#666666")
    ax.set_yscale("log")
    ax.set_xlim(0, 300)
    ax.set_ylim(1e-8, 2)
    ax.set_xlabel(r"$\rho$ [fm]")
    ax.set_ylabel(r"$|u(\rho)|$ / max nella buca")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout()
    os.makedirs("figure", exist_ok=True)
    fig.savefig("figure/cap4_cs_funzione_onda.pdf")
    print("  salvata figure/cap4_cs_funzione_onda.pdf")
    plt.show()


# -----------------------------------------------------------------------------
# PASSO 7: SENSIBILITA' AI PARAMETRI FISICI
# -----------------------------------------------------------------------------
# Gli stessi casi del passo 9 (b) di alfa_alfa.py, con il complex scaling.
# Un parametro alla volta; gli altri restano al valore di riferimento.
# Due metodi indipendenti devono dare le stesse variazioni: se coincidono,
# la sensibilita' (il fine-tuning della risonanza) e' una proprieta' del
# potenziale e non del metodo numerico.
#
# sigma: dove cercare l'autovalore. Quasi sempre 0.0914 MeV va bene; quando
# la risonanza si sposta molto (massa 4 m_N, r_alfa diverso) diamo una stima
# vicina, come l'"intervallo" passato alla bisezione in alfa_alfa.py.

def risonanza_con(sigma=0.0914, c1=None, lambda0=None, m_alfa=None, r_alfa=None):
    """E_R [MeV] e Gamma [MeV] con UN parametro fisico cambiato (None = invariato).
    Alla fine rimette tutto com'era (come in alfa_alfa.py)."""
    global C1, LAMBDA0, A0, M_ALFA, R_ALFA, H2M
    salvati = (C1, LAMBDA0, A0, M_ALFA, R_ALFA, H2M)
    if c1 is not None:
        C1 = c1
    if lambda0 is not None:
        LAMBDA0 = lambda0
        A0 = HBARC / LAMBDA0
    if m_alfa is not None:
        M_ALFA = m_alfa
        H2M = HBARC**2 / M_ALFA       # hamiltoniana() legge H2M al momento della chiamata
    if r_alfa is not None:
        R_ALFA = r_alfa               # V_coulomb() legge R_ALFA al momento della chiamata
    E = autovalore_risonanza(V_totale, H_RIF, R_RIF, THETA_RIF, sigma=sigma)
    (C1, LAMBDA0, A0, M_ALFA, R_ALFA, H2M) = salvati
    return E.real, -2.0 * E.imag


if FAI_PASSO_7:
    print("=" * 66)
    print("PASSO 7 - sensibilita' ai parametri fisici (complex scaling)")
    print("=" * 66)
    ordine_iniziale = ORDINE
    # (descrizione, modifiche, valori di Numerov "E_R keV / Gamma eV")
    casi = {
        "LO": [
            ("riferimento                  ", dict(), "91.369 / 2.861"),
            ("Lambda0 113.40 -> 113.45 MeV ", dict(lambda0=113.45), "93.792 / 3.628"),
            ("C1 -12.538 -> -12.5385 MeV   ", dict(c1=-12.5385), "91.209 / 2.816"),
            ("m = 4u = 3725.98 MeV         ", dict(m_alfa=4 * 931.49410), "92.147 / 3.100"),
            ("m = 4 m_N = 3755.67 MeV      ", dict(m_alfa=4 * 938.91852, sigma=0.076), "75.640 / 0.438"),
            ("r_alfa = 1.2 fm              ", dict(r_alfa=1.2, sigma=0.196), "196.44 / 913"),
        ],
        "NLO": [
            ("riferimento                  ", dict(), "90.577 / 6.338"),
            ("C1 +0.5 %                    ", dict(c1=1.005e5), "90.803 / 6.484"),
            ("C1 -0.5 %                    ", dict(c1=0.995e5), "90.350 / 6.194"),
            ("m = 4u = 3725.98 MeV         ", dict(m_alfa=4 * 931.49410), "91.234 / 6.785"),
            ("m = 4 m_N = 3755.67 MeV      ", dict(m_alfa=4 * 938.91852, sigma=0.077), "77.281 / 1.326"),
            ("r_alfa = 1.2 fm              ", dict(r_alfa=1.2, sigma=0.095), "95.173 / 9.902"),
            ("r_alfa = 1.6 fm              ", dict(r_alfa=1.6, sigma=0.085), "85.107 / 3.555"),
        ],
    }
    for ordine in ["LO", "NLO"]:
        imposta_ordine(ordine)
        print(f"  {ordine}:")
        for descrizione, modifiche, numerov in casi[ordine]:
            E_R, Gamma = risonanza_con(**modifiche)
            print(f"    {descrizione}: E_R = {E_R * 1e3:8.3f} keV, Gamma = {Gamma * 1e6:8.3f} eV"
                  f"   (Numerov {numerov})")
    print("  (atteso: E_R uguale a Numerov in tutti i casi tranne r_alfa = 1.2 fm al LO;")
    print("   Gamma al NLO piu' grande di 0.001 eV: e' l'errore O(h^4) del passo 5 (e))")
    # [25/11] POLO CONTRO delta = 90 GRADI PER UNA RISONANZA LARGA (Cap. 2, sez. 7.1).
    # Con r_alfa = 1.2 fm la risonanza LO e' larga 913 eV. Se Gamma dipende dall'energia,
    # il polo E_p = E_90 - i Gamma(E_p)/2 non sta in E_90: sviluppando Gamma(E) attorno a
    # E_90 si trova Re E_p = E_90 - (Gamma^2/4) d ln Gamma/dE, e per la (48) del Cap. 2
    # d ln Gamma/dE ~ pi eta / E. Numerov (delta = 90) deve stare sopra il polo.
    imposta_ordine("LO")
    E_p, G_p = risonanza_con(r_alfa=1.2, sigma=0.196)
    eta_p = (Z1Z2_E2 / (2.0 * H2M)) / np.sqrt(E_p / H2M)
    spostamento = (G_p**2 / 4.0) * np.pi * eta_p / E_p       # MeV
    print(f"  r_alfa = 1.2 fm (LO): Re E del polo = {E_p * 1e3:.4f} keV, eta = {eta_p:.4f};"
          f" E(delta = 90) previsto = {(E_p + spostamento) * 1e3:.4f} keV"
          f" (+{spostamento * 1e6:.1f} eV)")
    print("  (atteso 196.4319 keV e 196.4386 keV, +6.7 eV: Numerov da' 196.44 keV)")
    imposta_ordine(ordine_iniziale)


# -----------------------------------------------------------------------------
# PASSO 8: [25/11] CI SONO ALTRI POLI?
# -----------------------------------------------------------------------------
# Il Cap. 2 (sez. 6.2) avverte che un potenziale con un nocciolo fortemente
# repulsivo puo' avere poli lontani dall'asse reale (le risonanze "oculari"),
# da distinguere dalla risonanza fisica nella ricerca numerica dei poli.
# In onda S la sfera dura non ne ha (h_0^(1) non ha zeri), ma il potenziale
# NLO non e' una sfera dura: conviene controllare.
#
# Il complex scaling mostra tutti i poli con -2 theta < arg E < 0. I livelli del
# continuo discretizzato si spostano cambiando theta, i poli no. Quindi:
#   1. si raccolgono gli autovalori fra 0 e 25 MeV a un angolo theta1, con
#      tanti sigma (40 x 4 punti) e 10 autovalori per sigma;
#   2. per ciascuno si cerca l'autovalore piu' vicino a un secondo angolo theta2;
#   3. e' un polo se non si e' spostato (meno di 1e-3 in valore relativo).
# Basta una griglia grossolana (h = 0.02 fm, R = 80 fm): qui interessa trovare i
# poli, non calcolarli con tutte le cifre.

if FAI_PASSO_8:
    print("=" * 66)
    print("PASSO 8 - altri poli fra 0 e 25 MeV?")
    print("=" * 66)
    ordine_iniziale = ORDINE
    for ordine, th1, th2 in [("LO", 0.45, 0.6), ("NLO", 0.4, 0.5)]:
        imposta_ordine(ordine)
        trovati = []
        for re_s in np.arange(0.25, 25.01, 0.5):            # parte reale di sigma [MeV]
            for frazione in [0.0, -0.3, -0.6, -0.9]:         # Im sigma = frazione * Re sigma
                trovati.extend(autovalori(V_totale, 0.02, 80.0, sigma=re_s * (1 + 1j * frazione),
                                          k=10, theta=th1))
        E = np.unique(np.round(np.array(trovati), 8))       # toglie i doppioni
        E = E[(E.real > 0.05) & (E.real < 25.0)]
        stabili = []
        for e in E:
            e2 = autovalori(V_totale, 0.02, 80.0, sigma=e, k=1, theta=th2)[0]
            if abs(e2 - e) < 1e-3 * abs(e):
                stabili.append(e)
        print(f"  {ordine}: {len(E)} autovalori fra 0 e 25 MeV a theta = {th1},"
              f" arg E fino a -{2 * th1:.1f} rad; fermi passando a theta = {th2}: {len(stabili)}")
        for e in stabili:
            print(f"      E = {e.real * 1e3:.3f} keV {e.imag * 1e6:+.2f}i eV"
                  "   (griglia grossolana: Im E qui non e' convergente)")
    imposta_ordine(ordine_iniziale)
    print("  (atteso: una cinquantina di autovalori, LO 49 e NLO 46; uno solo fermo, la risonanza")
    print("   0+ a 91.4 keV (LO) e 90.6 keV (NLO). Nessun altro polo con |arg E| < 2 theta)")
