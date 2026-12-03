# =============================================================================
# alfa_alfa.py
# Scattering alfa-alfa in onda S con il metodo di Numerov
# Potenziale di Filandri et al., PRC 112, 044006 (2025), al LO e al NLO
#
# Unita' di misura in tutto il file: energie in MeV, lunghezze in fm.
#
# Scegli l'ordine con la variabile ORDINE e accendi i passi
# che vuoi eseguire mettendo True negli interruttori FAI_PASSO_...
# Ogni passo stampa dei valori di controllo da confrontare con quelli attesi.
# =============================================================================


# -----------------------------------------------------------------------------
# LIBRERIE
# -----------------------------------------------------------------------------
# "import numpy as np" carica la libreria numpy e le da' il nome corto "np":
# da qui in poi scriviamo np.exp, np.sqrt, np.pi, ...
import numpy as np

# Da scipy prendiamo una sola funzione: la funzione d'errore erf(x).
# Funziona sia su un numero sia su un array (calcola elemento per elemento).
from scipy.special import erf

# mpmath calcola funzioni speciali a precisione arbitraria; ci serve per le
# funzioni di Coulomb F0 e G0 (passo 3), che numpy e scipy non hanno.
import mpmath


# -----------------------------------------------------------------------------
# SCELTE DELL'ORDINE 
# -----------------------------------------------------------------------------
# Ordine dell'espansione: "LO" oppure "NLO". Le virgolette indicano una stringa.
ORDINE = "LO"

# Interruttori: True = esegui il passo, False = saltalo.
FAI_PASSO_1 = False        # controlli sul potenziale
FAI_GRAFICO_1 = False     # grafico veloce del potenziale
FAI_PASSO_2 = False        # Numerov: test della particella libera e prima u(r)
FAI_GRAFICO_2 = False     # grafico della funzione d'onda u(r) (facoltativo) 
FAI_PASSO_3 = False        # funzioni di Coulomb F0, G0 e parametro eta
FAI_PASSO_4 = False        # raccordo, sfasamento e test (Coulomb puntiforme, buca quadra)
FAI_PASSO_5 = False        # sfasamenti a energie di controllo
FAI_FIGURA_5 = False       # figura degli sfasamenti LO e NLO (figure/cap4_sfasamento.pdf)
FAI_ZOOM_5 = False
FAI_PASSO_6 = True        # energia di risonanza E_R con la bisezione
FAI_PASSO_7 = True        # larghezza Gamma, vita media, stima WKB
FAI_FIGURA_7 = True       # figura della risonanza (figure/cap4_risonanza.pdf)
FAI_PASSO_9 = True        # convergenza numerica e sensibilita' ai parametri
FAI_FIGURA_9 = True       # figura del potenziale (figure/cap4_potenziale.pdf)
FAI_FIGURA_10 = True      # funzione d'onda alla risonanza (figure/cap4_funzione_onda.pdf)


# -----------------------------------------------------------------------------
# COSTANTI FISICHE
# -----------------------------------------------------------------------------
# Per convenzione le costanti scriviamo le costanti in maiuscolo (anche se a python non cambia nulla)
HBARC = 197.3269804          # hbar*c [MeV fm]
M_ALFA = 3727.379            # massa della particella alfa, m_alfa c^2 [MeV]
ALFA_EM = 1.0 / 137.035999   # costante di struttura fine (adimensionale)
R_ALFA = 1.44                # raggio del regolatore del Coulomb [fm]
# Valori sperimentali ADOTTATI NELLA TESI, nel centro di massa:
# E_R dalla valutazione ENSDF, Gamma con errore +- 0.25 eV.
E_R_ESP = 0.09184            # energia della risonanza [MeV]
GAMMA_ESP = 5.57e-6          # larghezza della risonanza [MeV]  (+- 0.25 eV)

# Coefficiente cinetico hbar^2/(2 mu). Con masse uguali la massa ridotta e'
# mu = m_alfa/2, quindi 2 mu = m_alfa e hbar^2/(2 mu) = (hbar c)^2 / (m_alfa c^2).
# Servira' dal passo 2 in poi. Valore atteso: 10.4465 MeV fm^2.
H2M = HBARC**2 / M_ALFA      # "**" signfica elevamento a potenza

# Intensita' del Coulomb: Z1*Z2*e^2 con Z1 = Z2 = 2 ed e^2 = alfa*hbar*c.
# Vale circa 4 * 1.44 = 5.760 MeV fm (esattamente 5.7599).
Z1Z2_E2 = 4.0 * ALFA_EM * HBARC

# Limite del Coulomb smussato per r -> 0. Per x piccolo erf(x) ~ 2x/sqrt(pi),
# quindi erf(sqrt(3) r / (2 r_alfa)) / r  ->  sqrt(3) / (sqrt(pi) r_alfa).
# Valore atteso: 3.909 MeV.
VC_ZERO = Z1Z2_E2 * np.sqrt(3.0) / (np.sqrt(np.pi) * R_ALFA)


# -----------------------------------------------------------------------------
# PARAMETRI DEL POTENZIALE (Tabella 4.1 del capitolo)
# -----------------------------------------------------------------------------
# La scelta dei parametri e' dentro una funzione, cosi' possiamo cambiare ordine
# a meta' programma (serve al passo 5 per disegnare LO e NLO nella stessa
# figura, e al passo 9 per lo studio di sensibilita').
#
# "global" dice alla funzione che C1, LAMBDA0, ... sono le variabili GENERALI
# del file e non variabili locali: senza "global" i nuovi valori esisterebbero
# solo dentro la funzione e sparirebbero all'uscita.
# Tutte le altre funzioni (V_nucleare, ecc.) leggono questi valori nel momento
# in cui vengono chiamate: dopo imposta_ordine("NLO") calcolano il NLO.

def imposta_ordine(ordine):
    """Imposta i parametri del potenziale per l'ordine "LO" o "NLO"."""
    global ORDINE, C1, LAMBDA0, C2, LAMBDA, A0, A
    # "if / elif / else" sceglie un blocco di istruzioni in base a una condizione.
    # "==" confronta (e' diverso da "=", che assegna un valore).
    # I due punti ":" e il rientro di 4 spazi delimitano ogni blocco.
    if ordine == "LO":
        C1 = -12.538        # intensita' del termine di contatto LO [MeV]
        LAMBDA0 = 113.4     # cutoff del termine LO [MeV]
        C2 = 0.0            # al LO il termine NLO non c'e'
        LAMBDA = 140.0      # al LO non conta (moltiplica C2 = 0), ma serve un
                            # valore qualsiasi per poter calcolare "a" senza errori
    elif ordine == "NLO":
        C1 = 1.0e5          # al NLO C1 e' rifittato e diventa un nocciolo repulsivo
        LAMBDA0 = 443.851
        C2 = -56.884        # intensita' del termine NLO [MeV]
        LAMBDA = 140.0      # cutoff del termine NLO [MeV]
    else:
        # Se c'e' un errore di battitura, il programma si ferma subito con un
        # messaggio chiaro invece di dare risultati sbagliati.
        raise ValueError(f"l'ordine deve essere 'LO' o 'NLO', non '{ordine}'")
    ORDINE = ordine
    # Dalle scale di energia (MeV) alle lunghezze (fm): a = hbar c / Lambda.
    A0 = HBARC / LAMBDA0    # range della gaussiana LO: 1.740 fm (LO), 0.4446 fm (NLO)
    A = HBARC / LAMBDA      # range della gaussiana NLO: 1.4095 fm


imposta_ordine(ORDINE)      # all'avvio usa l'ordine scelto in cima al file


# -----------------------------------------------------------------------------
# PASSO 1: IL POTENZIALE
# -----------------------------------------------------------------------------
# "def nome(argomenti):" definisce una funzione; "return" restituisce il risultato.
# Tutte e tre le funzioni accettano r sia come singolo numero sia come array
# di numpy: le operazioni di numpy lavorano elemento per elemento.

def V_coulomb(r):
    """Coulomb smussato  4 alfa hbar c erf(sqrt(3) r / 2 r_alfa) / r  [MeV]."""
    # Trasformiamo r in un array di numeri reali: cosi' la funzione si comporta
    # allo stesso modo se le passiamo un numero o un array.
    r = np.asarray(r, dtype=float)

    # IL PROBLEMA DI r = 0. La formula da' erf(0)/0 = 0/0 = nan ("not a number"),
    # e un solo nan si propagherebbe a tutta la funzione d'onda nel Numerov.
    # La soluzione in due mosse:
    # 1) r_sicuro e' uguale a r, tranne dove r = 0, dove mettiamo 1.0
    #    (un valore qualsiasi diverso da zero): cosi' la divisione non da' mai 0/0. #    np.where(condizione, A, B): dove la condizione e' vera prende A, altrove B.
    r_sicuro = np.where(r > 0, r, 1.0)
    valore = Z1Z2_E2 * erf(np.sqrt(3.0) * r_sicuro / (2.0 * R_ALFA)) / r_sicuro
    # 2) Dove r = 0 sostituiamo il risultato (sbagliato) con il limite analitico VC_ZERO dopo averlo approssimato. Quindi se sono fuori r=0 restituisce valore che è quello con erf, se sono in origine mi dà l'approssimazione che funziona 
    return np.where(r > 0, valore, VC_ZERO)


def V_nucleare(r):
    """Parte nucleare: termine LO + termine NLO [MeV]."""
    r = np.asarray(r, dtype=float) #variabile dentro funzione la posso richiamare con stesso nome perché funziona a compartimenti stagni il tutto 
    # Termine LO: gaussiana non normalizzata di range A0 (la "delta smussata").
    termine_LO = C1 * np.exp(-r**2 / (2.0 * A0**2))
    # Termine NLO: a^2 * laplaciano della gaussiana di range A, cioe'
    # (x^2 - 3) exp(-x^2/2) con x = r/a. Al LO vale zero perche' C2 = 0.
    x = r / A
    termine_NLO = C2 * (x**2 - 3.0) * np.exp(-x**2 / 2.0)
    return termine_LO + termine_NLO


def V_totale(r):
    """Potenziale alfa-alfa totale: Coulomb smussato + nucleare [MeV]."""
    return V_coulomb(r) + V_nucleare(r)


# -----------------------------------------------------------------------------
# GRIGLIA RADIALE 
# -----------------------------------------------------------------------------
H = 0.01                     # passo della griglia [fm]
N_PUNTI = 2001               # da 0 a 20 fm compresi: 2000 intervalli + 1 (cioè 20fm/2000 mi restituisce la spaziatura H=0.01fm)
# np.arange(N) crea l'array [0, 1, 2, ..., N-1]; moltiplicando per H otteniamo
# r = [0, 0.01, 0.02, ..., 20.00] fm.
r = np.arange(N_PUNTI) * H  #array da 2000 caselle totali moltiplicato ciascuno per H passo 


# -----------------------------------------------------------------------------
# ESECUZIONE DEL PASSO 1
# -----------------------------------------------------------------------------
if FAI_PASSO_1:
    print("=" * 60)                      # una riga di 60 segni "=" giusto per dividere la schermata 
    print(f"PASSO 1 - potenziale, ORDINE = {ORDINE}")  #LO o NLO a seconda dei casi 
    print("=" * 60)

    # f"...{variabile:.4f}..." inserisce il valore nel testo con 4 decimali. Si può fare di meglio se voglio maggiore precisione 
    print(f"hbar^2/2mu  = {H2M:.4f} MeV fm^2   (atteso 10.4465)")
    print(f"Z1 Z2 e^2   = {Z1Z2_E2:.4f} MeV fm     (atteso 5.7599)")
    print(f"a0 = {A0:.4f} fm,  a = {A:.4f} fm")
    print(f"V_C(0)      = {float(V_coulomb(0.0)):.4f} MeV      (atteso 3.9087)")

    V = V_totale(r)                      # potenziale su tutta la griglia
    # V[0] e' il primo elemento dell'array, cioe' il valore in r = 0.
    print(f"V(0)        = {V[0]:.4f} MeV   (atteso LO -8.6293, NLO 100174.56)")
    # In r = 10 fm siamo al punto numero 1000 della griglia (10 / 0.01).
    print(f"V(10 fm)    = {V[1000]:.4f} MeV      (atteso 0.5760 per entrambi)")

    # Cima della barriera coulombiana: la cerchiamo solo per r > 4 fm,
    # altrimenti al NLO troveremmo il nocciolo repulsivo vicino all'origine.
    # Dove r <= 4 mettiamo -1e9, cosi' quei punti non possono essere il massimo ed escludiamo che consideri come massimo il nocciolo repulsivo
    V_esterno = np.where(r > 4.0, V, -1e9)
    i_max = np.argmax(V_esterno)         # indice del valore massimo
    print(f"barriera    = {V[i_max]:.4f} MeV a r = {r[i_max]:.2f} fm" #trovato l'indice della posizione in array che restituisce il massimo della funzione 
          f"   (atteso LO 0.9656 a 5.33, NLO 0.8707 a 6.23)")

    # Minimo della buca attrattiva (al LO coincide con l'origine).
    i_min = np.argmin(V)
    print(f"minimo      = {V[i_min]:.4f} MeV a r = {r[i_min]:.2f} fm"
          f"   (atteso LO -8.6293 a 0.00, NLO -7.5305 a 3.18)")

    # Controllo che non ci siano nan da nessuna parte (servira' al passo 2).
    # np.isnan(V) da' True dove c'e' un nan; np.any dice se ce n'e' almeno uno.
    print(f"ci sono nan nel potenziale? {np.any(np.isnan(V))}   (atteso False)")


if FAI_GRAFICO_1:
    import matplotlib.pyplot as plt
    plt.plot(r, V_totale(r), label=ORDINE)
    plt.axhline(0.0, color="gray", linewidth=0.5)   # linea orizzontale a V = 0
    plt.ylim(-10, 2)                                  # zoom sulla buca e la barriera
    plt.xlabel("r [fm]")
    plt.ylabel("V(r) [MeV]")
    plt.legend()
    plt.show()

# -----------------------------------------------------------------------------
# PASSO 2: IL METODO DI NUMEROV
# -----------------------------------------------------------------------------
# L'equazione radiale in onda S (L = 0), per la funzione ridotta u(r) = r R(r), e'
#
#     u''(r) = Q(r) u(r),      Q(r) = (V(r) - E) / (hbar^2/2mu)
#
# (con L > 0 si aggiungerebbe L(L+1)/r^2 a Q, ma qui L = 0).
# Dove V > E (sotto la barriera) Q > 0 e u cresce o decresce esponenzialmente;
# dove V < E (nella buca o lontano) Q < 0 e u oscilla.
#
# IDEA DI NUMEROV. Sommando gli sviluppi di Taylor di u(r+h) e u(r-h) i termini
# dispari si cancellano:
#     u(n+1) - 2 u(n) + u(n-1) = h^2 u''(n) + (h^4/12) u''''(n) + O(h^6)
# La derivata quarta si elimina usando l'equazione stessa: u'''' = (Q u)'',
# approssimata con una differenza seconda. Risultato (Eq. 4.3 del capitolo):
#
#   (1 - h^2 Q(n+1)/12) u(n+1) = 2 (1 + 5 h^2 Q(n)/12) u(n) - (1 - h^2 Q(n-1)/12) u(n-1)
#
# Noti u(n-1) e u(n), questa formula da' u(n+1): si avanza un punto alla volta.
# Errore locale O(h^6), errore globale O(h^4): dimezzando h l'errore cala di
# 2^4 = 16 volte. E' questo che verifichiamo con il test della particella libera. L'errore globale come h^4 è dovuto a quello locale h^6 ma tenendo conto che la differenza seconda comporta 
# un fattore N^2d dove d è lo scarto che abbiamo in u(n+1)-2u(n)+u(n-1)=d, allora avrei d, poi 3d, 6d etc.. 
# dunque come N(N-1)/2 che va come N^2. Il numero intervalli è L/H e dunque N^2 \approx L^2/H^2 da cui H^6*L^2/H^2 va come h^4 

def Q_radiale(r, E):
    """Funzione Q(r) dell'equazione u'' = Q u, in onda S [fm^-2].
    r: array delle posizioni [fm];  E: energia nel centro di massa [MeV]."""
    return (V_totale(r) - E) / H2M


def numerov_avanti(Q, h, u0, u1):
    """Integra u'' = Q u da r = 0 verso l'esterno con la ricorrenza di Numerov.
    Q: array dei valori di Q sulla griglia;  h: passo [fm];
    u0, u1: valori di u nei primi due punti. Restituisce l'array u."""
    N = len(Q)              # len() da' il numero di elementi dell'array
    u = np.zeros(N)         # array di N zeri, che riempiamo un punto alla volta
    u[0] = u0               # gli indici partono da 0: u[0] e' il primo punto
    u[1] = u1
    # "for n in range(1, N - 1)" ripete il blocco per n = 1, 2, ..., N-2.
    # A ogni giro calcoliamo u[n+1], quindi l'ultimo calcolato e' u[N-1].
    for n in range(1, N - 1):
        numeratore = (
            2.0 * (1.0 + 5.0 * h**2 * Q[n] / 12.0) * u[n]
            - (1.0 - h**2 * Q[n - 1] / 12.0) * u[n - 1]
        )
        denominatore = 1.0 - h**2 * Q[n + 1] / 12.0
        u[n + 1] = numeratore / denominatore
    return u


def funzione_onda(E, h=H, r_max=20.0):
    """Soluzione regolare u(r) del problema alfa-alfa all'energia E [MeV].
    h e r_max hanno un valore predefinito: se non li scrivi valgono H e 20 fm,
    ma puoi cambiarli, es. funzione_onda(1.0, h=0.005). Servira' al passo 9.
    Restituisce due array: la griglia r e la funzione d'onda u."""
    # round() arrotonda all'intero piu' vicino, int() lo trasforma in intero:
    # con h = 0.01 e r_max = 20 otteniamo 2001 punti.
    n_punti = int(round(r_max / h)) + 1
    griglia = np.arange(n_punti) * h
    Q = Q_radiale(griglia, E)
    # CONDIZIONI INIZIALI. u(0) = 0 e' la condizione di regolarita' nell'origine.
    # u(h) = h fissa solo la normalizzazione: l'equazione e' lineare e u(0) = 0,
    # quindi scegliere un altro valore moltiplicherebbe tutta la u per una
    # costante, che si semplifica nello sfasamento (passo 4).
    # Nota: nel primo giro la ricorrenza moltiplica Q[0] per u[0] = 0. Se Q[0]
    # fosse nan, 0 * nan = nan: ecco perche' al passo 1 abbiamo curato r = 0.
    u = numerov_avanti(Q, h, 0.0, h)
    return griglia, u   # una funzione puo' restituire piu' valori insieme e qui ci calcoliamo la u al variare della griglia e della sua partizione 


def test_particella_libera(E, h, r_max=20.0): #applico funzione numerov in avanti ad un caso noto, cioè con soluzione esatta ovvero quando il potenziale totale è nullo e quindi è il caso di particella libera 
    """Con V = 0 la soluzione esatta e' u(r) = sin(k r)/k. Restituisce l'errore
    massimo di Numerov su tutta la griglia."""
    k = np.sqrt(E / H2M)                       # numero d'onda [fm^-1]
    n_punti = int(round(r_max / h)) + 1
    griglia = np.arange(n_punti) * h
    Q = np.full(n_punti, -k**2)                # Q costante = -k^2 (V = 0)
    # Qui usiamo u(h) = sin(k h)/k, cioe' il valore esatto, invece di u(h) = h:
    # cosi' Numerov e soluzione esatta hanno la stessa normalizzazione e
    # possiamo confrontarle punto per punto.
    u = numerov_avanti(Q, h, 0.0, np.sin(k * h) / k)
    u_esatta = np.sin(k * griglia) / k
    return np.max(np.abs(u - u_esatta))        # errore massimo in valore assoluto


if FAI_PASSO_2:
    print("=" * 60)
    print("PASSO 2 - Numerov")
    print("=" * 60)

    # (a) Test della particella libera a 10 MeV con passi via via dimezzati.
    # Il test e' fatto a 10 MeV perche' a 1 MeV l'errore (~1e-11) e' gia' al
    # livello degli arrotondamenti del computer e i rapporti perdono senso.
    print("Particella libera, E = 10 MeV: errore massimo rispetto a sin(kr)/k")
    errore_precedente = None          # None = "nessun valore" (al primo giro)
    for h_test in [0.05, 0.025, 0.0125]:
        errore = test_particella_libera(10.0, h_test)
        if errore_precedente is None:
            print(f"  h = {h_test:.4f} fm   errore = {errore:.2e}")
        else:
            rapporto = errore_precedente / errore
            print(f"  h = {h_test:.4f} fm   errore = {errore:.2e}"
                  f"   rapporto = {rapporto:.1f}   (atteso circa 16)")
        errore_precedente = errore

    # (b) Prima funzione d'onda vera del problema alfa-alfa, a E = 1 MeV.
    griglia, u = funzione_onda(1.0)
    print(f"Alfa-alfa {ORDINE}, E = 1 MeV: {len(u)} punti da 0 a {griglia[-1]:.0f} fm")
    # griglia[-1] e u[-1]: l'indice -1 indica l'ULTIMO elemento dell'array.
    print(f"  u(20 fm) = {u[-1]:.4e}   (atteso LO 4.7292e-01, NLO -1.1579e+32)")
    print(f"  ci sono nan in u? {np.any(np.isnan(u))}   (atteso False)")
    # Al NLO u diventa enorme (~1e32): nel nocciolo repulsivo (10^5 MeV) la
    # soluzione cresce esponenzialmente prima di uscirne. Non e' un errore: la
    # normalizzazione u(h) = h e' arbitraria e si semplifica nello sfasamento.


if FAI_GRAFICO_2:
    import matplotlib.pyplot as plt
    griglia, u = funzione_onda(1.0)
    # Dividiamo per il massimo di |u| per vedere la forma, non la scala.
    plt.plot(griglia, u / np.max(np.abs(u)), label=f"{ORDINE}, E = 1 MeV")
    plt.axhline(0.0, color="gray", linewidth=0.5)
    plt.xlabel("r [fm]")
    plt.ylabel("u(r) / max|u|")
    plt.legend()
    plt.show()

# -----------------------------------------------------------------------------
# PASSO 3: LE FUNZIONI DI COULOMB
# -----------------------------------------------------------------------------
# Oltre ~10 fm il potenziale e' solo Coulomb puntiforme (lo abbiamo visto al
# passo 1). Con rho = k r l'equazione radiale diventa l'equazione di Coulomb
#
#     w''(rho) + (1 - 2 eta / rho) w(rho) = 0,
#
#     eta = Z1 Z2 e^2 mu / (hbar^2 k) = Z1 Z2 e^2 / (2 (hbar^2/2mu) k)
#
# (parametro di Sommerfeld: misura quanto pesa il Coulomb rispetto
# all'energia cinetica; e' grande a bassa energia).
# Le sue due soluzioni indipendenti sono F0 (regolare, F0(0) = 0) e G0
# (irregolare). Per rho grande
#
#     F0 ~ sin(rho - eta ln(2 rho) + sigma0),   G0 ~ cos(rho - eta ln(2 rho) + sigma0)
#
# PERCHE' NON BASTANO sin(kr) e cos(kr): il termine eta ln(2 rho) cresce
# senza limite, quindi u non diventa MAI una sinusoide pura, a nessuna
# distanza. In piu', alla risonanza (E ~ 92 keV) a 20 fm siamo ancora sotto la
# barriera (il punto di inversione classico e' a ~63 fm): li' u non oscilla affatto.
# F0 e G0 invece sono soluzioni ESATTE dell'equazione di Coulomb a ogni rho,
# anche sotto la barriera: contengono analiticamente tutto il tunnel.

#Fisicamente: le due α nella buca urtano la barriera circa 10²¹ volte al secondo, ma a ogni urto la attraversano con probabilità di circa e⁻¹²·⁶ ≈ 3·10⁻⁶.
# L'esponente WKB 12.58 è già nel §4.6 della tua bozza. La stima di Gamow dà Γ ≈ ħν·P ≈ (qualche MeV) × 3·10⁻⁶, cioè pochi eV.
# Ecco perché la risonanza è così stretta: Γ è proporzionale alla penetrabilità della barriera.
#
# Proprieta' utile per i controlli: il wronskiano  F0' G0 - F0 G0' = 1
# (derivate rispetto a rho) a ogni rho e a ogni eta.

def k_e_eta(E):
    """Numero d'onda k [fm^-1] e parametro di Sommerfeld eta all'energia E [MeV]."""
    k = np.sqrt(E / H2M)                 # da E = (hbar^2/2mu) k^2
    eta = Z1Z2_E2 / (2.0 * H2M * k)
    return k, eta


def funzioni_coulomb(eta, rho):
    """Restituisce F0(eta, rho) e G0(eta, rho) come numeri reali di Python."""
    if eta == 0.0:
        # Senza Coulomb le funzioni di Coulomb si riducono a sin e cos
        # (funzioni di Riccati-Bessel con L = 0). Lo useremo al passo 4 per
        # il test della buca quadra.
        return np.sin(rho), np.cos(rho)
    # mpmath.coulombf(L, eta, rho) e mpmath.coulombg(L, eta, rho), con L = 0.
    # mpmath restituisce numeri in un suo formato ad alta precisione:
    # mpmath.re prende la parte reale (per sicurezza) e float() li converte
    # in numeri normali di Python, che numpy sa usare.
    F = float(mpmath.re(mpmath.coulombf(0, eta, rho)))
    G = float(mpmath.re(mpmath.coulombg(0, eta, rho)))
    return F, G


def wronskiano_coulomb(eta, rho):
    """F0' G0 - F0 G0' calcolato con le derivate numeriche di mpmath (deve dare 1)."""
    # "lambda x: ..." crea una piccola funzione senza nome, qui F0 in funzione
    # di rho a eta fisso; mpmath.diff ne calcola la derivata nel punto rho.
    dF = float(mpmath.re(mpmath.diff(lambda x: mpmath.coulombf(0, eta, x), rho)))
    dG = float(mpmath.re(mpmath.diff(lambda x: mpmath.coulombg(0, eta, x), rho)))
    F, G = funzioni_coulomb(eta, rho)
    return dF * G - F * dG


if FAI_PASSO_3:
    print("=" * 60)
    print("PASSO 3 - funzioni di Coulomb")
    print("=" * 60)

    # (a) Parametro di Sommerfeld a tre energie.
    for E in [2.0, 1.0, 0.09184]:
        k, eta = k_e_eta(E)
        print(f"E = {E:7.5f} MeV:  k = {k:.4f} fm^-1,  eta = {eta:.3f}")
    print("  (atteso eta: 0.630 a 2 MeV, 0.891 a 1 MeV, 2.940 a 91.84 keV)")
    # Punto di inversione classico alla risonanza: dove l'energia uguaglia il
    # Coulomb, E = Z1 Z2 e^2 / r_tp  ->  r_tp = Z1 Z2 e^2 / E.
    # (Ha senso solo sotto la cima della barriera, ~0.97 MeV: sopra non c'e'.)
    print(f"Punto di inversione a E = 91.84 keV: {Z1Z2_E2 / 0.09184:.2f} fm"
          f"   (atteso 62.72 fm: molto oltre r_max = 20 fm)")

    # (b) Confronto con valori di riferimento (10 cifre).
    # Ogni riga contiene (E, r, F0 atteso, G0 atteso).
    riferimenti = [
        (1.0,     15.0,  0.7358541286, -0.8472376616),
        (1.0,     18.0, -0.0431630616, -1.0971455456),
        (0.09184, 15.0,  0.0083600931, 33.224853605),
        (0.09184, 18.0,  0.0143253073, 22.025795457),
    ]
    print("Confronto con i valori di riferimento:")
    # Il for "spacchetta" ogni ennupla nelle quattro variabili E, r_test, F_att, G_att.
    for E, r_test, F_att, G_att in riferimenti:
        k, eta = k_e_eta(E)
        F, G = funzioni_coulomb(eta, k * r_test)
        print(f"  E = {E:7.5f} MeV, r = {r_test:4.1f} fm:  F0 = {F:+.10f}  G0 = {G:+.9f}"
              f"   scarti relativi {abs(F / F_att - 1):.0e}, {abs(G / G_att - 1):.0e}")
    # I valori di riferimento hanno 10 cifre decimali: uno scarto fino a
    # qualche 1e-9 e' solo l'arrotondamento dell'ultima cifra.
    print("  (atteso: scarti relativi sotto 1e-8)")

    # (c) Wronskiano: deve valere 1 a ogni energia e a ogni raggio.
    print("Wronskiano F0' G0 - F0 G0' (atteso 1):")
    for E, r_test in [(1.0, 15.0), (0.09184, 18.0)]:
        k, eta = k_e_eta(E)
        W = wronskiano_coulomb(eta, k * r_test)
        print(f"  E = {E:7.5f} MeV, r = {r_test:4.1f} fm:  W = {W:.12f}")

    # (d) Il peso della barriera: alla risonanza G0 e' migliaia di volte F0.
    k, eta = k_e_eta(0.09184)
    F, G = funzioni_coulomb(eta, k * 15.0)
    print(f"Alla risonanza, r = 15 fm:  G0/F0 = {G / F:.0f}   (atteso circa 4e3)")

    # -----------------------------------------------------------------------------
# PASSO 4: RACCORDO E SFASAMENTO
# -----------------------------------------------------------------------------
# Dove resta solo il Coulomb puntiforme, la soluzione e' una combinazione di
# F0 e G0 (Eq. 4.5 del capitolo):
#
#     u(r) = A [ cos(delta) F0(eta, kr) + sin(delta) G0(eta, kr) ]
#
# delta e' lo sfasamento NUCLEARE: quello in piu' rispetto al Coulomb puro
# (se il potenziale nucleare fosse zero, u sarebbe proporzionale a F0 e
# delta = 0). Le incognite sono due, A e delta: bastano due punti r1 e r2 per cui posso dire che il potenziale nuclare 
#sia trascurabile e rimane solo il Coulomb. Prendo due raggi perché le incognite sono due, fase e ampiezza. 
# Scrivendo u1 = u(r1), u2 = u(r2), F1 = F0(eta, k r1), ecc., si trova (Eq. 4.6):
#
#     u2 F1 - u1 F2 = A sin(delta) W,     u1 G2 - u2 G1 = A cos(delta) W,
#     W = F1 G2 - F2 G1
#
#  Dividendo per W otteniamo A sin(delta) e A cos(delta).
#
# PERCHE' atan2 E NON arctan. arctan(A sin / A cos) conosce solo il rapporto, e
# da' delta modulo 180 gradi: proprio il salto di 180 gradi della risonanza
# sparirebbe. np.arctan2(y, x) usa i segni di y e x separatamente e da'
# l'angolo giusto in tutti e quattro i quadranti, cioe' modulo 360 gradi.

def raccordo(griglia, u, k, eta, r1, r2):
    """Dalla funzione d'onda numerica alle due ampiezze A sin(delta) e A cos(delta).
    griglia, u: array del passo 2;  k, eta: dal passo 3;  r1, r2: punti di raccordo [fm]."""
    h = griglia[1] - griglia[0]            # passo della griglia
    # Indice del punto di griglia corrispondente a r1 e r2 (es. 15 / 0.01 = 1500, mentre 18 fm corrisponde a posizione 1800).
    i1 = int(round(r1 / h))
    i2 = int(round(r2 / h))
    u1, u2 = u[i1], u[i2] #contiene i valori ai punti di raccordo scelti 
    # Usiamo griglia[i1] e non r1 per essere sicuri di valutare F0, G0
    # esattamente nello stesso punto in cui abbiamo preso u1. 
    F1, G1 = funzioni_coulomb(eta, k * griglia[i1])
    F2, G2 = funzioni_coulomb(eta, k * griglia[i2])
    W = F1 * G2 - F2 * G1 #determinante matrice dei coefficienti per risolvere il sistema trovato su 
    A_sin = (u2 * F1 - u1 * F2) / W  #risoluzione del sistema 
    A_cos = (u1 * G2 - u2 * G1) / W
    return A_sin, A_cos


def ampiezze(E, h=H, r_max=20.0, r1=15.0, r2=18.0):
    """A sin(delta) e A cos(delta) del problema alfa-alfa all'energia E [MeV].
    Tutte le osservabili dei passi successivi partono da questi due numeri."""
    griglia, u = funzione_onda(E, h=h, r_max=r_max)
    k, eta = k_e_eta(E)
    return raccordo(griglia, u, k, eta, r1, r2)


def sfasamento(E, **opzioni):
    """Sfasamento nucleare delta(E) in radianti, tra -pi e +pi.
    "**opzioni" raccoglie eventuali argomenti con nome (h=..., r1=..., ecc.)
    e li passa tali e quali ad ampiezze(): cosi' non dobbiamo riscriverli."""
    A_sin, A_cos = ampiezze(E, **opzioni)
    return np.arctan2(A_sin, A_cos)


def scarto_angolare(d1, d2):
    """Differenza d1 - d2 tra due sfasamenti, riportata tra -pi/2 e +pi/2.
    Serve quando un risultato e' noto solo modulo pi (come nella buca quadra)."""
    return (d1 - d2 + np.pi / 2) % np.pi - np.pi / 2   # "%" e' il resto della divisione


def test_coulomb_puntiforme(E, h):
    """Con il solo Coulomb puntiforme la soluzione regolare e' esattamente F0:
    lo sfasamento nucleare deve essere zero. Restituisce delta in gradi."""
    n_punti = int(round(20.0 / h)) + 1
    griglia = np.arange(n_punti) * h
    # In r = 0 il Coulomb puntiforme e' infinito. Ma Q[0] moltiplica u[0] = 0, cioè solita regola che \infty*0 è un limite finito 
    # e quindi non conta: mettiamo Q[0] = 0 (un numero qualsiasi purche' finito).
    r_sicuro = np.where(griglia > 0, griglia, 1.0)
    Q = np.where(griglia > 0, (Z1Z2_E2 / r_sicuro - E) / H2M, 0.0)
    u = numerov_avanti(Q, h, 0.0, h)
    k, eta = k_e_eta(E)
    A_sin, A_cos = raccordo(griglia, u, k, eta, 15.0, 18.0)
    return np.degrees(np.arctan2(A_sin, A_cos))    # np.degrees: da radianti a gradi


def test_buca_quadra(E, h, V0=10.0, a=2.0, media_nel_salto=False):
    """Buca quadra V = -V0 per r < a, senza Coulomb: confronto con la soluzione
    esatta tan(k a + delta) = (k/K) tan(K a). Restituisce l'errore su delta [rad].
    media_nel_salto=True: nel punto di griglia r = a mette -V0/2 (media dei due lati)."""
    n_punti = int(round(20.0 / h)) + 1
    griglia = np.arange(n_punti) * h
    V = np.where(griglia < a, -V0, 0.0)
    if media_nel_salto:
        # np.isclose(x, y) e' True dove x e' uguale a y a meno degli arrotondamenti.
        V = np.where(np.isclose(griglia, a), -V0 / 2.0, V)
    Q = (V - E) / H2M
    u = numerov_avanti(Q, h, 0.0, h)
    k = np.sqrt(E / H2M)                  # numero d'onda fuori dalla buca
    K = np.sqrt((E + V0) / H2M)           # numero d'onda dentro la buca
    # Senza Coulomb eta = 0: funzioni_coulomb restituisce sin e cos (passo 3).
    A_sin, A_cos = raccordo(griglia, u, k, 0.0, 15.0, 18.0)
    delta_numerico = np.arctan2(A_sin, A_cos)
    delta_esatto = np.arctan((k / K) * np.tan(K * a)) - k * a
    return abs(scarto_angolare(delta_numerico, delta_esatto))


if FAI_PASSO_4:
    print("=" * 60)
    print(f"PASSO 4 - raccordo e sfasamento, ORDINE = {ORDINE}")
    print("=" * 60)

    # (a) Coulomb puntiforme: delta deve essere 0. Il Coulomb 1/r e' singolare
    # nell'origine e Numerov perde ordine: l'errore va come h^2 (rapporto 4).
    print("Test Coulomb puntiforme, E = 1 MeV (esatto: delta = 0):")
    d_grande = test_coulomb_puntiforme(1.0, 0.01)
    d_piccolo = test_coulomb_puntiforme(1.0, 0.005)
    print(f"  h = 0.010 fm: delta = {d_grande:.2e} gradi")
    print(f"  h = 0.005 fm: delta = {d_piccolo:.2e} gradi"
          f"   rapporto = {d_grande / d_piccolo:.1f}   (atteso circa 4)")

    # (b) Buca quadra: controlla il raccordo con sin e cos (eta = 0).
    print("Test buca quadra V0 = 10 MeV, a = 2 fm, E = 1 MeV:")
    for media in [False, True]:
        e1 = test_buca_quadra(1.0, 0.01, media_nel_salto=media)
        e2 = test_buca_quadra(1.0, 0.005, media_nel_salto=media)
        nome = "valore medio nel salto" if media else "salto netto          "
        print(f"  {nome}: errore {e1:.1e} rad (h = 0.01)"
              f"   rapporto h -> h/2 = {e1 / e2:.1f}")
    print("  (atteso: salto netto rapporto ~2, cioe' errore O(h);"
          " valore medio rapporto ~4, cioe' O(h^2))")

    # (c) Il primo sfasamento vero del problema alfa-alfa.
    A_sin, A_cos = ampiezze(1.0)
    delta = np.arctan2(A_sin, A_cos)
    print(f"Alfa-alfa {ORDINE}, E = 1 MeV:  A sin(delta) = {A_sin:.4e},"
          f"  A cos(delta) = {A_cos:.4e}")
    print(f"  delta = {np.degrees(delta):.2f} gradi   (atteso LO 159.45, NLO 143.61)")
    d50 = sfasamento(0.05)
    # Sotto la risonanza delta e' quasi zero: la barriera coulombiana impedisce
    # alle due alfa di avvicinarsi abbastanza da sentire l'attrazione nucleare.
    print(f"  delta(50 keV) = {np.degrees(d50):.1e} gradi   (atteso LO 3.0e-06, NLO 7.5e-06)")

    # -----------------------------------------------------------------------------
# PASSO 5: LA CURVA delta(E)
# -----------------------------------------------------------------------------
# Ora che sappiamo calcolare delta a una energia, basta ripetere il calcolo su
# tante energie. Al passo 6 invece mi domando: " A quale energia la delta passa per 90°?"

# Valori attesi in gradi (E nel centro di massa). Un "dizionario" (dict) associa
# a ogni chiave un valore: SFASAMENTI_ATTESI["LO"] e' la lista per il LO.
ENERGIE_CONTROLLO = [0.2, 1.0, 2.0, 5.0, 10.0]               # MeV
SFASAMENTI_ATTESI = {
    "LO":  [179.72, 159.45, 136.25, 103.12, 82.22],
    "NLO": [179.37, 143.61, 104.79, 39.19, -18.16],
}

if FAI_PASSO_5:
    print("=" * 60)
    print(f"PASSO 5 - sfasamenti a energie di controllo, ORDINE = {ORDINE}")
    print("=" * 60)
    # zip() scorre due liste in parallelo: a ogni giro una energia e il suo atteso, come se fosse una "sommatoria a doppio indice"
    for E, atteso in zip(ENERGIE_CONTROLLO, SFASAMENTI_ATTESI[ORDINE]):
        d = np.degrees(sfasamento(E))#integro in numerov, faccio raccordo e restituisco fase in radianti, che trasformo in gradi
        print(f"  E = {E:5.1f} MeV (E_lab = {2 * E:4.1f}):  delta = {d:8.2f} gradi"
              f"   (atteso {atteso:8.2f})")


if FAI_FIGURA_5:
    import os
    import matplotlib.pyplot as plt
    print("Figura degli sfasamenti: calcolo LO e NLO (qualche decina di secondi)...")
    # Le energie: poche sotto la risonanza (delta ~ 0), poi un salto tra 90 e
    # 93 keV, dove cadono le due risonanze, e una griglia fitta fino a 10 MeV.
    # np.concatenate unisce due array in uno solo.
    energie = np.concatenate([np.linspace(0.005, 0.090, 5),
                              np.linspace(0.093, 10.0, 300)])#la prima linspace termina a 90 keV e la seconda comincia a 93 keV, nel centro di massa. 
    # Tra queste due energie il codice non calcola alcun punto. 
    #Matplotlib collega i due estremi con un segmento. 
    #Quindi dalla figura puoi vedere il salto di fase, ma per stabilire dove cade l’attraversamento dei 90° serve il passo 6.
    ordine_iniziale = ORDINE          # lo ricordiamo per ripristinarlo alla fine
    curve = {}                        # dizionario vuoto, lo riempiamo nel ciclo
    for ordine in ["LO", "NLO"]:
        imposta_ordine(ordine)
        # "[sfasamento(E) for E in energie]" e' una "list comprehension": crea
        # la lista dei delta, uno per ogni energia, in una sola riga.
        curve[ordine] = np.degrees([sfasamento(E) for E in energie]) #Per ogni energia della griglia, calcola lo sfasamento. 
        #Converti tutti i risultati in gradi e conservali sotto il nome dell’ordine usato. 
        #Il ciclo lo fa prima con il potenziale LO e poi con il potenziale NLO. 
        #Alla fine imposta_ordine(ordine_iniziale) ripristina l’ordine con cui avevi iniziato, così il passo 6 userà quello scelto da te.
    imposta_ordine(ordine_iniziale)

    # fig e' la figura intera, ax il riquadro con gli assi in cui disegniamo.
    fig, ax = plt.subplots(figsize=(6.3, 3.9))      # dimensioni in pollici
    ax.axhline(0.0, color="#bbbbbb", linewidth=0.8, zorder=0)
    ax.plot(2 * energie, curve["LO"], color="#7a7a7a", linestyle="--",
            linewidth=1.6, label="LO")
    ax.plot(2 * energie, curve["NLO"], color="#1f5fa8", linewidth=1.6, label="NLO")
    # r"..." = stringa "grezza": le barre rovesciate passano intatte a LaTeX.
    ax.set_xlabel(r"$E_\mathrm{lab}$ [MeV]")
    ax.set_ylabel(r"$\delta_0$ [gradi]")
    ax.set_xlim(0,20)#se vuoi zoomare per vedere meglio salto
    ax.set_ylim(-40, 190)
    ax.set_yticks(range(-30, 181, 30))              # tacche ogni 30 gradi
    ax.grid(alpha=0.25, linewidth=0.6)
    ax.spines["top"].set_visible(False)              # niente cornice sopra e a destra
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    # La cartella "figure" viene creata accanto al file, se non esiste gia'.
    os.makedirs("figure", exist_ok=True)
    fig.savefig("figure/cap4_sfasamento.pdf")
    print("  salvata figure/cap4_sfasamento.pdf")
    plt.show()


# -----------------------------------------------------------------------------
# PASSO 6: L'ENERGIA DI RISONANZA
# -----------------------------------------------------------------------------
# Definizione: E_R e' l'energia in cui delta = 90 gradi, cioe' cos(delta) = 0,
# cioe' A cos(delta) = 0. Sotto la risonanza A cos > 0 (delta ~ 0), sopra
# A cos < 0 (delta ~ 180): E_R e' lo zero di A cos(delta).
#
# Perche' non basta una scansione fitta: Gamma/E_R ~ 3e-5. Per "vedere" la
# risonanza servirebbe un passo in energia di ~0.1 eV su 100 keV, cioe'
# un milione di punti. Invece:
# 1) una scansione grossolana (60 energie tra 10 e 500 keV) trova le due
#    energie tra cui A cos cambia segno;
# 2) la bisezione restringe quell'intervallo dimezzandolo a ogni passo:
#    si prende il punto medio, si guarda il segno, si tiene la meta' in cui
#    il segno cambia. Dopo n passi l'intervallo e' 2^n volte piu' piccolo.

def bisezione(f, a, b, tol=1e-12, max_iter=200):
    """Zero della funzione f tra a e b (f(a) e f(b) di segno opposto).
    Si ferma quando l'intervallo e' piu' piccolo di tol.
    Restituisce lo zero e il numero di dimezzamenti fatti."""
    fa = f(a)
    fb = f(b)
    # np.sign(x) vale +1, -1 o 0: confrontiamo i segni invece di fare fa * fb,
    # che al NLO (A cos ~ 1e33) potrebbe dare numeri troppo grandi.
    if np.sign(fa) == np.sign(fb):
        raise ValueError("bisezione: f(a) e f(b) hanno lo stesso segno")
    for n in range(1, max_iter + 1):
        m = 0.5 * (a + b)              # punto medio
        fm = f(m)
        if fm == 0.0 or (b - a) / 2.0 < tol:
            return m, n
        if np.sign(fm) == np.sign(fa):
            a, fa = m, fm              # lo zero sta nella meta' destra
        else:
            b, fb = m, fm              # lo zero sta nella meta' sinistra
    return 0.5 * (a + b), max_iter


def intervallo_risonanza(e_min=0.01, e_max=0.5, n_scan=60, **opzioni):
    """Scansione in energia: restituisce le due energie tra cui A cos(delta)
    passa da positivo a negativo, cioe' delta sale attraverso 90 gradi."""
    # np.geomspace: punti equispaziati in scala logaritmica (piu' fitti in basso).
    energie = np.geomspace(e_min, e_max, n_scan)
    A_cos = [ampiezze(E, **opzioni)[1] for E in energie]   # [1] = secondo valore
    for i in range(n_scan - 1):
        if A_cos[i] > 0 and A_cos[i + 1] < 0:
            return energie[i], energie[i + 1]
    raise ValueError("nessuna risonanza trovata nell'intervallo di scansione")


def trova_risonanza(intervallo=None, **opzioni):
    """Energia di risonanza E_R [MeV]: scansione + bisezione su A cos(delta).
    Se conosci gia' un intervallo che la contiene, passalo come
    intervallo=(a, b) e la scansione viene saltata (serve al passo 9)."""
    if intervallo is None:
        a, b = intervallo_risonanza(**opzioni)
    else:
        a, b = intervallo
    # La funzione da azzerare e' E -> A cos(delta(E)). "lambda" la crea al volo.
    E_R, n = bisezione(lambda E: ampiezze(E, **opzioni)[1], a, b)
    return E_R


if FAI_PASSO_6:
    print("=" * 60)
    print(f"PASSO 6 - energia di risonanza, ORDINE = {ORDINE}")
    print("=" * 60)
    a, b = intervallo_risonanza()
    print(f"  la scansione trova il cambio di segno tra {a * 1e3:.2f} e {b * 1e3:.2f} keV")
    E_R, n = bisezione(lambda E: ampiezze(E)[1], a, b)
    print(f"  bisezione: {n} dimezzamenti (tolleranza 1e-12 MeV)")
    print(f"  E_R = {E_R * 1e3:.3f} keV   (atteso LO 91.369, NLO 90.577;"
           f" sperimentale {E_R_ESP * 1e3:.2f})")
    print(f"  controllo: delta(E_R) = {np.degrees(sfasamento(E_R)):.4f} gradi   (atteso 90.0000)")

    scarto = (E_R - E_R_ESP)/E_R_ESP
    
    print(f"  scarto dal valore sperimentale: {100 * scarto:+.2f} %"
                   f"   (atteso LO -0.51 %, NLO -1.38 %)")


    

if FAI_ZOOM_5: #per ottenere la forma a curva caratteristica, al posto di lasciare a matlib il classico comportamento a segmento che congiunge i due punti 
    #tra 90 e 93keV, infittisco i valori delle energie rifacendo i calcoli con maggiore precisione in quel punto 
    #usando un passo ancora più piccolo nelle energie di quello usato all'inizio
    import matplotlib.pyplot as plt
    ordine_iniziale = ORDINE
    fig, ax = plt.subplots(figsize=(6.3, 3.9))
    # Per ogni ordine: nome, colore e stile della linea.
    for ordine, colore, stile in [("LO", "#7a7a7a", "--"), ("NLO", "#1f5fa8", "-")]:
        imposta_ordine(ordine)
        E_R = trova_risonanza()                      # passo 6
        dE_eV = np.linspace(-20.0, 20.0, 161)        # da -20 a +20 eV, passo 0.25 eV
        energie = E_R + dE_eV * 1e-6                 # da eV a MeV 
        delta = np.degrees([sfasamento(E) for E in energie])
        ax.plot(dE_eV, delta, color=colore, linestyle=stile, linewidth=1.6,
                label=f"{ordine}  ($E_R$ = {E_R * 1e3:.3f} keV)")
    imposta_ordine(ordine_iniziale)
    ax.set_xlabel(r"$E - E_R$ [eV]")
    ax.set_ylabel(r"$\delta_0$ [gradi]")
    ax.set_ylim(0, 180)
    ax.set_yticks([0, 45, 90, 135, 180])             # tacche utili per leggere Gamma
    ax.grid(alpha=0.25, linewidth=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    plt.show()

    # -----------------------------------------------------------------------------
# PASSO 7: LA LARGHEZZA DELLA RISONANZA
# -----------------------------------------------------------------------------
# Vicino a una risonanza stretta e isolata lo sfasamento ha la forma di
# Breit-Wigner (Eq. 4.10 del capitolo):
#
#     delta(E) ~ delta_bg + pi/2 + arctan( (E - E_R) / (Gamma/2) )
#
# con un fondo delta_bg che varia lentamente (qui trascurabile). Due modi di
# ricavare Gamma:
#
# (1) DALLA PENDENZA. Derivando in E = E_R: d(delta)/dE = 2/Gamma, quindi
#         Gamma = 2 / (d delta/dE)|_(E_R)
#     La derivata si fa con la differenza centrale
#         [delta(E_R + dE) - delta(E_R - dE)] / (2 dE).
#     ATTENZIONE: dE va confrontato con Gamma (pochi eV), non con E_R (91 keV).
#     Con dE = 10 eV si scavalca tutta la risonanza e Gamma esce sbagliata di
#     un fattore 5: la tabella stampata qui sotto lo mostra.
#
# (2) DAI PUNTI A 45 E 135 GRADI. Nella Breit-Wigner pura delta = 45 gradi in
#     E_R - Gamma/2 e 135 gradi in E_R + Gamma/2. Trovando i due punti con la
#     bisezione otteniamo le due mezze larghezze. Se sono uguali, la risonanza
#     e' simmetrica e il fondo e' davvero trascurabile: e' un controllo della
#     forma di Breit-Wigner, oltre che un secondo calcolo di Gamma.

HBAR = 6.582119569e-22      # costante di Planck ridotta [MeV s], per tau = hbar/Gamma


def larghezza_pendenza(E_R, dE=1e-8, **opzioni):
    """Gamma [MeV] dalla pendenza di delta in E_R. dE in MeV (1e-8 MeV = 0.01 eV)."""
    d_piu = sfasamento(E_R + dE, **opzioni)       # radianti
    d_meno = sfasamento(E_R - dE, **opzioni)
    pendenza = (d_piu - d_meno) / (2.0 * dE)      # radianti / MeV
    return 2.0 / pendenza #calcolo E_R 0.01eV e 0.01eV sotto e quindi distanza è 0.02eV totale 
#il return restituisce la derivata di delta con E, cioè \frac{2}{\Gamma}

def cot_sfasamento(E, **opzioni):
    """cot(delta) all'energia E, preso direttamente come A cos / A sin."""
    A_sin, A_cos = ampiezze(E, **opzioni)
    return A_cos / A_sin


def larghezza_cot(E_R, dE=1e-6, **opzioni):
    """Gamma [MeV] dalla pendenza di cot(delta) in E_R (metodo di riferimento).
    dE in MeV: 1e-6 MeV = 1 eV. Il risultato e' stabile per dE tra 1 e 10 eV."""
    c_piu = cot_sfasamento(E_R + dE, **opzioni)
    c_meno = cot_sfasamento(E_R - dE, **opzioni)
    pendenza = (c_piu - c_meno) / (2.0 * dE)      # 1 / MeV (negativa)
    return -2.0 / pendenza


def mezze_larghezze(E_R, Gamma, **opzioni):
    """Distanze da E_R [MeV] dei punti in cui delta vale 45 e 135 gradi.
    Gamma serve solo a scegliere la finestra di ricerca (10 Gamma per lato)."""
    finestra = 10.0 * Gamma
    # Lo zero di delta(E) - pi/4 sta tra E_R - finestra (delta ~ 0) ed E_R (delta = pi/2).
    E_45, n = bisezione(lambda E: sfasamento(E, **opzioni) - np.pi / 4, E_R - finestra, E_R)
    # Lo zero di delta(E) - 3pi/4 sta tra E_R (delta = pi/2) ed E_R + finestra (delta ~ pi).
    E_135, n = bisezione(lambda E: sfasamento(E, **opzioni) - 3 * np.pi / 4, E_R, E_R + finestra)
    return E_R - E_45, E_135 - E_R


def stima_WKB(E, r_fine=100.0, h_wkb=0.001):
    """Stima WKB della barriera all'energia E: restituisce l'inizio e la fine
    della barriera [fm] e l'esponente 2 * integrale di sqrt((V - E)/(hbar^2/2mu)) dr.
    La probabilita' di attraversare la barriera (penetrabilita') e' ~ exp(-esponente)."""
    rr = np.arange(1, int(round(r_fine / h_wkb)) + 1) * h_wkb   # da h_wkb a 100 fm
    V = V_totale(rr)
    # Cima della barriera: il massimo per r > 4 fm (come al passo 1).
    i_cima = np.argmax(np.where(rr > 4.0, V, -1e9))
    # np.where(condizione)[0] da' gli indici dove la condizione e' vera.
    # Inizio barriera: l'ultimo punto a sinistra della cima con V < E, piu' uno.
    i_inizio = np.where(V[:i_cima] < E)[0][-1] + 1
    # Fine barriera: il primo punto a destra della cima con V < E.
    i_fine = i_cima + np.where(V[i_cima:] < E)[0][0]
    # Integrale con la regola dei trapezi: somma delle medie tra punti vicini per h.
    f = np.sqrt((V[i_inizio:i_fine] - E) / H2M)
    integrale = np.sum(0.5 * (f[1:] + f[:-1])) * h_wkb
    return rr[i_inizio], rr[i_fine], 2.0 * integrale


if FAI_PASSO_7:
    print("=" * 60)
    print(f"PASSO 7 - larghezza della risonanza, ORDINE = {ORDINE}")
    print("=" * 60)
    E_R = trova_risonanza()
    print(f"  E_R = {E_R * 1e3:.3f} keV")

    # (a) Tabella del capitolo: Gamma al variare del passo della derivata,
    #     derivando delta (colonna 1) oppure cot(delta) (colonna 2).
    print("  Gamma [eV] al variare del passo dE:     da delta     da cot(delta)")
    for dE_eV in [1000.0, 100.0, 10.0, 1.0, 0.1, 0.01, 0.001]:
        G_d = larghezza_pendenza(E_R, dE=dE_eV * 1e-6)    # dE da eV a MeV
        G_c = larghezza_cot(E_R, dE=dE_eV * 1e-6)
        print(f"    dE = {dE_eV:8.3f} eV:            {G_d * 1e6:12.4f}   {G_c * 1e6:12.5f}")
    print("    (atteso: con delta serve dE <= 0.01 eV; con cot(delta) il valore e'")
    print("     stabile da 1 a 10 eV; sotto 0.01 eV entrambi risentono dell'arrotondamento)")

    # (b) Valore di riferimento: pendenza di cot(delta) con dE = 1 eV.
    Gamma = larghezza_cot(E_R)
    print(f"  Gamma (cot, dE = 1 eV) = {Gamma * 1e6:.4f} eV"
          f"   (atteso LO 2.8614, NLO 6.3379; sperimentale 5.57 +- 0.25)")

    # (c) Secondo metodo: punti a 45 e 135 gradi.
    meta_sx, meta_dx = mezze_larghezze(E_R, Gamma)
    print(f"  mezze larghezze: {meta_sx * 1e6:.4f} eV (45 gradi), {meta_dx * 1e6:.4f} eV"
          f" (135 gradi)   (atteso LO 1.4305 e 1.4309, NLO 3.168 e 3.170)")
    print(f"  somma = {(meta_sx + meta_dx) * 1e6:.3f} eV   (deve coincidere con Gamma)")

    # (d) Vita media tau = hbar / Gamma.
    tau = HBAR / Gamma
    print(f"  vita media tau = {tau:.3g} s   (atteso LO 2.3e-16, NLO 1.04e-16;"
          f" sperimentale 1.18e-16)")

    # (e) Stima WKB: perche' Gamma al NLO e' circa il doppio che al LO.
    r_in, r_out, esponente = stima_WKB(E_R)
    print(f"  barriera da {r_in:.2f} a {r_out:.2f} fm, esponente WKB = {esponente:.2f}"
          f"   (atteso LO 3.58 fm e 12.58; NLO 4.97 fm e 11.88)")
    print(f"  penetrabilita' ~ exp(-esponente) = {np.exp(-esponente):.2e}")


if FAI_FIGURA_7:
    import os
    import matplotlib.pyplot as plt
    print("Figura della risonanza: calcolo LO e NLO (qualche decina di secondi)...")
    ordine_iniziale = ORDINE
    fig, ax = plt.subplots(figsize=(6.3, 3.9))
    # Linee orizzontali punteggiate a 45 e 135 gradi: li' E - E_R = -+ Gamma/2.
    for livello in [45, 135]:
        ax.axhline(livello, color="#999999", linestyle=":", linewidth=0.9, zorder=0)
    # Per ogni ordine: nome, colore, stile della curva, forma dei punti.
    stili = [("LO", "#7a7a7a", "--", "s"), ("NLO", "#1f5fa8", "-", "o")]
    for ordine, colore, linea, simbolo in stili:
        imposta_ordine(ordine)
        E_R = trova_risonanza()
        Gamma = larghezza_cot(E_R)
        # Punti calcolati con Numerov, ogni 1.5 eV tra -15 e +15 eV.
        dE_punti = np.linspace(-15.0, 15.0, 21)
        delta_punti = np.degrees([sfasamento(E_R + x * 1e-6) for x in dE_punti])
        # Curva di Breit-Wigner con la Gamma della pendenza (fondo trascurato).
        dE_curva = np.linspace(-15.0, 15.0, 400)
        delta_BW = np.degrees(np.pi / 2 + np.arctan(dE_curva / (Gamma * 1e6 / 2)))
        ax.plot(dE_curva, delta_BW, color=colore, linestyle=linea, linewidth=1.4)
        ax.plot(dE_punti, delta_punti, linestyle="none", marker=simbolo, markersize=5,
                markerfacecolor="white", markeredgecolor=colore, markeredgewidth=1.3,
                label=rf"{ordine}: $\Gamma$ = {Gamma * 1e6:.3f} eV")
    imposta_ordine(ordine_iniziale)
    ax.set_xlabel(r"$E - E_R$ [eV]")
    ax.set_ylabel(r"$\delta_0$ [gradi]")
    ax.set_xlim(-15, 15)
    ax.set_ylim(0, 180)
    ax.set_yticks([0, 45, 90, 135, 180])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    os.makedirs("figure", exist_ok=True)
    fig.savefig("figure/cap4_risonanza.pdf")
    print("  salvata figure/cap4_risonanza.pdf")
    plt.show()


# -----------------------------------------------------------------------------
# PASSO 9: CONVERGENZA NUMERICA E SENSIBILITA' AI PARAMETRI
# -----------------------------------------------------------------------------
# Due domande diverse, che nel capitolo vanno tenute separate:
#
# (a) CONVERGENZA: i risultati dipendono dalle scelte NUMERICHE (passo h,
#     punti di raccordo)? Se cambiandole E_R e Gamma restano ferme, l'errore
#     del metodo e' piccolo. Tabella 4.6 del capitolo.
#
# (b) SENSIBILITA': quanto cambiano E_R e Gamma se cambiano i parametri
#     FISICI (C1, Lambda0, massa, r_alfa)? Mostra il fine-tuning: piccolissime
#     variazioni dei parametri spostano molto la risonanza. Tabella 4.7.
#
# Conclusione che le due tabelle insieme sostengono: l'incertezza dei
# risultati e' fisica (parametri), non numerica (metodo).

def risonanza_con(c1=None, lambda0=None, m_alfa=None, r_alfa=None):
    """E_R [MeV], Gamma [MeV] e delta a 1 e 5 MeV [gradi] con UN parametro fisico
    cambiato. None = "lascia il valore attuale". Alla fine rimette tutto com'era."""
    # Tutti i parametri che possiamo toccare: li dichiariamo global per poterli
    # cambiare, e li salviamo in una tupla per poterli ripristinare alla fine.
    global C1, LAMBDA0, A0, M_ALFA, R_ALFA, H2M, VC_ZERO
    salvati = (C1, LAMBDA0, A0, M_ALFA, R_ALFA, H2M, VC_ZERO)
    # "is not None" = "e' stato specificato". Ogni modifica aggiorna anche le
    # grandezze derivate (A0 da LAMBDA0, H2M dalla massa, VC_ZERO da r_alfa).
    if c1 is not None:
        C1 = c1
    if lambda0 is not None:
        LAMBDA0 = lambda0
        A0 = HBARC / LAMBDA0
    if m_alfa is not None:
        M_ALFA = m_alfa
        H2M = HBARC**2 / M_ALFA
    if r_alfa is not None:
        R_ALFA = r_alfa
        VC_ZERO = Z1Z2_E2 * np.sqrt(3.0) / (np.sqrt(np.pi) * R_ALFA)
    E_R = trova_risonanza()
    Gamma = larghezza_cot(E_R)
    d1 = np.degrees(sfasamento(1.0))
    d5 = np.degrees(sfasamento(5.0))
    # Ripristino: la tupla salvata viene "spacchettata" di nuovo nelle variabili.
    (C1, LAMBDA0, A0, M_ALFA, R_ALFA, H2M, VC_ZERO) = salvati
    return E_R, Gamma, d1, d5


if FAI_PASSO_9:
    print("=" * 60)
    print(f"PASSO 9 - convergenza e sensibilita', ORDINE = {ORDINE}")
    print("=" * 60)

    # (a) CONVERGENZA. Calcolo di riferimento: h = 0.01 fm, raccordo in 15 e 18 fm.
    E_rif = trova_risonanza()
    G_rif = larghezza_cot(E_rif)
    # Per le varianti partiamo da un intervallo di +-1 keV attorno a E_rif:
    # la risonanza non si sposta piu' di qualche eV, e risparmiamo la scansione.
    vicino = (E_rif - 1e-3, E_rif + 1e-3)
    print("  (a) Convergenza: variazioni rispetto a h = 0.01 fm, raccordo 15/18 fm")
    # Lista di (descrizione, dizionario di opzioni numeriche).
    varianti = [
        ("h = 0.02 fm                    ", dict(h=0.02)),
        ("h = 0.005 fm                   ", dict(h=0.005)),
        ("raccordo 12/15 fm              ", dict(r1=12.0, r2=15.0)),
        ("raccordo 20/25 fm, r_max 30 fm ", dict(r1=20.0, r2=25.0, r_max=30.0)),
    ]
    for descrizione, opzioni in varianti:
        E_v = trova_risonanza(intervallo=vicino, **opzioni)
        G_v = larghezza_cot(E_v, **opzioni)
        dE_eV = (E_v - E_rif) * 1e6
        dG_perc = 100.0 * (G_v / G_rif - 1.0)
        print(f"    {descrizione}: Delta E_R = {dE_eV:+.1e} eV,  Delta Gamma = {dG_perc:+.5f} %")
    print("    (atteso: Delta E_R sotto 1e-2 eV, Delta Gamma sotto 0.01 %)")
    # NOTA SUL RUMORE. Vicino alla risonanza delta ha un rumore di arrotondamento
    # di ~2e-7 rad, che nasce nella ricorrenza di Numerov: sotto la barriera la
    # soluzione cala verso l'esterno, e gli errori di arrotondamento eccitano la
    # componente che invece cresce. Con dE = 0.01 eV la differenza
    # delta(E_R + dE) - delta(E_R - dE) vale ~0.014 rad, quindi su Gamma il
    # rumore e' ~0.003 %. Variazioni di Gamma di quell'ordine (come quelle del
    # raccordo) NON sono un effetto fisico: sono il limite di precisione del
    # calcolo. Lo stesso rumore spiega l'ultima cifra con dE = 0.001 eV al passo 7.
    

    # (b) SENSIBILITA'. Un parametro alla volta, gli altri al valore di riferimento.
    print("  (b) Sensibilita' ai parametri fisici:")
    E0, G0, d1_0, d5_0 = risonanza_con()          # nessuna modifica = riferimento
    if ORDINE == "LO":
        casi = [
            ("Lambda0 113.40 -> 113.45 MeV  ", dict(lambda0=113.45)),
            ("C1 -12.538 -> -12.5385 MeV    ", dict(c1=-12.5385)),
            ("m = 4u = 3725.98 MeV          ", dict(m_alfa=4 * 931.49410)),
            ("m = 4 m_N = 3755.67 MeV       ", dict(m_alfa=4 * 938.91852)),
            ("r_alfa = 1.2 fm               ", dict(r_alfa=1.2)),
        ]
        attesi = "atteso: 93.79/3.63, 91.21/2.82, 92.15/3.10, 75.64/0.44, 196.4/913"
    else:
        casi = [
            ("C1 +0.5 %                     ", dict(c1=1.005e5)),
            ("C1 -0.5 %                     ", dict(c1=0.995e5)),
            ("m = 4u = 3725.98 MeV          ", dict(m_alfa=4 * 931.49410)),
            ("m = 4 m_N = 3755.67 MeV       ", dict(m_alfa=4 * 938.91852)),
            ("r_alfa = 1.2 fm               ", dict(r_alfa=1.2)),
            ("r_alfa = 1.6 fm               ", dict(r_alfa=1.6)),
        ]
        attesi = "atteso E_R: 90.35-90.80 (C1), 91.24, 77.28, 95.17, 85.11"
    print(f"    {'riferimento':31s}: E_R = {E0 * 1e3:8.3f} keV, Gamma = {G0 * 1e6:8.3f} eV")
    for descrizione, modifica in casi:
        E_m, G_m, d1_m, d5_m = risonanza_con(**modifica)
        print(f"    {descrizione}: E_R = {E_m * 1e3:8.3f} keV, Gamma = {G_m * 1e6:8.3f} eV,"
              f"  Delta delta(1 MeV) = {d1_m - d1_0:+.2f}, (5 MeV) = {d5_m - d5_0:+.2f} gradi")
    print(f"    ({attesi})")


if FAI_FIGURA_9:
    import os
    import matplotlib.pyplot as plt
    ordine_iniziale = ORDINE
    # Due riquadri uno sopra l'altro: (2, 1) = 2 righe, 1 colonna.
    fig, (ax_alto, ax_basso) = plt.subplots(2, 1, figsize=(6.3, 6.0))
    r_fig = np.linspace(0.0, 70.0, 7001)
    for ordine, colore, linea in [("LO", "#7a7a7a", "--"), ("NLO", "#1f5fa8", "-")]:
        imposta_ordine(ordine)
        V = V_totale(r_fig)
        ax_alto.plot(r_fig, V, color=colore, linestyle=linea, linewidth=1.6, label=ordine)
        ax_basso.plot(r_fig, V, color=colore, linestyle=linea, linewidth=1.6, label=ordine)
    imposta_ordine(ordine_iniziale)
    # In alto: buca e barriera nei primi 10 fm (il nocciolo NLO esce dal grafico).
    ax_alto.axhline(0.0, color="#bbbbbb", linewidth=0.8, zorder=0)
    ax_alto.set_xlim(0, 10)
    ax_alto.set_ylim(-10, 10)
    ax_alto.set_ylabel(r"$V(r)$ [MeV]")
    # annotate: testo in xytext con una freccia che punta in xy (coordinate dei dati).
    ax_alto.annotate("nocciolo NLO\n(fino a $10^5$ MeV)", xy=(2.22, 9.0), xytext=(0.5, 5.0),
                     fontsize=8, arrowprops=dict(arrowstyle="->", linewidth=0.8))
    ax_alto.legend(frameon=False)
    # In basso: ingrandimento della barriera, con l'energia della risonanza.
    E_R_esp = 0.09184
    ax_basso.axhline(E_R_esp, color="black", linestyle=":", linewidth=1.0)
    ax_basso.text(10, E_R_esp - 0.07, r"$E_R = 91.84$ keV (sperimentale)", fontsize=8)
    ax_basso.set_xlim(0, 70)
    ax_basso.set_ylim(-0.1, 1.1)
    ax_basso.set_xlabel(r"$r$ [fm]")
    ax_basso.set_ylabel(r"$V(r)$ [MeV]")
    for asse in [ax_alto, ax_basso]:
        asse.spines["top"].set_visible(False)
        asse.spines["right"].set_visible(False)
    fig.tight_layout()
    os.makedirs("figure", exist_ok=True)
    fig.savefig("figure/cap4_potenziale.pdf")
    print("  salvata figure/cap4_potenziale.pdf")
    plt.show()

    # -----------------------------------------------------------------------------
# FIGURA 10: LA FUNZIONE D'ONDA ALLA RISONANZA
# -----------------------------------------------------------------------------
# Normalizziamo u ad ampiezza asintotica 1: dividiamo la u di Numerov per
# A = sqrt((A sin)^2 + (A cos)^2). Oltre 18 fm usiamo la forma esatta
# cos(delta) F0 + sin(delta) G0, che attraversa la barriera fino a r_t e oltre.

def onda_normalizzata(E, r_fine=150.0, n_esterni=400):
    """r [fm] e u(r) normalizzata ad ampiezza asintotica 1, da 0 a r_fine fm."""
    griglia, u = funzione_onda(E)
    A_sin, A_cos = ampiezze(E)
    A = np.hypot(A_sin, A_cos)              # np.hypot(x, y) = sqrt(x^2 + y^2)
    delta = np.arctan2(A_sin, A_cos)
    k, eta = k_e_eta(E)
    interno = griglia <= 18.0               # "maschera": True dove r <= 18 fm
    r_est = np.linspace(18.0, r_fine, n_esterni)[1:]   # [1:] salta 18 fm, gia' presente
    u_est = []
    for x in r_est:
        F, G = funzioni_coulomb(eta, k * x)
        u_est.append(np.cos(delta) * F + np.sin(delta) * G)
    r_tot = np.concatenate([griglia[interno], r_est])
    u_tot = np.concatenate([u[interno] / A, np.array(u_est)])
    return r_tot, u_tot


if FAI_FIGURA_10:
    import os
    import matplotlib.pyplot as plt
    print("=" * 60)
    print("FIGURA 10 - funzione d'onda alla risonanza (circa un minuto)")
    print("=" * 60)
    ordine_iniziale = ORDINE
    fig, ax = plt.subplots(figsize=(6.3, 3.9))
    # (ordine, distanza da E_R in MeV, colore, stile, etichetta)
    casi_onda = [
        ("LO",  0.0,   "#7a7a7a", "--", r"LO, $E = E_R$"),
        ("NLO", 0.0,   "#1f5fa8", "-",  r"NLO, $E = E_R$"),
        ("LO",  -1e-3, "#b0b0b0", ":",  r"LO, $E = E_R - 1$ keV"),
    ]
    for ordine, distanza, colore, linea, etichetta in casi_onda:
        imposta_ordine(ordine)
        E = trova_risonanza() + distanza
        r_onda, u_onda = onda_normalizzata(E)
        amplificazione = np.max(np.abs(u_onda[r_onda < 6.0]))   # massimo nella buca
        print(f"  {ordine:3s}, E = {E * 1e3:9.4f} keV:  max |u| nella buca = {amplificazione:8.1f}")
        ax.plot(r_onda, np.abs(u_onda), color=colore, linestyle=linea, linewidth=1.5,
                label=etichetta)
    imposta_ordine(ordine_iniziale)
    ax.axvline(18.0, color="#cccccc", linewidth=0.8, zorder=0)
    ax.axvline(Z1Z2_E2 / E_R_ESP, color="#cccccc", linewidth=0.8, zorder=0)
    ax.text(19.5, 2e-3, "raccordo (18 fm)", fontsize=8, color="#666666")
    ax.text(Z1Z2_E2 / E_R_ESP + 1.5, 2e-3, r"$r_t \simeq 63$ fm", fontsize=8, color="#666666")
    ax.set_yscale("log")
    ax.set_xlim(0, 150)
    ax.set_ylim(1e-3, 1e4)
    ax.set_xlabel(r"$r$ [fm]")
    ax.set_ylabel(r"$|u(r)|$  (ampiezza asintotica 1)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, loc="upper right", fontsize=9)
    fig.tight_layout()
    os.makedirs("figure", exist_ok=True)
    fig.savefig("figure/cap4_funzione_onda.pdf")
    print("  salvata figure/cap4_funzione_onda.pdf")
    plt.show()

    # -----------------------------------------------------------------------------
# FIGURA 11: LA FUNZIONE D'ONDA E LO SFASAMENTO, IN SCALA LINEARE
# -----------------------------------------------------------------------------
# Sopra la barriera la funzione d'onda oscilla, e lo sfasamento si vede a occhio.
# Disegniamo tre curve alla stessa energia, tutte con ampiezza 1 a grande distanza:
#   - F0: la soluzione del solo Coulomb puntiforme (delta = 0), il riferimento;
#   - u(r) al LO e al NLO: fuori dal potenziale nucleare sono la stessa onda di F0,
#     ma spostata verso l'interno di circa delta/k.
# Qui u e' divisa per A = sqrt((A sin)^2 + (A cos)^2), cosi' fuori vale
# cos(delta) F0 + sin(delta) G0, cioe' sin(fase di F0 + delta).
FAI_FIGURA_11 = True
E_FIGURA_11 = 5.0            # energia nel centro di massa [MeV]

if FAI_FIGURA_11:
    import os
    import matplotlib.pyplot as plt
    print("=" * 60)
    print(f"FIGURA 11 - funzione d'onda e sfasamento a E = {E_FIGURA_11} MeV")
    print("=" * 60)
    ordine_iniziale = ORDINE
    E = E_FIGURA_11
    R_FINE = 30.0
    k, eta = k_e_eta(E)

    def zeri(x, y):
        """Punti in cui la curva y(x) attraversa lo zero (interpolazione lineare)."""
        i = np.where(np.sign(y[:-1]) * np.sign(y[1:]) < 0)[0]
        return x[i] - y[i] * (x[i + 1] - x[i]) / (y[i + 1] - y[i])

    fig, ax = plt.subplots(figsize=(6.3, 3.9))
    ax.axhline(0.0, color="#bbbbbb", linewidth=0.8, zorder=0)
    # (a) Solo Coulomb: F0 su una griglia rada (mpmath e' lento), da 0.1 a 30 fm.
    r_C = np.linspace(0.1, R_FINE, 300)
    F_C = np.array([funzioni_coulomb(eta, k * x)[0] for x in r_C])
    ax.plot(r_C, F_C, color="black", linestyle=":", linewidth=1.4,
            label=r"solo Coulomb, $F_0$ ($\delta_0 = 0$)")
    zeri_C = zeri(r_C, F_C)
    # (b) Le due funzioni d'onda vere, normalizzate ad ampiezza asintotica 1.
    livello = {"LO": -1.28, "NLO": 1.28}     # altezza a cui disegnare la freccia
    for ordine, colore, linea in [("LO", "#7a7a7a", "--"), ("NLO", "#1f5fa8", "-")]:
        imposta_ordine(ordine)
        griglia, u = funzione_onda(E, r_max=R_FINE)
        A_sin, A_cos = ampiezze(E)
        delta = np.arctan2(A_sin, A_cos)
        u_norm = u / np.hypot(A_sin, A_cos)
        ax.plot(griglia, u_norm, color=colore, linestyle=linea, linewidth=1.6,
                label=rf"{ordine}: $\delta_0 = {np.degrees(delta):.0f}^\circ$")
        # Freccia: da uno zero di F0 (oltre 20 fm) allo zero corrispondente di u,
        # che e' il primo zero di u alla sua sinistra.
        z_C = zeri_C[zeri_C > 20.0][0]
        z_u = zeri(griglia, u_norm)
        z_u = z_u[z_u < z_C][-1]
        print(f"  {ordine:3s}: delta = {np.degrees(delta):7.2f} gradi, delta/k = {delta / k:.2f} fm,"
              f"  spostamento dello zero = {z_C - z_u:.2f} fm")
        y = livello[ordine]
        ax.annotate("", xy=(z_u, y), xytext=(z_C, y),
                    arrowprops=dict(arrowstyle="->", color=colore, linewidth=1.2))
        ax.plot([z_C, z_C], [0, y], color="black", linewidth=0.6, linestyle=":")
        ax.plot([z_u, z_u], [0, y], color=colore, linewidth=0.6, linestyle=":")
        ax.text(0.5 * (z_C + z_u), y + (0.07 if y > 0 else -0.07),
                "$" + f"{z_C - z_u:.1f}".replace(".", "{,}") + "$ fm", color=colore, fontsize=8,
                ha="center", va="bottom" if y > 0 else "top")
    imposta_ordine(ordine_iniziale)
    ax.set_xlim(0, R_FINE)
    ax.set_ylim(-2.1, 1.75)
    ax.set_xlabel(r"$r$ [fm]")
    ax.set_ylabel(r"$u(r)$  (ampiezza asintotica 1)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, fontsize=8.5, loc="lower left", ncol=3, columnspacing=1.2,
              handlelength=1.8)
    fig.tight_layout()
    os.makedirs("figure", exist_ok=True)
    fig.savefig("figure/cap4_onda_sfasamento.pdf")
    print("  salvata figure/cap4_onda_sfasamento.pdf")
    plt.show()
