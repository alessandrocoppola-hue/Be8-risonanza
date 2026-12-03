# =============================================================================
# figura_fit.py
# Figura della sezione sul fit: sfasamenti misurati e curve calcolate.
# Prima va eseguito curve_sfasamenti (che scrive i due file di testo).
# Uso:  python figura_fit.py      ->  figure/cap4_fit_sfasamenti.pdf
# =============================================================================
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

E, pub, n160, n170, n180, lo = np.loadtxt("curve_sfasamenti.txt", unpack=True)
Ed, dd, sd = np.loadtxt("dati_afzal.txt", unpack=True)
E_MAX_FIT = 5.5

BLU, ARANCIO, GRIGIO = "#1f5fa8", "#d9480f", "#666666"
fig, ax = plt.subplots(figsize=(7.2, 4.6))
# banda: variazione del NLO nuovo fra Lambda = 160 e 180 MeV
basso = np.minimum(np.minimum(n160, n170), n180)
alto = np.maximum(np.maximum(n160, n170), n180)
ax.fill_between(E, basso, alto, color=ARANCIO, alpha=0.25, lw=0,
                label=r"NLO nuovo, $\Lambda=160$–$180$ MeV")
ax.plot(E, lo, color=GRIGIO, ls=":", lw=1.6, label="LO ")
ax.plot(E, pub, color=BLU, ls="--", lw=1.8, label=r"NLO \cite{filandri2025}, $\Lambda=140$ MeV")
ax.plot(E, n160, color=ARANCIO, lw=1.8, label=r"NLO , $\Lambda=160$ MeV")
nel_fit = Ed <= E_MAX_FIT
ax.errorbar(Ed[nel_fit], dd[nel_fit], yerr=sd[nel_fit], fmt="o", color="black", ms=4,
            capsize=2, lw=1, label="dati nel fit (Afzal et al. 1969)")
ax.errorbar(Ed[~nel_fit], dd[~nel_fit], yerr=sd[~nel_fit], fmt="o", mfc="white", color="black",
            ms=4, capsize=2, lw=1, label="dati di controllo")
ax.axvline(E_MAX_FIT, color=GRIGIO, ls=(0, (1, 2)), lw=1)
ax.text(E_MAX_FIT + 0.12, 150, "limite del fit", color=GRIGIO, fontsize=9)
ax.set_xlim(0, 12)
ax.set_ylim(-40, 190)
ax.set_xlabel(r"$E$ (centro di massa) [MeV]")
ax.set_ylabel(r"$\delta_0$ [gradi]")
ax.legend(frameon=False, fontsize=8.5, loc="lower left")
fig.tight_layout()
os.makedirs("figure", exist_ok=True)
fig.savefig("figure/cap4_fit_sfasamenti.pdf")
fig.savefig("figure/cap4_fit_sfasamenti.png", dpi=110)
print("salvata figure/cap4_fit_sfasamenti.pdf")
