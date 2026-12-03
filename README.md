# Be8-risonanza
Codice completo, con le istruzioni per l'esecuzione di "Risonanze di scattering in teoria effiace: applicazione allo stato 0+ del Be8"
di ALESSANDRO COPPOLA (CORSO DI LAUREA IN FISICA, UNIVERSITÀ DEL SALENTO, anno accademico 2025/2026; relatore: LUCA GIRLANDA).

I programmi calcolano gli sfasamenti alfa-alfa in onda S, l'energia E_R e la larghezza Gamma della risonanza 0+ del 8Be con il potenziale di Filandri et al. (2025), al LO e al NLO, con due metodi indipendenti (Numerov con raccordo alle funzioni di Coulomb, e complex scaling), e rifanno il fit delle costanti del potenziale.

Unità in tutti i file: energie in MeV, lunghezze in fm.

I file

alfa_alfa.py	Numerov e raccordo con le funzioni di Coulomb: potenziale, sfasamenti, E_R, Gamma, convergenza e sensibilità ai parametri, figure.
complex_scaling_passi.py	Complex scaling con il Numerov matriciale: E_R e Gamma dall'autovalore complesso, robustezza in theta, R e h, ricerca di altri poli.
alfa_fisica.h	La stessa fisica di alfa_alfa.py in C++ (potenziale, Numerov, funzioni di Coulomb, E_R, Gamma) e i dati di Afzal et al. (1969).
fit_costanti.cpp	Fit delle costanti al LO e al NLO; stampa tutti i numeri della sezione sul fit. Usa alfa_fisica.h.
controllo_complex_scaling.py	Controllo indipendente delle costanti del fit con il complex scaling.
curve_sfasamenti.cpp	Scrive le curve degli sfasamenti e i dati in due file di testo. Usa alfa_fisica.h.
figura_fit.py	Disegna la figura del fit a partire dai due file di testo.

I due programmi principali in Python sono divisi in passi, che si accendono e si spengono con gli interruttori FAI_PASSO_... e FAI_FIGURA_... in testa al file. Ogni passo stampa i propri risultati accanto ai valori attesi: se coincidono, il calcolo è stato riprodotto.

Che cosa serve
Python 3 con i pacchetti di requirements.txt:
pip install -r requirements.txt
Un compilatore C++17 (ad esempio g++) per i due programmi in C++.

Versioni con cui i risultati sono stati verificati: g++ 13.3, NumPy 2.5.3, SciPy 1.18.1, Matplotlib 3.11.2, mpmath 1.4.1.

Come si eseguono
Programma	Comando	Tempo indicativo
alfa_alfa.py	python alfa_alfa.py (una volta per ordine, vedi sotto)	50 s per ordine
complex_scaling_passi.py	python complex_scaling_passi.py	3 min
fit_costanti.cpp	g++ -O2 -std=c++17 fit_costanti.cpp -o fit_costanti e poi ./fit_costanti	10 s
controllo_complex_scaling.py	python controllo_complex_scaling.py	5 s
curve_sfasamenti.cpp	g++ -O2 -std=c++17 curve_sfasamenti.cpp -o curve_sfasamenti e poi ./curve_sfasamenti	pochi secondi
figura_fit.py	python figura_fit.py (dopo ./curve_sfasamenti)	pochi secondi

Note:

alfa_alfa.py tratta un ordine alla volta. Va eseguito due volte: una con ORDINE = "LO" e una con ORDINE = "NLO" (la variabile è in testa al file), con gli interruttori dei passi che interessano messi a True.
Le figure sono salvate nella cartella figure/ e mostrate a schermo; l'esecuzione prosegue quando si chiude la finestra. Per salvarle senza aprire finestre:
MPLBACKEND=Agg python alfa_alfa.py
alfa_fisica.h deve stare nella stessa cartella dei due file .cpp.

Risultati principali

Con le costanti pubblicate, i due metodi danno gli stessi valori:

Ordine	E_R [keV]	Gamma [eV]
LO	91.369	2.8614
NLO	90.577	6.3379

Valori sperimentali di riferimento: E_R = 91.84 keV, Gamma = 5.57 ± 0.25 eV.

Le costanti del nuovo fit e le osservabili che ne derivano sono stampate da fit_costanti (parte 4).

Riferimenti
Filandri et al., Phys. Rev. C 112, 044006 (2025): il potenziale.
S. A. Afzal, A. A. Z. Ahmad, S. Ali, Rev. Mod. Phys. 41, 247 (1969): gli sfasamenti misurati.
M. Pillai, J. Goglio, T. G. Walker, Am. J. Phys. 80, 1017 (2012): il Numerov matriciale.


Parte del codice è stata scritta con l'ausilio di un assistente basato su un modello LLM (in particolare
le funzioni di Coulomb in C++, la ricerca delle radici, la produzione delle
figure). Tutte le funzioni sono state verificate dall'autore con i
controlli descritti sopra.


Licenza

Codice distribuito con licenza MIT (file LICENSE).
