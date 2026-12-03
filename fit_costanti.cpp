// =============================================================================
// fit_costanti.cpp
//
// Rifa' il fit delle costanti del potenziale alfa-alfa (Filandri et al. 2025) e
// stampa tutti i numeri della sezione "Un nuovo fit delle costanti" del Capitolo 4.
//
// COME SI USA (alfa_fisica.h deve stare nella stessa cartella)
//     g++ -O2 -std=c++17 fit_costanti.cpp -o fit_costanti
//     ./fit_costanti
// Ci mette meno di un minuto. Non serve ROOT.
//
// COSA FA
//   Parte 1: controlla le costanti pubblicate (energia, larghezza, chi2).
//   Parte 2: fit al LO.  Due costanti (C1, Lambda0), due misure (E_R, Gamma).
//   Parte 3: fit al NLO, per ogni cutoff Lambda.
//            C1 fisso, C2 mette la risonanza a E_R, Lambda0 rende minimo il chi2
//            degli sfasamenti. La larghezza NON entra nel fit: e' una previsione.
//   Parte 4: le costanti finali (arrotondate) e le osservabili che danno.
//   Parte 5: tre prove che spiegano perche' non si lasciano libere tutte le costanti.
//
// La fisica (potenziale, Numerov, raccordo con le funzioni di Coulomb, E_R, Gamma,
// dati di Afzal, chi2) sta in alfa_fisica.h ed e' la stessa di alfa_alfa.py.
// Unita': energie in MeV, lunghezze in fm.
// =============================================================================
#include "alfa_fisica.h"
#include <cstdio>
#include <map>
#include <vector>
using namespace alfa;

// ----------------------------------------------------------------------------
// LE MISURE E LE SCELTE DEL FIT
// ----------------------------------------------------------------------------
const double E_R_ESP   = 0.09184;   // MeV: energia della risonanza (ENSDF)
const double GAMMA_ESP = 5.57e-6;   // MeV: larghezza misurata
const double GAMMA_ERR = 0.25e-6;   // MeV: suo errore
const double E_MAX_FIT = 5.5;       // MeV (c.m.): si usano gli sfasamenti fino a qui (18 punti)
const double C1_NLO    = 1.0e5;     // MeV: altezza del nocciolo al NLO, tenuta fissa
const double DE_FIT    = 1e-5;      // MeV: passo della derivata per Gamma dentro il fit (10 eV)

void titolo(const char* t) {
    printf("\n======================================================================\n%s\n", t);
    printf("======================================================================\n");
}

// chi2 degli sfasamenti nel fit (18 punti) e fuori dal fit (10 punti di controllo)
double chi2Fit(const Potenziale& p)       { return chi2Sfasamenti(p, 0.0, E_MAX_FIT); }
double chi2Controllo(const Potenziale& p) { return chi2Sfasamenti(p, E_MAX_FIT + 1e-9, 1e9); }

// Stampa che cosa da' un insieme di costanti
void stampaSet(const char* nome, const Potenziale& p) {
    const double ER = trovaE_R(p);
    const double G = larghezza(p, ER);
    printf("  %-18s E_R = %7.3f keV   Gamma = %6.4f eV   chi2 fit = %7.1f/18   chi2 controllo = %8.1f/10\n",
           nome, ER * 1e3, G * 1e6, chi2Fit(p), chi2Controllo(p));
}

// ----------------------------------------------------------------------------
// PARTE 2: FIT AL LO
// ----------------------------------------------------------------------------
// Passi: (1) scelgo Lambda0; (2) giro C1 finche' la risonanza cade a E_R;
//        (3) calcolo Gamma; (4) cambio Lambda0 finche' Gamma e' quella voluta.
struct LO { double C1, L0; };

LO fitLO(double Gamma_voluta) {
    Potenziale p{-7.43, 77.0, 0.0, 140.0};
    double C1 = -7.43;
    // f(Lambda0) = ln(Gamma / Gamma_voluta): vale zero quando la larghezza e' quella giusta
    auto f = [&](double L0) {
        p.L0 = L0;                                                              // passo 1
        C1 = fissaPosizione(p, &Potenziale::C1, C1, E_R_ESP, 1e-4, 1e-13);      // passo 2
        return std::log(larghezza(p, E_R_ESP, DE_FIT) / Gamma_voluta);          // passo 3
    };
    const double fa = f(65.0), fb = f(95.0);
    const double L0 = brentRadice(f, 65.0, 95.0, fa, fb, 1e-9);                 // passo 4
    f(L0);                                   // lascia C1 sul valore della soluzione
    return LO{C1, L0};
}

// ----------------------------------------------------------------------------
// PARTE 3: FIT AL NLO A LAMBDA FISSO
// ----------------------------------------------------------------------------
// Per un Lambda dato, tutto dipende dal solo Lambda0:
//   C2 e' fissato dalla posizione della risonanza, poi si calcolano Gamma e chi2.
struct Punto { double C2, Gamma, chi2; bool ok; };

class Profilo {
public:
    Profilo(double Lambda, double C1 = C1_NLO) : L_(Lambda), C1_(C1) {}

    Punto valuta(double L0) {
        auto it = noti_.find(L0);
        if (it != noti_.end()) return it->second;            // gia' calcolato
        Potenziale p{C1_, L0, stimaC2(L0), L_};
        Punto r{0.0, 0.0, 1e9, false};
        try {
            r.C2 = fissaPosizione(p, &Potenziale::C2, p.C2, E_R_ESP, 1e-3, 1e-12);
            r.Gamma = larghezza(p, E_R_ESP, DE_FIT);
            r.chi2 = chi2Fit(p);
            r.ok = true;
        } catch (const std::exception&) {}                   // nessuna risonanza: punto scartato
        return noti_[L0] = r;
    }
    // chi2 da rendere minimo. con_gamma = false: solo sfasamenti (il fit vero).
    //                         con_gamma = true:  si aggiunge il termine della larghezza (controllo).
    double chi2(double L0, bool con_gamma) {
        const Punto r = valuta(L0);
        if (!r.ok) return 1e9;
        return r.chi2 + (con_gamma ? std::pow((r.Gamma - GAMMA_ESP) / GAMMA_ERR, 2) : 0.0);
    }
    double Lambda() const { return L_; }

private:
    // Valore di partenza per C2: retta per i due punti gia' calcolati piu' vicini.
    double stimaC2(double L0) const {
        double xa = 0, xb = 0, ca = 0, cb = 0; int n = 0;
        for (const auto& kv : noti_) {
            if (!kv.second.ok) continue;
            const double d = std::fabs(kv.first - L0);
            if (n == 0 || d < std::fabs(xa - L0)) { xb = xa; cb = ca; xa = kv.first; ca = kv.second.C2; ++n; }
            else if (n == 1 || d < std::fabs(xb - L0)) { xb = kv.first; cb = kv.second.C2; ++n; }
        }
        if (n == 0) return partenza();
        if (n == 1) return ca;
        return ca + (cb - ca) / (xb - xa) * (L0 - xa);
    }
    // C2 a Lambda0 = 443.851 MeV per i vari Lambda: serve solo come primo tentativo.
    double partenza() const {
        static const std::map<double, double> tab = {
            {120.0, -43.4409}, {130.0, -49.7926}, {140.0, -56.8596}, {150.0, -64.8718},
            {160.0, -74.1221}, {170.0, -84.9668}, {180.0, -97.8319}};
        auto it = tab.find(L_);
        return it != tab.end() ? it->second : -74.1221 - 1.1 * (L_ - 160.0);
    }
    double L_, C1_;
    std::map<double, Punto> noti_;
};

// Valori di Lambda0 su cui si guarda il chi2 per primo: si parte dal valore
// pubblicato e ci si allontana, cosi' ogni C2 parte da quello del punto accanto.
std::vector<double> griglia() {
    std::vector<double> g = {443.851};
    for (double x = 420.0; x >= 320.0; x -= 20.0) g.push_back(x);
    for (double x : {470.0, 500.0, 550.0, 600.0, 650.0, 700.0, 800.0, 900.0, 1000.0}) g.push_back(x);
    return g;
}

struct Minimo {
    bool trovato;                 // false: il chi2 scende fino al bordo della griglia
    double L0, chi2;              // posizione e valore del minimo
    double L0_basso, L0_alto;     // dove il chi2 e' salito di 1 (l'errore su Lambda0)
    Punto q;                      // C2, Gamma e chi2 degli sfasamenti nel minimo
};

Minimo minimizza(Profilo& prof, bool con_gamma) {
    Minimo m{};
    // 1) chi2 sulla griglia
    std::vector<double> xs;
    for (double x : griglia()) if (prof.chi2(x, con_gamma) < 1e8) xs.push_back(x);
    std::sort(xs.begin(), xs.end());
    size_t i = 0;
    for (size_t j = 1; j < xs.size(); ++j)
        if (prof.chi2(xs[j], con_gamma) < prof.chi2(xs[i], con_gamma)) i = j;
    m.trovato = (i > 0 && i + 1 < xs.size());
    m.L0 = xs[i];
    // 2) se il minimo sta dentro la griglia lo si raffina (metodo della sezione aurea:
    //    si stringe l'intervallo attorno al minimo, come la bisezione fa con uno zero)
    if (m.trovato) {
        double a = xs[i - 1], b = xs[i + 1];
        const double R = 0.6180339887;
        while (b - a > 0.05) {
            const double c = b - R * (b - a), d = a + R * (b - a);
            if (prof.chi2(c, con_gamma) < prof.chi2(d, con_gamma)) b = d; else a = c;
        }
        m.L0 = 0.5 * (a + b);
    }
    m.chi2 = prof.chi2(m.L0, con_gamma);
    m.q = prof.valuta(m.L0);
    // 3) errore su Lambda0: i due punti in cui il chi2 vale (minimo + 1)
    auto estremo = [&](int verso) {
        auto h = [&](double t) { return prof.chi2(t, con_gamma) - m.chi2 - 1.0; };
        double dentro = m.L0;
        std::vector<double> lato;
        for (double x : xs) if ((x - m.L0) * verso > 0) lato.push_back(x);
        if (verso < 0) std::reverse(lato.begin(), lato.end());
        for (double x : lato) {
            if (h(x) > 0.0) return brentRadice(h, dentro, x, h(dentro), h(x), 1e-2);
            dentro = x;
        }
        return verso < 0 ? xs.front() : xs.back();           // non sale di 1 prima del bordo
    };
    m.L0_basso = estremo(-1);
    m.L0_alto = estremo(+1);
    return m;
}

// =============================================================================
int main() {
    // ------------------------------------------------------------------ parte 1
    titolo("PARTE 1: le costanti pubblicate");
    stampaSet("LO pubblicato", {-12.538, 113.4, 0.0, 140.0});
    stampaSet("NLO pubblicato", {1.0e5, 443.851, -56.884, 140.0});
    printf("  (atteso: 91.369 keV, 2.8614 eV, 2825.2, 13937.3;  90.577 keV, 6.3379 eV, 247.5, 583.4)\n");

    // ------------------------------------------------------------------ parte 2
    titolo("PARTE 2: fit al LO (C1 sulla posizione, Lambda0 sulla larghezza)");
    const LO lo = fitLO(GAMMA_ESP);
    printf("  soluzione: Lambda0 = %.4f MeV, C1 = %.6f MeV\n", lo.L0, lo.C1);
    printf("  con Gamma = 5.82 eV: Lambda0 = %.2f MeV;  con Gamma = 5.32 eV: Lambda0 = %.2f MeV\n",
           fitLO(GAMMA_ESP + GAMMA_ERR).L0, fitLO(GAMMA_ESP - GAMMA_ERR).L0);
    // costanti da scrivere: Lambda0 con 3 decimali, poi C1 rimesso sulla posizione (6 decimali)
    Potenziale pLO{lo.C1, std::round(lo.L0 * 1e3) / 1e3, 0.0, 140.0};
    pLO.C1 = fissaPosizione(pLO, &Potenziale::C1, lo.C1, E_R_ESP, 1e-4, 1e-13);
    pLO.C1 = std::round(pLO.C1 * 1e6) / 1e6;
    printf("  da scrivere: C1 = %.6f MeV, Lambda0 = %.3f MeV (b = %.3f fm)\n", pLO.C1, pLO.L0, HBARC / pLO.L0);
    printf("  (atteso: 76.9288 e -7.42718; 75.13 e 78.89; da scrivere -7.427196 e 76.929, b = 2.565 fm)\n");

    // ------------------------------------------------------------------ parte 3
    titolo("PARTE 3: fit al NLO a Lambda fisso (chi2 dei soli sfasamenti)");
    std::vector<Potenziale> finali;                          // per la parte 4
    for (double L : {120.0, 130.0, 140.0, 150.0, 160.0, 170.0, 180.0}) {
        Profilo prof(L);
        const Minimo m = minimizza(prof, false);
        if (!m.trovato) {
            printf("  Lambda = %.0f: nessun minimo (il chi2 scende fino a Lambda0 = %.0f);"
                   " li' chi2 = %.1f, Gamma = %.2f eV\n", L, m.L0, m.q.chi2, m.q.Gamma * 1e6);
            continue;
        }
        const Punto qa = prof.valuta(m.L0_basso), qb = prof.valuta(m.L0_alto);
        printf("  Lambda = %.0f: Lambda0 = %.0f (da %.0f a %.0f) MeV, C2 = %.3f MeV, chi2 = %.1f/18\n",
               L, m.L0, m.L0_basso, m.L0_alto, m.q.C2, m.q.chi2);
        printf("               larghezza prevista: Gamma = %.2f eV (da %.2f a %.2f)\n",
               m.q.Gamma * 1e6, std::min(qa.Gamma, qb.Gamma) * 1e6, std::max(qa.Gamma, qb.Gamma) * 1e6);
        // controllo: lo stesso fit con anche la larghezza nel chi2
        const Minimo mg = minimizza(prof, true);
        printf("               controllo, con la larghezza nel chi2: Lambda0 = %.0f MeV, Gamma = %.2f eV\n",
               mg.L0, mg.q.Gamma * 1e6);
        // costanti da scrivere: Lambda0 arrotondato alla decina se il chi2 cambia meno
        // di 0.05, altrimenti all'unita'; poi C2 rimesso sulla posizione (5 decimali)
        double L0w = std::round(m.L0 / 10.0) * 10.0;
        if (prof.chi2(L0w, false) - m.chi2 > 0.05) L0w = std::round(m.L0);
        const double C2w = std::round(prof.valuta(L0w).C2 * 1e5) / 1e5;
        finali.push_back(Potenziale{C1_NLO, L0w, C2w, L});
    }
    printf("  (atteso: 120-150 senza minimo, chi2 = 1328.0, 596.8, 201.7, 33.0 e Gamma = 9.53, 8.13, 7.06, 6.23;\n"
           "   160: 449 (429-478), -73.625, 8.4, Gamma 5.78 (5.71-5.85), controllo 455 e 5.76;\n"
           "   170: 375 (367-384), -103.793, 7.9, Gamma 5.70 (5.63-5.78), controllo 377 e 5.69;\n"
           "   180: 345 (339-351), -153.392, 7.9, Gamma 5.66 (5.59-5.74), controllo 346 e 5.66)\n");

    // ------------------------------------------------------------------ parte 4
    titolo("PARTE 4: le costanti finali e che cosa danno");
    stampaSet("LO nuovo", pLO);
    for (const Potenziale& p : finali) {
        printf("  NLO nuovo, Lambda = %.0f:  C1 = 1.0e5, Lambda0 = %.1f, C2 = %.5f\n", p.L, p.L0, p.C2);
        stampaSet("", p);
    }
    // quanto conta l'ultima cifra delle costanti che fissano la posizione
    Potenziale a = pLO; a.C1 += 1e-5;
    printf("  (atteso: LO 91.840 keV, 5.5700 eV, 1390.3, 12191.7;\n"
           "   160: 450.0, -73.56713 -> 5.7733 eV, 8.4, 30.4;  170: 375.0, -103.93395 -> 5.7072 eV, 7.9, 94.8;\n"
           "   180: 345.0, -153.60573 -> 5.6648 eV, 7.9, 152.5;  spostamenti di E_R: 3.6 e 0.5 eV)\n");
    printf("  1e-5 MeV in piu' su C1 (LO)  sposta E_R di %.1f eV\n", (trovaE_R(a) - trovaE_R(pLO)) * 1e6);
    if (!finali.empty()) {
        Potenziale b = finali[0]; b.C2 += 1e-5;
        printf("  1e-5 MeV in piu' su C2 (NLO) sposta E_R di %.1f eV\n", (trovaE_R(b) - trovaE_R(finali[0])) * 1e6);
    }

    // ------------------------------------------------------------------ parte 5
    titolo("PARTE 5: perche' non si lasciano libere tutte le costanti");
    printf("(a) NLO, Lambda = 160: se cambio C1, il fit ritrova lo stesso chi2 cambiando Lambda0\n");
    for (double C1 : {1e4, 1e5, 1e6}) {
        // valori di partenza: C2 e Lambda0 del caso C1 = 1e5; per gli altri C1 si parte dal
        // Lambda0 che da' al nocciolo lo stesso raggio
        Profilo prof(160.0, C1);
        const double b = (HBARC / 450.0) * std::sqrt(std::log(1e5 / 10.0) / std::log(C1 / 10.0));
        const double centro = HBARC / b;
        double meglio = 1e9, L0m = 0;
        for (int verso = -1; verso <= 1; verso += 2)
            for (int i = (verso < 0 ? 0 : 1); i <= 20; ++i) {
                const double L0 = centro * (1.0 + 0.01 * verso * i);
                const double c = prof.chi2(L0, false);
                if (c < meglio) { meglio = c; L0m = L0; }
            }
        printf("    C1 = %8.0f MeV: Lambda0 = %.0f MeV, chi2 = %.2f, Gamma = %.2f eV\n",
               C1, L0m, meglio, prof.valuta(L0m).Gamma * 1e6);
    }
    printf("    (atteso: Lambda0 = 382, 450, 513; chi2 = 8.41, 8.41, 8.40; Gamma = 5.77 in tutti i casi)\n");

    printf("(b) NLO, Lambda = 160, Lambda0 = 450: se NON impongo la posizione, il chi2 quasi non la vede\n");
    for (double dC2 : {-0.4, -0.2, 0.0, 0.2}) {
        Potenziale p{1e5, 450.0, -73.56713 + dC2, 160.0};
        const double ER = trovaE_R(p);
        printf("    C2 = %.4f MeV: E_R = %5.1f keV, Gamma = %5.2f eV, chi2 = %.1f\n",
               p.C2, ER * 1e3, larghezza(p, ER) * 1e6, chi2Fit(p));
    }
    printf("    (atteso: 72.0 keV e chi2 7.1; 82.0 e 7.4; 91.8 e 8.4; 101.6 e 10.1)\n");

    printf("(c) LO: se uso gli sfasamenti per scegliere Lambda0 (C1 sempre sulla posizione)\n");
    {
        Potenziale p{-7.43, 77.0, 0.0, 140.0};
        double C1 = -7.43;
        for (double L0 : {77.0, 60.0, 50.0, 42.0, 35.0, 30.0}) {
            p.L0 = L0;
            C1 = fissaPosizione(p, &Potenziale::C1, C1, E_R_ESP, 1e-4, 1e-13);
            printf("    Lambda0 = %4.0f MeV: chi2 = %6.0f, Gamma = %5.1f eV\n",
                   L0, chi2Fit(p), larghezza(p, E_R_ESP, DE_FIT) * 1e6);
        }
    }
    printf("    (atteso: il chi2 scende da 1392 a circa 890 a 42 MeV, dove pero' Gamma = 22 eV)\n");

    printf("(d) LO: se lascio libere C1 e Lambda0 e guardo solo gli sfasamenti (griglia)\n");
    {
        double meglio = 1e18, C1m = 0, L0m = 0;
        for (double L0 = 30.0; L0 <= 200.0; L0 += 5.0)
            for (double C1 = -0.5; C1 >= -60.0; C1 -= 0.5) {
                const double c = chi2Fit({C1, L0, 0.0, 140.0});
                if (c < meglio) { meglio = c; C1m = C1; L0m = L0; }
            }
        bool risonanza = true;
        try { trovaE_R({C1m, L0m, 0.0, 140.0}, 0.001, 3.0, 200); } catch (const std::exception&) { risonanza = false; }
        printf("    minimo: C1 = %.1f MeV, Lambda0 = %.0f MeV, chi2 = %.0f; risonanza fra 1 keV e 3 MeV: %s\n",
               C1m, L0m, meglio, risonanza ? "si'" : "no");
    }
    printf("    (atteso: C1 circa -57 MeV, Lambda0 = 80 MeV, chi2 circa 79, nessuna risonanza)\n");
    return 0;
}
