// =============================================================================
// alfa_fisica.h
// Scattering alfa-alfa in onda S: tutta la fisica che serve al fit, in C++.
// Lo usa fit_costanti.cpp. Stesso potenziale, stesse costanti e stesso metodo di
// alfa_alfa.py:
//   - potenziale di Filandri et al. (2025): Coulomb smussato + termine LO
//     (C1, Lambda0) + termine NLO (C2, Lambda);
//   - Numerov da r = 0 a 20 fm, passo 0.01 fm, u(0) = 0, u(h) = h;
//   - raccordo in 15 e 18 fm con le funzioni di Coulomb F0, G0:
//         u = A [cos(delta) F0 + sin(delta) G0];
//   - E_R = energia a cui delta = 90 gradi (A cos(delta) = 0);
//   - Gamma = -2 / (d cot(delta)/dE) in E_R.
// Le funzioni di Coulomb (che in Python vengono da mpmath) qui si calcolano da sole.
// Unita': energie in MeV, lunghezze in fm.
// =============================================================================
#ifndef ALFA_FISICA_H
#define ALFA_FISICA_H

#include <cmath>
#include <complex>
#include <vector>
#include <map>
#include <tuple>
#include <functional>
#include <stdexcept>
#include <algorithm>

namespace alfa {

// ---------------- COSTANTI (identiche ad alfa_alfa.py) ----------------
const double PI      = 3.14159265358979323846;
const double HBARC   = 197.3269804;
const double M_ALFA  = 3727.379;
const double ALFA_EM = 1.0 / 137.035999;
const double R_ALFA  = 1.44;
const double H2M     = HBARC * HBARC / M_ALFA;
const double ZE2     = 4.0 * ALFA_EM * HBARC;

// ---------------- IL POTENZIALE ----------------
// Le quattro costanti: C1 [MeV], Lambda0 [MeV], C2 [MeV], Lambda [MeV].
// Al LO basta mettere C2 = 0 (Lambda allora non conta).
struct Potenziale {
    double C1, L0, C2, L;
};

// V(r) = Coulomb smussato + C1 exp(-r^2/2b^2) + C2 (x^2 - 3) exp(-x^2/2),
// con b = hbar c / Lambda0, a = hbar c / Lambda, x = r/a. In r = 0 si usa il limite del Coulomb.
inline double V(double r, const Potenziale& p) {
    const double a0 = HBARC / p.L0, a = HBARC / p.L;
    const double x2 = r * r / (a * a);
    const double vc = (r > 0.0) ? ZE2 * std::erf(std::sqrt(3.0) * r / (2.0 * R_ALFA)) / r
                                : ZE2 * std::sqrt(3.0) / (std::sqrt(PI) * R_ALFA);
    return vc + p.C1 * std::exp(-r * r / (2.0 * a0 * a0))
              + p.C2 * (x2 - 3.0) * std::exp(-x2 / 2.0);
}

// numero d'onda k e parametro di Sommerfeld eta all'energia E (c.m.)
inline void k_eta(double E, double& k, double& eta) {
    k = std::sqrt(E / H2M);
    eta = ZE2 / (2.0 * H2M * k);
}

// ---------------- FUNZIONI DI COULOMB F0, G0 ----------------
// ln Gamma(z): serve per la fase coulombiana sigma0 = arg Gamma(1 + i eta)
inline std::complex<double> lnGamma(std::complex<double> z) {
    std::complex<double> somma(0.0, 0.0);
    while (std::real(z) < 10.0) { somma += std::log(z); z += 1.0; }
    const std::complex<double> iz = 1.0 / z, iz2 = iz * iz;
    const std::complex<double> s = (z - 0.5) * std::log(z) - z + 0.5 * std::log(2.0 * PI)
        + iz * (1.0 / 12.0 + iz2 * (-1.0 / 360.0 + iz2 * (1.0 / 1260.0
        + iz2 * (-1.0 / 1680.0 + iz2 * (1.0 / 1188.0)))));
    return s - somma;
}

// F0 e la sua derivata dalla serie di potenze (rho piccolo)
inline void serieF(double eta, double rho, double& F, double& dF) {
    double Akm2 = 1.0, Akm1 = eta;
    double p = rho * rho;
    double s = rho + Akm1 * p, sd = 1.0 + 2.0 * Akm1 * rho;
    for (int k = 3; k < 600; ++k) {
        const double Ak = (2.0 * eta * Akm1 - Akm2) / (k * (k - 1.0));
        const double pkm1 = p;
        p *= rho;
        const double t = Ak * p;
        s += t;
        sd += k * Ak * pkm1;
        if (k > 10 && std::fabs(t) < 1e-18 * std::fabs(s)) break;
        Akm2 = Akm1; Akm1 = Ak;
    }
    const double x = 2.0 * PI * eta;
    const double C0 = (eta == 0.0) ? 1.0 : std::sqrt(x / std::expm1(x));
    F = C0 * s;
    dF = C0 * sd;
}

// F0, G0 e derivate dallo sviluppo asintotico (rho grande)
inline void asintotico(double eta, double rho, double& F, double& dF, double& G, double& dG) {
    double f = 1.0, g = 0.0, fs = 0.0, gs = 1.0 - eta / rho;
    double Sf = f, Sg = g, Sfs = fs, Sgs = gs;
    double t_prec = 1e300;
    for (int k = 0; k < 4000; ++k) {
        const double a = (2 * k + 1) * eta / ((2 * k + 2) * rho);
        const double b = (eta * eta - k * (k + 1.0)) / ((2 * k + 2) * rho);
        const double fn = a * f - b * g, gn = a * g + b * f;
        const double fsn = a * fs - b * gs - fn / rho, gsn = a * gs + b * fs - gn / rho;
        const double t = std::fabs(fn) + std::fabs(gn) + std::fabs(fsn) + std::fabs(gsn);
        if (t > t_prec) break;
        Sf += fn; Sg += gn; Sfs += fsn; Sgs += gsn;
        f = fn; g = gn; fs = fsn; gs = gsn; t_prec = t;
        if (t < 1e-18) break;
    }
    const double sigma0 = std::imag(lnGamma(std::complex<double>(1.0, eta)));
    const double th = rho - eta * std::log(2.0 * rho) + sigma0;
    const double c = std::cos(th), s = std::sin(th);
    F = Sg * c + Sf * s;   G = Sf * c - Sg * s;
    dF = Sgs * c + Sfs * s; dG = Sfs * c - Sgs * s;
}

// Runge-Kutta per l'equazione di Coulomb w'' = (2 eta/rho - 1) w, da r0 a r1
inline void integraCoulomb(double eta, double r0, double r1, double& w, double& dw,
                           double h_max = 1e-3) {
    int n = (int)std::ceil(std::fabs(r1 - r0) / h_max);
    if (n < 1) n = 1;
    const double h = (r1 - r0) / n;
    double r = r0;
    for (int i = 0; i < n; ++i) {
        const double k1w = dw,                  k1v = (2 * eta / r - 1) * w;
        const double r2 = r + 0.5 * h;
        const double k2w = dw + 0.5 * h * k1v,  k2v = (2 * eta / r2 - 1) * (w + 0.5 * h * k1w);
        const double k3w = dw + 0.5 * h * k2v,  k3v = (2 * eta / r2 - 1) * (w + 0.5 * h * k2w);
        const double r4 = r + h;
        const double k4w = dw + h * k3v,        k4v = (2 * eta / r4 - 1) * (w + h * k3w);
        w  += h / 6.0 * (k1w + 2 * k2w + 2 * k3w + k4w);
        dw += h / 6.0 * (k1v + 2 * k2v + 2 * k3v + k4v);
        r = r4;
    }
}

struct FG { double F, dF, G, dG; };

// F0 e G0 in due punti rho1 < rho2. F0: serie vicino all'origine, poi verso l'esterno.
// G0: sviluppo asintotico lontano, poi verso l'interno (le direzioni stabili).
inline void coulombDue(double eta, double rho1, double rho2, FG& c1, FG& c2) {
    const double rs = std::min(rho1, 4.0);
    double F, dF;
    serieF(eta, rs, F, dF);
    if (rho1 > rs) integraCoulomb(eta, rs, rho1, F, dF);
    c1.F = F; c1.dF = dF;
    integraCoulomb(eta, rho1, rho2, F, dF);
    c2.F = F; c2.dF = dF;
    const double ra = std::max(std::max(rho2, 60.0), 4.0 * eta * eta + 40.0);
    double Fa, dFa, G, dG;
    asintotico(eta, ra, Fa, dFa, G, dG);
    if (ra > rho2) integraCoulomb(eta, ra, rho2, G, dG);
    c2.G = G; c2.dG = dG;
    integraCoulomb(eta, rho2, rho1, G, dG);
    c1.G = G; c1.dG = dG;
}

// F0 e G0 nei due punti di raccordo dipendono solo dall'energia: si calcolano una
// volta per energia e si tengono in memoria.
struct Raccordo { double F1, G1, F2, G2; };

inline const Raccordo& raccordo(double E, double r1, double r2) {
    static std::map<std::tuple<double, double, double>, Raccordo> memoria;
    const auto chiave = std::make_tuple(E, r1, r2);
    auto it = memoria.find(chiave);
    if (it != memoria.end()) return it->second;
    double k, eta;
    k_eta(E, k, eta);
    FG c1, c2;
    coulombDue(eta, k * r1, k * r2, c1, c2);
    return memoria[chiave] = Raccordo{c1.F, c1.G, c2.F, c2.G};
}

// ---------------- NUMEROV E RACCORDO ----------------
// Integra u(r) con Numerov e restituisce A sin(delta) e A cos(delta) (Cap. 4, eq. (6)).
struct Ampiezze { double Asin, Acos; };

inline Ampiezze ampiezze(double E, const Potenziale& p, double h = 0.01,
                         double r_max = 20.0, double r1 = 15.0, double r2 = 18.0) {
    const int n = (int)std::lround(r_max / h) + 1;
    std::vector<double> f(n), u(n, 0.0);
    for (int i = 0; i < n; ++i) f[i] = 1.0 - h * h * (V(i * h, p) - E) / H2M / 12.0;
    u[1] = h;
    for (int i = 1; i < n - 1; ++i)
        u[i + 1] = ((12.0 - 10.0 * f[i]) * u[i] - f[i - 1] * u[i - 1]) / f[i + 1];
    const int i1 = (int)std::lround(r1 / h), i2 = (int)std::lround(r2 / h);
    const Raccordo& c = raccordo(E, i1 * h, i2 * h);
    const double W = c.F1 * c.G2 - c.F2 * c.G1;
    return Ampiezze{(u[i2] * c.F1 - u[i1] * c.F2) / W, (u[i1] * c.G2 - u[i2] * c.G1) / W};
}

// sfasamento in gradi, tra -180 e 180
inline double sfasamentoGradi(double E, const Potenziale& p) {
    const Ampiezze a = ampiezze(E, p);
    return std::atan2(a.Asin, a.Acos) * 180.0 / PI;
}

inline double cotDelta(double E, const Potenziale& p) {
    const Ampiezze a = ampiezze(E, p);
    return a.Acos / a.Asin;
}

// Gamma [MeV] dalla pendenza di cot(delta) in E_R (Cap. 4, eq. (8)); dE = 1 eV
inline double larghezza(const Potenziale& p, double E_R, double dE = 1e-6) {
    return -2.0 / ((cotDelta(E_R + dE, p) - cotDelta(E_R - dE, p)) / (2.0 * dE));
}

// E_R [MeV]: scansione tra 10 e 500 keV, poi bisezione sullo zero di A cos(delta)
inline double trovaE_R(const Potenziale& p, double e_min = 0.01, double e_max = 0.5,
                       int n_scan = 60) {
    double E_prec = e_min, a_prec = ampiezze(e_min, p).Acos;
    for (int i = 1; i < n_scan; ++i) {
        const double E = e_min * std::pow(e_max / e_min, double(i) / (n_scan - 1));
        const double a = ampiezze(E, p).Acos;
        if (a_prec > 0.0 && a < 0.0) {
            double lo = E_prec, hi = E;
            for (int j = 0; j < 200 && hi - lo > 1e-12; ++j) {
                const double m = 0.5 * (lo + hi);
                if (ampiezze(m, p).Acos > 0.0) lo = m; else hi = m;
            }
            return 0.5 * (lo + hi);
        }
        E_prec = E; a_prec = a;
    }
    throw std::runtime_error("trovaE_R: nessuna risonanza tra 10 e 500 keV");
}

// ---------------- RADICI E VINCOLO SULLA POSIZIONE ----------------
// Metodo di Brent: trova lo zero di f tra a e b (una bisezione accelerata).
inline double brentRadice(const std::function<double(double)>& f, double a, double b,
                          double fa, double fb, double tol, int max_iter = 200) {
    if (fa * fb > 0.0) throw std::runtime_error("brentRadice: intervallo senza cambio di segno");
    double c = b, fc = fb, d = b - a, e = d;
    for (int it = 0; it < max_iter; ++it) {
        if ((fb > 0 && fc > 0) || (fb < 0 && fc < 0)) { c = a; fc = fa; e = d = b - a; }
        if (std::fabs(fc) < std::fabs(fb)) { a = b; b = c; c = a; fa = fb; fb = fc; fc = fa; }
        const double tol1 = 2.0 * 1e-16 * std::fabs(b) + 0.5 * tol;
        const double xm = 0.5 * (c - b);
        if (std::fabs(xm) <= tol1 || fb == 0.0) return b;
        if (std::fabs(e) >= tol1 && std::fabs(fa) > std::fabs(fb)) {
            double p, q, r;
            const double s = fb / fa;
            if (a == c) { p = 2.0 * xm * s; q = 1.0 - s; }
            else {
                q = fa / fc; r = fb / fc;
                p = s * (2.0 * xm * q * (q - r) - (b - a) * (r - 1.0));
                q = (q - 1.0) * (r - 1.0) * (s - 1.0);
            }
            if (p > 0) q = -q;
            p = std::fabs(p);
            if (2.0 * p < std::min(3.0 * xm * q - std::fabs(tol1 * q), std::fabs(e * q))) {
                e = d; d = p / q;
            } else { d = xm; e = d; }
        } else { d = xm; e = d; }
        a = b; fa = fb;
        b += (std::fabs(d) > tol1) ? d : (xm > 0 ? tol1 : -tol1);
        fb = f(b);
    }
    return b;
}

// Cambia la costante p.*par finche' la risonanza cade all'energia E_t, cioe' finche'
// cos(delta(E_t)) = 0. Prima allarga un intervallo attorno a x0 finche' cos(delta)
// cambia segno, poi usa Brent. Restituisce il valore trovato (e lo lascia in p).
inline double fissaPosizione(Potenziale& p, double Potenziale::* par, double x0, double E_t,
                             double passo, double tol) {
    auto g = [&](double x) {
        p.*par = x;
        const Ampiezze a = ampiezze(E_t, p);
        return a.Acos / std::hypot(a.Asin, a.Acos);
    };
    const double g0 = g(x0);
    if (g0 == 0.0) return x0;
    double s = passo;
    for (int k = 0; k < 60; ++k, s *= 2.0) {
        for (int verso = -1; verso <= 1; verso += 2) {
            const double x = x0 + verso * s, gx = g(x);
            if (gx * g0 <= 0.0) {
                const double xa = (k == 0) ? x0 : x0 + verso * s / 2.0;
                const double ga = (k == 0) ? g0 : g(xa);
                const double radice = brentRadice(g, xa, x, ga, gx, tol);
                p.*par = radice;
                return radice;
            }
        }
    }
    throw std::runtime_error("fissaPosizione: nessun cambio di segno trovato");
}

// ---------------- I DATI ----------------
// Sfasamenti in onda S dalla Table II di Afzal, Ahmad, Ali, Rev. Mod. Phys. 41, 247 (1969):
// energia nel laboratorio [MeV], delta0 [gradi], errore [gradi]. E(c.m.) = E(lab)/2.
// A 0.40 MeV la tabella da' 0 +- 0.5: lo sfasamento e' definito a meno di 180 gradi,
// e qui si scrive 180 per continuita' con i punti dopo.
struct Dato { double E, delta, sigma; };

inline const std::vector<Dato>& datiAfzal() {
    static const double tabella[][3] = {
        {0.400, 180.0, 0.5}, {0.600, 178.0, 1.0}, {0.850, 175.0, 1.0}, {0.950, 173.0, 1.0},
        {1.00, 171.0, 1.0},  {1.50, 159.0, 1.0},  {2.00, 148.0, 1.0},  {2.50, 137.5, 1.0},
        {3.00, 128.4, 1.0},
        {3.84, 114.1, 1.0},  {5.26, 96.6, 2.0},   {6.47, 79.5, 2.0},   {6.96, 75.9, 3.0},
        {7.47, 71.4, 4.0},   {7.88, 68.0, 4.0},   {8.87, 59.4, 4.0},   {9.88, 51.6, 4.0},
        {10.88, 45.6, 4.0},  {11.88, 41.0, 4.0},
        {12.3, 29.0, 4.0},   {15.2, 11.0, 4.0},   {17.8, 7.0, 2.0},    {20.4, -1.6, 2.0},
        {21.65, -8.8, 2.0},  {21.8, -6.9, 2.0},   {22.25, -10.2, 2.0}, {22.81, -9.4, 2.0},
        {22.9, -10.7, 2.0}};
    static std::vector<Dato> d;
    if (d.empty())
        for (const auto& riga : tabella) d.push_back(Dato{riga[0] / 2.0, riga[1], riga[2]});
    return d;
}

// chi2 degli sfasamenti per E (c.m.) tra e_min ed e_max; n_punti = quanti dati entrano
inline double chi2Sfasamenti(const Potenziale& p, double e_min, double e_max,
                             double sigma_in_piu = 0.0, int* n_punti = nullptr) {
    double chi2 = 0.0;
    int n = 0;
    for (const Dato& d : datiAfzal()) {
        if (d.E < e_min || d.E > e_max) continue;
        double diff = sfasamentoGradi(d.E, p) - d.delta;
        diff = std::fmod(diff + 540.0, 360.0) - 180.0;
        const double s2 = d.sigma * d.sigma + sigma_in_piu * sigma_in_piu;
        chi2 += diff * diff / s2;
        ++n;
    }
    if (n_punti) *n_punti = n;
    return chi2;
}

}  // namespace alfa
#endif
