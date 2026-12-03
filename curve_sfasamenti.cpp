// =============================================================================
// curve_sfasamenti.cpp
// Scrive in curve_sfasamenti.txt le curve delta0(E) per la figura della sezione sul
// fit, e in dati_afzal.txt i dati. La figura si disegna poi con figura_fit.py.
//     g++ -O2 -std=c++17 curve_sfasamenti.cpp -o curve_sfasamenti
//     ./curve_sfasamenti
// =============================================================================
#include "alfa_fisica.h"
#include <cstdio>
#include <vector>
using namespace alfa;

// sfasamenti resi continui (niente salti di 360 gradi), a partire da circa 180
std::vector<double> curva(const Potenziale& p, const std::vector<double>& E) {
    std::vector<double> d(E.size());
    for (size_t i = 0; i < E.size(); ++i) {
        d[i] = sfasamentoGradi(E[i], p);
        if (i == 0) { if (d[0] < 0.0) d[0] += 360.0; }
        else {
            while (d[i] - d[i - 1] > 180.0) d[i] -= 360.0;
            while (d[i] - d[i - 1] < -180.0) d[i] += 360.0;
        }
    }
    return d;
}

int main() {
    std::vector<double> E;
    for (int i = 0; i < 40; ++i) E.push_back(0.12 + i * (1.2 - 0.12) / 39.0);
    for (int i = 1; i <= 108; ++i) E.push_back(1.2 + i * (12.0 - 1.2) / 108.0);
    const std::vector<Potenziale> set = {
        {1.0e5, 443.851, -56.884, 140.0},        // NLO pubblicato
        {1.0e5, 450.0, -73.56713, 160.0},        // NLO nuovo, Lambda = 160
        {1.0e5, 375.0, -103.93395, 170.0},       // NLO nuovo, Lambda = 170
        {1.0e5, 345.0, -153.60573, 180.0},       // NLO nuovo, Lambda = 180
        {-7.427196, 76.929, 0.0, 140.0}};        // LO nuovo
    std::vector<std::vector<double>> d;
    for (const Potenziale& p : set) d.push_back(curva(p, E));
    FILE* f = fopen("curve_sfasamenti.txt", "w");
    fprintf(f, "# E(c.m.)[MeV]  NLO_pubblicato  NLO_160  NLO_170  NLO_180  LO_nuovo   (gradi)\n");
    for (size_t i = 0; i < E.size(); ++i)
        fprintf(f, "%.4f %.4f %.4f %.4f %.4f %.4f\n", E[i], d[0][i], d[1][i], d[2][i], d[3][i], d[4][i]);
    fclose(f);
    f = fopen("dati_afzal.txt", "w");
    fprintf(f, "# E(c.m.)[MeV]  delta0[gradi]  errore[gradi]   (Afzal et al. 1969, Table II)\n");
    for (const Dato& x : datiAfzal()) fprintf(f, "%.4f %.2f %.2f\n", x.E, x.delta, x.sigma);
    fclose(f);
    printf("scritti curve_sfasamenti.txt e dati_afzal.txt\n");
    return 0;
}
