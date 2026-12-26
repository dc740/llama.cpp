// harness.cpp — frozen-artifact comparison driver. Reads manifest.flat only.
// Usage: harness CAPTUREDIR
#include "kvbits_ref.h"
#include <cstdio>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <map>
#include <fstream>
#include <sstream>

struct Tensor {
    std::vector<float> f;
    std::vector<uint8_t> u8;
    bool is_u8 = false;
    std::vector<int> shape;
};

static bool load_bin(const std::string& path, const std::string& shapestr,
                     const std::string& dtype, Tensor& t) {
    int64_t count = 1;
    std::stringstream ss(shapestr);
    std::string dim;
    while (std::getline(ss, dim, '_')) {
        t.shape.push_back(atoi(dim.c_str()));
        count *= t.shape.back();
    }
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) { fprintf(stderr, "missing %s\n", path.c_str()); return false; }
    t.is_u8 = dtype == "uint8";
    size_t got;
    if (t.is_u8) { t.u8.resize(count); got = fread(t.u8.data(), 1, count, f); }
    else { t.f.resize(count); got = fread(t.f.data(), 4, count, f); }
    fclose(f);
    return got == (size_t)count;
}

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: harness CAPTUREDIR\n"); return 2; }
    std::string dir = argv[1];
    std::ifstream in(dir + "/manifest.flat");
    if (!in) { fprintf(stderr, "no manifest.flat\n"); return 2; }

    int H_q = 0, H_kv = 0, d = 0, r_layer = 0;
    struct LConst { int g2, s2; std::map<std::string, Tensor> t; };
    std::map<int, LConst> layers;
    struct Cap { std::string tag; int layer; std::map<std::string, Tensor> t; };
    std::vector<Cap> caps;

    std::string line;
    while (std::getline(in, line)) {
        std::stringstream ls(line);
        std::string kind; ls >> kind;
        if (kind == "codec") {
            double theta; ls >> H_q >> H_kv >> d >> r_layer >> theta;
        } else if (kind == "layer") {
            int li, g2, s2; ls >> li >> g2 >> s2;
            layers[li].g2 = g2; layers[li].s2 = s2;
        } else if (kind == "cten") {
            int li; std::string name, file, shape, dt;
            ls >> li >> name >> file >> shape >> dt;
            load_bin(dir + "/" + file, shape, dt, layers[li].t[name]);
        } else if (kind == "cap") {
            Cap c; ls >> c.tag >> c.layer;
            int n; ls >> n;
            caps.push_back(c);
        } else if (kind == "ten") {
            std::string tag, tkind, file, shape, dt;
            ls >> tag >> tkind >> file >> shape >> dt;
            for (auto& c : caps)
                if (c.tag == tag) load_bin(dir + "/" + file, shape, dt, c.t[tkind]);
        }
    }
    printf("codec: H_q=%d H_kv=%d d=%d r_layer=%d layers=%zu caps=%zu\n",
           H_q, H_kv, d, r_layer, layers.size(), caps.size());

    int ncap = 0, npass = 0;
    double worst = 0;
    for (auto& c : caps) {
        LConst& lc = layers[c.layer];
        Tensor &q = c.t["q"], &zp = c.t["zp"], &kx = c.t["kx"], &vx = c.t["vx"],
               &rope_m = c.t["rope_m"], &ref = c.t["out_ref"];
        int n = zp.shape[0], stride = zp.shape[1], n_e = kx.shape[1];
        DecodeParams p{H_q, H_kv, d, r_layer, n, n_e, stride, lc.g2, lc.s2,
                       lc.t["WK"].f.data(), lc.t["WV"].f.data(), lc.t["sK"].f.data(),
                       lc.t["sV"].f.data(), lc.t["cK_f"].f.data(), lc.t["cV_f"].f.data(),
                       lc.t["mu"].f.data()};
        std::vector<float> out(H_q * d);
        kvbits_decode_ref(p, q.f.data(), zp.u8.data(), kx.f.data(), vx.f.data(),
                          rope_m.f.data(), out.data());
        double maxabs = 0, maxrel = 0, dot = 0, na = 0, nb = 0;
        for (int i = 0; i < H_q * d; i++) {
            double df = fabs(out[i] - ref.f[i]);
            maxabs = df > maxabs ? df : maxabs;
            double rl = df / (fabs(ref.f[i]) + 1e-6);
            maxrel = rl > maxrel ? rl : maxrel;
            dot += out[i] * ref.f[i]; na += out[i] * out[i]; nb += ref.f[i] * ref.f[i];
        }
        double cos = dot / (sqrt(na) * sqrt(nb) + 1e-12);
        bool pass = maxabs < 1e-3;
        ncap++; npass += pass;
        worst = maxabs > worst ? maxabs : worst;
        printf("%-28s maxabs=%.3e maxrel=%.3e cos=%.8f %s\n",
               c.tag.c_str(), maxabs, maxrel, cos, pass ? "PASS" : "FAIL");
    }
    printf("HARNESS-%s worst=%.3e %d/%d pass\n",
           npass == ncap && ncap > 0 ? "OK" : "FAIL", worst, npass, ncap);
    return npass == ncap && ncap > 0 ? 0 : 1;
}
