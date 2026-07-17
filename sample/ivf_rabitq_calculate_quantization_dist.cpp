#include <iostream>
#include <iomanip>
#include <filesystem>
#include <string>
#include <vector>
#include <unordered_map>
#include <utility>
#include <limits>
#include <cstdint>
#include <numeric>
#include <fstream>
#include <algorithm>
#include <cstring>
#include <cctype>

#include "defines.hpp"
#include "index/ivf/ivf_calculate_quantization_dist.hpp"
#include "utils/io.hpp"
#include "utils/tools.hpp"

#if __has_include("cnpy.h")
  #include "cnpy.h"
#elif __has_include(<cnpy/cnpy.h>)
  #include <cnpy/cnpy.h>
#else
  #error "Cannot find cnpy.h"
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

using PID = rabitqlib::PID;
using index_type = rabitqlib::ivf_calculate_quantization_dist::IVF;
using data_type = rabitqlib::RowMajorArray<float>;
using PairHash = rabitqlib::ivf_calculate_quantization_dist::PairHash;

using TargetsMap = std::unordered_map<
    std::pair<size_t, PID>,   // key: (qi, g)
    std::vector<PID>,
    PairHash
>;

static TargetsMap load_targets_npz(const std::string& path) {
    cnpy::npz_t npz = cnpy::npz_load(path);

    auto fetch = [&](const char* name)->const cnpy::NpyArray& {
        auto it = npz.find(name);
        if (it == npz.end()) throw std::runtime_error(std::string("NPZ is missing array: ")+name);
        return it->second;
    };

    const cnpy::NpyArray& vals    = fetch("vals");
    const cnpy::NpyArray& keys_q  = fetch("keys_q");
    const cnpy::NpyArray& keys_g  = fetch("keys_g");
    const cnpy::NpyArray& offsets = fetch("offsets");

    if (keys_q.shape.size() != 1 || keys_g.shape.size() != 1 || offsets.shape.size() != 1)
        throw std::runtime_error("keys_q/keys_g/offsets must be one-dimensional arrays");
    if (keys_q.shape[0] != keys_g.shape[0] || offsets.shape[0] != keys_q.shape[0] + 1)
        throw std::runtime_error("len(offsets) must equal len(keys_q)+1, and keys_q/keys_g lengths must match");

    const size_t G = keys_q.shape[0];

    std::vector<int32_t> KQ(G), KG(G), OFF(offsets.num_vals), V(vals.num_vals);
    const int32_t* kq = keys_q.data<int32_t>();
    const int32_t* kg = keys_g.data<int32_t>();
    const int32_t* of = offsets.data<int32_t>();
    const int32_t* vv = vals.data<int32_t>();

    std::memcpy(KQ.data(),  kq, sizeof(int32_t) * keys_q.num_vals);
    std::memcpy(KG.data(),  kg, sizeof(int32_t) * keys_g.num_vals);
    std::memcpy(OFF.data(), of, sizeof(int32_t) * offsets.num_vals);
    std::memcpy(V.data(),   vv, sizeof(int32_t) * vals.num_vals);

    TargetsMap targets;
    targets.reserve(G*2);

    for (size_t i = 0; i < G; ++i) {
        size_t s = static_cast<size_t>(OFF[i]);
        size_t e = static_cast<size_t>(OFF[i+1]);
        if (e < s || e > V.size()) throw std::runtime_error("offsets out of range");

        std::vector<PID> pids;
        pids.reserve(e - s);
        for (size_t t = s; t < e; ++t) pids.push_back(static_cast<PID>(V[t]));

        targets.emplace(std::make_pair(static_cast<size_t>(KQ[i]), static_cast<PID>(KG[i])),
                        std::move(pids));
    }
    return targets;
}

struct Packed {
    std::vector<float>    vals;
    std::vector<int32_t>  keys_q;
    std::vector<int32_t>  keys_g;
    std::vector<int32_t>  offsets;
};

static Packed pack_rep_to_arrays(
    const std::unordered_map<std::pair<size_t, PID>, std::vector<float>, PairHash>& distmap
) {
    std::vector<std::pair<size_t, PID>> keys;
    keys.reserve(distmap.size());
    for (const auto& kv : distmap) keys.push_back(kv.first);
    std::sort(keys.begin(), keys.end(), [](auto& a, auto& b){
        if (a.first != b.first) return a.first < b.first;
        return a.second < b.second;
    });

    Packed pk;
    pk.keys_q.reserve(keys.size());
    pk.keys_g.reserve(keys.size());
    pk.offsets.reserve(keys.size() + 1);
    pk.offsets.push_back(0);

    size_t total = 0;
    for (auto& k : keys) total += distmap.at(k).size();
    pk.vals.reserve(total);

    for (auto& k : keys) {
        const auto& vec = distmap.at(k);
        pk.keys_q.push_back(static_cast<int32_t>(k.first));
        pk.keys_g.push_back(static_cast<int32_t>(k.second));
        pk.vals.insert(pk.vals.end(), vec.begin(), vec.end());
        int32_t last = pk.offsets.back();
        pk.offsets.push_back(last + static_cast<int32_t>(vec.size()));
    }
    return pk;
}

template<typename T>
static void write_bin_array(const std::filesystem::path& f, const std::vector<T>& a) {
    std::filesystem::create_directories(f.parent_path());
    std::ofstream ofs(f, std::ios::binary);
    if (!ofs) throw std::runtime_error("Failed to write file: " + f.string());
    ofs.write(reinterpret_cast<const char*>(a.data()), static_cast<std::streamsize>(a.size()*sizeof(T)));
}

static void write_text_file(const std::filesystem::path& f, const std::string& s) {
    std::filesystem::create_directories(f.parent_path());
    std::ofstream ofs(f);
    if (!ofs) throw std::runtime_error("Failed to write file: " + f.string());
    ofs << s;
}

static void save_one_bit_dists_binary(
    const std::string& out_root,
    int bit,
    const std::unordered_map<std::pair<size_t, PID>, std::vector<float>, PairHash>& distmap
) {
    auto pk = pack_rep_to_arrays(distmap);

    const bool is_dir = std::filesystem::is_directory(out_root);
    std::filesystem::path dir;
    std::string prefix;

    if (is_dir) {
        dir = std::filesystem::path(out_root) / ("bit_" + (bit < 10 ? ("0"+std::to_string(bit)) : std::to_string(bit)));
        prefix.clear();
        std::filesystem::create_directories(dir);
    } else {
        dir.clear();
        prefix = out_root + "_b" + std::to_string(bit);
    }

    auto P = [&](const std::string& stem){
        return is_dir ? (dir / stem) : std::filesystem::path(prefix + "_" + stem);
    };

    write_bin_array(P("vals.f32"),    pk.vals);
    write_bin_array(P("keys_q.i32"),  pk.keys_q);
    write_bin_array(P("keys_g.i32"),  pk.keys_g);
    write_bin_array(P("offsets.i32"), pk.offsets);

    std::ostringstream meta;
    meta << std::fixed << std::setprecision(0)
         << "{"
         << "\"bit\":" << bit << ","
         << "\"num_pairs\":" << pk.keys_q.size() << ","
         << "\"num_vals\":" << pk.vals.size() << ","
         << "\"dtype_vals\":\"f32\","
         << "\"dtype_keys\":\"i32\","
         << "\"dtype_offsets\":\"i32\""
         << "}";
    write_text_file(P("meta.json"), meta.str());
}

static std::string make_index_path(std::string pattern, int bit) {
    auto pos = pattern.find("{bit}");
    if (pos != std::string::npos) {
        pattern.replace(pos, 5, std::to_string(bit));
        return pattern;
    }
    if (std::filesystem::is_directory(pattern)) {
        return (std::filesystem::path(pattern) /
                ("index_b" + std::to_string(bit) + ".ivf")).string();
    }
    return pattern + "_b" + std::to_string(bit) + ".ivf";
}

static std::vector<int> parse_bits_list(const std::string& s) {
    std::vector<int> out;
    long long cur = 0;
    bool in_num = false;

    for (char ch : s) {
        if (std::isdigit(static_cast<unsigned char>(ch))) {
            cur = cur * 10 + (ch - '0');
            in_num = true;
        } else {
            if (in_num) {
                out.push_back(static_cast<int>(cur));
                cur = 0;
                in_num = false;
            }
        }
    }
    if (in_num) {
        out.push_back(static_cast<int>(cur));
    }

    std::vector<int> uniq;
    uniq.reserve(out.size());
    std::unordered_set<int> seen;
    for (int v : out) {
        if (!seen.count(v)) {
            uniq.push_back(v);
            seen.insert(v);
        }
    }
    return uniq;
}


int main(int argc, char** argv) {
    if (argc < 6) {
        std::cerr
            << "Usage: " << argv[0]
            << " <query_fvecs> <targets.npz> <index_pattern> <dists_out_root> [use_hacc=true]\n"
            << "  query_fvecs   : query vector file (.fvecs)\n"
            << "  targets.npz   : (qi,g)->[pid,...]  NPZ (fields: vals, keys_q, keys_g, offsets[,version])\n"
            << "  index_pattern : index path template; supports: 1) {bit} template  2) directory  3) prefix\n"
            << "  dists_out_root: distance output root path (directory or prefix). Directory mode writes bit_XX/vals.f32 etc.; prefix mode writes *_bX_vals.f32 etc.\n"
            << "  bit_list_str  : bit list, e.g. \"[1,2,3,4,5,6,7,8,9]\" or \"[4]\"\n"
            << "  use_hacc      : optional, true/false (default true)\n";
        return 1;
    }

    const std::string query_file   = argv[1];
    const std::string targets_npz  = argv[2];
    const std::string index_pat    = argv[3];
    const std::string dists_root   = argv[4];

    const std::string bit_list_str = argv[5];
    std::vector<int> bits = parse_bits_list(bit_list_str);
    if (bits.empty()) {
        std::cerr << "Parsed bit_list_str is empty; input: " << bit_list_str << std::endl;
        return 1;
    }

    bool use_hacc = true;
    if (argc > 6) {
        std::string flag(argv[6]);
        if (flag == "false" || flag == "0" || flag == "False") use_hacc = false;
    }

    try {
        data_type query;
        rabitqlib::load_vecs<float, data_type>(query_file.c_str(), query);
        const size_t nq  = query.rows();
        const size_t dim = query.cols();
        if (nq == 0 || dim == 0) {
            std::cerr << "Query file is empty: " << query_file << std::endl;
            return 1;
        }
        std::cout << "Loaded queries: " << nq << " x " << dim << "\n";

        TargetsMap targets = load_targets_npz(targets_npz);
        if (targets.empty()) {
            std::cerr << "targets is empty; nothing to compute.\n";
            return 1;
        }
        std::cout << "Loaded target entries: " << targets.size() << "\n";

        if (std::filesystem::is_directory(dists_root)) {
            std::filesystem::create_directories(dists_root);
            std::ofstream bout(std::filesystem::path(dists_root) / "bits.txt");
            for (size_t i = 0; i < bits.size(); ++i) {
                bout << bits[i] << (i+1==bits.size() ? "" : " ");
            }
        }

        for (int b : bits) {
            std::string idx_path = make_index_path(index_pat, b);
            std::cout << "[Bit " << b << "] Loading index: " << idx_path << std::endl;

            index_type ivf;
            ivf.load(idx_path.c_str());

            std::unordered_map<std::pair<size_t, PID>, std::vector<float>, PairHash> dists_out;
            ivf.eval_quantized_dists_for_ids(
                &query(0, 0),
                nq,
                targets,
                dists_out,
                /*use_hacc=*/use_hacc,
                /*enable_parallel=*/true
            );

            save_one_bit_dists_binary(dists_root, b, dists_out);
        }
        std::cout << "Done\n";

    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << std::endl;
        return 2;
    }
    return 0;
}
