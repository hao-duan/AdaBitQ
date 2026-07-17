#include <iostream>
#include <iomanip>
#include <filesystem>
#include <string>
#include <vector>
#include <sstream>
#include <fstream>
#include <locale>
#include <algorithm>
#include <numeric>
#include <cstdint>
#include <limits>
#include <cctype>
#include <unordered_set>

#include "defines.hpp"
#include "index/ivf/ivf_probe.hpp"   // Use the probe version with statistics
#include "utils/io.hpp"
#include "utils/stopw.hpp"
#include "utils/tools.hpp"

using PID         = rabitqlib::PID;
using index_type  = rabitqlib::ivf_probe::IVF;
using data_type   = rabitqlib::RowMajorArray<float>;
using gt_type     = rabitqlib::RowMajorArray<uint32_t>;
using SearchStats = rabitqlib::ivf_probe::SearchStats;
using rabitqlib::ivf_probe::finalize_stats;

// ===== Global configuration =====
static size_t topk       = 100;
static size_t test_round = 2;     // Change to 1/2/3 ... as needed

// ===== One round: run the full query set, return Recall/QPS for this round, and accumulate statistics into stats_round =====
struct RoundResult { double recall=0.0, qps=0.0; };

static RoundResult run_one_round(
    index_type& ivf,
    const data_type& query,
    const gt_type& gt,
    size_t nprobe,
    bool use_hacc,
    SearchStats& stats_round // Accumulated statistics for this round (across all queries)
) {
    const size_t nq        = query.rows();
    const size_t total_cnt = nq * topk;
    rabitqlib::StopW stopw;

    size_t total_correct = 0;
    double total_time_us = 0.0;
    std::vector<PID> results(topk);

    for (size_t i = 0; i < nq; ++i) {
        stopw.reset();
        ivf.search(&query(i, 0), topk, nprobe, results.data(), use_hacc, &stats_round);
        total_time_us += stopw.get_elapsed_micro();

        // Naively compute recall@topk
        for (size_t j = 0; j < topk; ++j) {
            uint32_t pid = results[j];
            for (size_t k = 0; k < topk; ++k) {
                if (gt(i, k) == pid) { ++total_correct; break; }
            }
        }
    }
    RoundResult rr;
    rr.recall = double(total_correct) / double(total_cnt);
    rr.qps    = double(nq) / (total_time_us / 1e6);
    return rr;
}

// ===== Write the (bit, nprobe) summary CSV: bit,nprobe,recall,QPS,DCT =====
static void append_summary_csv_header_if_needed(const std::string& path) {
    std::ifstream chk(path);
    bool empty = !chk.good() || (chk.peek() == std::ifstream::traits_type::eof());
    if (empty) {
        std::ofstream ofs(path, std::ios::app);
        ofs << "bit,nprobe,recall,QPS,DCT\n";
    }
}

static void append_summary_csv_row(
    const std::string& path, int bit, size_t nprobe,
    double recall, double qps, double dct_ns
) {
    std::ofstream ofs(path, std::ios::app);
    ofs.imbue(std::locale::classic());
    ofs << std::fixed << std::setprecision(6);
    ofs << bit << ',' << nprobe << ',' << recall << ',' << qps << ',' << dct_ns << '\n';
}

// Write the cluster count matrix (binary): <prefix>_bit<bit>.bin
// ---- 32-bit saturating accumulation (overflow prevention)----
static inline void add_u32_sat(uint32_t& dst, uint32_t inc) {
    uint32_t space = std::numeric_limits<uint32_t>::max() - dst;
    if (inc > space) dst = std::numeric_limits<uint32_t>::max();
    else dst += inc;
}
//
//static bool write_cluster_counts_bin(
//    const std::string& prefix, int bit,
//    const std::vector<size_t>& nprobes,
//    const std::vector<std::vector<uint32_t>>& matrix
//) {
//    if (matrix.empty()) return false;
//
//    const uint32_t rows = static_cast<uint32_t>(matrix.size());
//    const uint32_t cols = static_cast<uint32_t>(matrix[0].size());
//
//    // Shape consistency check
//    for (size_t r = 0; r < matrix.size(); ++r) {
//        if (matrix[r].size() != cols) {
//            std::cerr << "[write_cluster_counts_bin] row " << r
//                      << " has cols=" << matrix[r].size()
//                      << " != " << cols << "\n";
//            return false;
//        }
//    }
//    if (nprobes.size() != matrix.size()) {
//        std::cerr << "[write_cluster_counts_bin] nprobes.size()=" << nprobes.size()
//                  << " != rows=" << matrix.size() << "\n";
//        // Do not force exit: return false if needed.
//    }
//
//    std::string bin_path = prefix + "_bit" + std::to_string(bit) + ".bin";
//    std::ofstream ofs(bin_path, std::ios::binary);
//    if (!ofs) {
//        std::cerr << "Failed to open bin file: " << bin_path << "\n";
//        return false;
//    }
//
//    ofs.write(reinterpret_cast<const char*>(&rows), sizeof(uint32_t));
//    ofs.write(reinterpret_cast<const char*>(&cols), sizeof(uint32_t));
//    for (const auto& row : matrix) {
//        ofs.write(reinterpret_cast<const char*>(row.data()), cols * sizeof(uint32_t));
//    }
//
//    // Save the nprobes mapping separately as CSV (keeping the current convention)
//    std::string np_csv = prefix + "_bit" + std::to_string(bit) + "_nprobes.csv";
//    std::ofstream npofs(np_csv);
//    if (npofs) {
//        npofs << "row_index,nprobe\n";
//        for (size_t i = 0; i < nprobes.size(); ++i) npofs << i << "," << nprobes[i] << "\n";
//    }
//    return true;
//}

// Write the cluster count matrix (CSV): <prefix>_bit<bit>.csv
// Structure: the header is "nprobe,c0,c1,...,c{K-1}"
// Each subsequent row: nprobe value + K uint32 counts
static bool write_cluster_counts_csv(
    const std::string& prefix,
    int bit,
    const std::vector<size_t>& nprobes,
    const std::vector<std::vector<uint32_t>>& matrix
) {
    if (matrix.empty()) return false;
    const size_t rows = matrix.size();
    const size_t cols = matrix[0].size();

    // Shape check
    if (nprobes.size() != rows) {
        std::cerr << "[write_cluster_counts_csv] nprobes.size()=" << nprobes.size()
                  << " != rows=" << rows << "\n";
        // Do not force exit; continuing to write is possible, but returning failure is safer here.
        return false;
    }
    for (size_t r = 0; r < rows; ++r) {
        if (matrix[r].size() != cols) {
            std::cerr << "[write_cluster_counts_csv] ragged row at r=" << r
                      << " cols=" << matrix[r].size() << " != " << cols << "\n";
            return false;
        }
    }

    const std::string csv_path = prefix + "_bit" + std::to_string(bit) + ".csv";
    std::ofstream ofs(csv_path);
    if (!ofs) {
        std::cerr << "Failed to open csv file: " << csv_path << "\n";
        return false;
    }

    // Header
    ofs << "nprobe";
    for (size_t c = 0; c < cols; ++c) ofs << ",c" << c;
    ofs << "\n";

    // Data
    for (size_t r = 0; r < rows; ++r) {
        ofs << nprobes[r];
        const auto& row = matrix[r];
        for (size_t c = 0; c < cols; ++c) ofs << ',' << row[c];
        ofs << '\n';
    }
    return true;
}

// Parse strings such as "[10,20,30]" / "{10, 20, 30}" / "10,20;30  40" into vector<size_t>
// Rule: scan all digit sequences; non-digits are separators; deduplicate while preserving the first occurrence order.
static std::vector<size_t> parse_size_list(const std::string& s) {
    std::vector<size_t> out;
    size_t cur = 0;
    bool in_num = false;
    for (char ch : s) {
        if (std::isdigit(static_cast<unsigned char>(ch))) {
            cur = cur * 10 + (ch - '0');
            in_num = true;
        } else {
            if (in_num) {
                out.push_back(cur);
                cur = 0;
                in_num = false;
            }
        }
    }
    if (in_num) out.push_back(cur);

    // Deduplicate while preserving order
    std::vector<size_t> uniq;
    std::unordered_set<size_t> seen;
    uniq.reserve(out.size());
    for (size_t v : out) {
        if (!seen.count(v)) {
            uniq.push_back(v);
            seen.insert(v);
        }
    }
    return uniq;
}

int main(int argc, char** argv) {
    // Arguments:
    // arg1: index root path template (e.g., /root/ivf_4096_(bit))
    // arg2: query .fvecs
    // arg3: groundtruth .ivecs
    // arg4: summary CSV path (bit,nprobe,recall,QPS,DCT)
    // arg5: per-bit cluster count matrix file prefix (generates <prefix>_bitX.bin / _bitX_nprobes.csv)
    // arg6: nprobe list string, e.g., "[10,20,30,40,60,80,100,150,200,300,450]"
    // arg7: [optional] "true"/"false" whether to use HACC (default: true)
    if (argc < 8) {
        std::cerr
            << "Usage: " << argv[0]
            << " <index_root_tpl> <query.fvecs> <gt.ivecs> <summary.csv> <counts_prefix> <nprobe_list_str> [use_hacc]\n"
            << "  index_root_tpl example: /data/root/ivf_4096_(bit)\n"
            << "  nprobe_list_str example: \"[10,20,30,40,60,80,100,150,200,300,450]\"\n"
            << "  bit_list_str example: \"[1,2,3,4,5,6,7,8,9]\" or \"[4]\"\n";
        return 1;
    }

    const std::string index_tpl = argv[1];
    const char* query_file      = argv[2];
    const char* gt_file         = argv[3];
    const std::string summary_csv_path = argv[4];
    const std::string counts_prefix    = argv[5];

    const std::string nprobe_list_str = argv[6];
    std::vector<size_t> nprobe_list = parse_size_list(nprobe_list_str);
    if (nprobe_list.empty()) {
        std::cerr << "Parsed nprobe_list is empty. Input was: " << nprobe_list_str << "\n";
        return 1;
    }

    // Parse bit_list_str (e.g., "[1,2,3,4,5,6,7,8,9]" or "[4]")
    const std::string bit_list_str = argv[7];
    std::vector<size_t> bit_sizes = parse_size_list(bit_list_str);
    if (bit_sizes.empty()) {
        std::cerr << "Parsed bits list is empty. Input was: " << bit_list_str << "\n";
        return 1;
    }
    std::vector<int> bits;
    bits.reserve(bit_sizes.size());
    for (size_t v : bit_sizes) {
        bits.push_back(static_cast<int>(v));
    }

    bool use_hacc = true;
    if (argc > 8) {
        std::string hacc_str(argv[8]);
        if (hacc_str == "false") { use_hacc = false; std::cout << "Do not use Hacc FastScan\n"; }
    }

    // Load data
    data_type query; rabitqlib::load_vecs<float, data_type>(query_file, query);
    gt_type gt;     rabitqlib::load_vecs<uint32_t, gt_type>(gt_file, gt);

    append_summary_csv_header_if_needed(summary_csv_path);

    for (int bit : bits) {
        // Build the index path
        std::string index_path = index_tpl;
        if (auto pos = index_path.find("(bit)"); pos != std::string::npos)
            index_path.replace(pos, 5, std::to_string(bit));

        // Load the index
        index_type ivf; ivf.load(index_path.c_str());
        const size_t K = ivf.num_clusters();

        // Prepare the matrix for the current bit: rows = nprobes, cols = K
        std::vector<std::vector<uint32_t>> cluster_counts_matrix;
        cluster_counts_matrix.reserve(nprobe_list.size());

        for (size_t nprobe_req : nprobe_list) {
            const size_t nprobe = std::min(nprobe_req, K);

            // -- Run round by round -- //
            std::vector<double> recalls(test_round, 0.0);
            std::vector<double> qpses(test_round, 0.0);
            std::vector<double> round_avg_time_ns(test_round, 0.0);

            // For count semantics, accumulate the count from each round (summed by cluster)
            std::vector<uint32_t> counts_sum_this_row(K, 0);

            for (size_t r = 0; r < test_round; ++r) {
                SearchStats stats_round;
                stats_round.init(K);

                RoundResult rr = run_one_round(ivf, query, gt, nprobe, use_hacc, stats_round);
                recalls[r] = rr.recall;
                qpses[r]   = rr.qps;

                // DCT comes from the second return value of finalize_stats (global average per-computation time in ns)
                auto [ignored_per_cluster_avg, global_avg_time_ns] = finalize_stats(stats_round);
                round_avg_time_ns[r] = global_avg_time_ns;

                // Accumulate this round's per-cluster distance computation counts into the row vector
                for (size_t c = 0; c < K; ++c) {
                    uint64_t v64 = static_cast<uint64_t>(stats_round.cluster_vecpair_distance_counts[c]);
                    uint32_t inc = (v64 > std::numeric_limits<uint32_t>::max())
                                   ? std::numeric_limits<uint32_t>::max()
                                   : static_cast<uint32_t>(v64);
                    add_u32_sat(counts_sum_this_row[c], inc);
                }
            }

            // -- Average across multiple rounds: recall / QPS / DCT -- //
            auto avg_val = [](const std::vector<double>& v){
                return v.empty()? 0.0 : std::accumulate(v.begin(), v.end(), 0.0) / double(v.size());
            };
            const double avg_recall = avg_val(recalls);
            const double avg_qps    = avg_val(qpses);
            const double avg_dct_ns = avg_val(round_avg_time_ns);

            // Record to the summary CSV
            append_summary_csv_row(summary_csv_path, bit, nprobe_req, avg_recall, avg_qps, avg_dct_ns);

            // Add the current bit's row to the matrix (for count semantics, use the sum across rounds here)
            cluster_counts_matrix.push_back(std::move(counts_sum_this_row));

            // Console message
            std::cout << "[bit=" << bit << ", nprobe=" << nprobe_req << "] "
                      << "recall=" << std::fixed << std::setprecision(6) << avg_recall
                      << ", QPS=" << avg_qps
                      << ", DCT(ns)=" << avg_dct_ns
                      << "  (cap to K=" << nprobe << ")\n";
        }

        // Write the cluster count matrix for the current bit (bin + nprobes csv)
        if (!write_cluster_counts_csv(counts_prefix, bit, nprobe_list, cluster_counts_matrix)) {
            std::cerr << "Failed to write cluster counts for bit=" << bit << "\n";
        }
    }

    return 0;
}
