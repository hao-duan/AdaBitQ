#include <iostream>
#include <iomanip>
#include <filesystem>
#include <string>
#include <vector>
#include <algorithm>
#include <limits>
#include <cstdlib>

#include "defines.hpp"
#include "index/ivf/ivf.hpp"
#include "utils/io.hpp"
#include "utils/stopw.hpp"
#include "utils/tools.hpp"

using PID        = rabitqlib::PID;
using index_type = rabitqlib::ivf::IVF;
using data_type  = rabitqlib::RowMajorArray<float>;
using gt_type    = rabitqlib::RowMajorArray<uint32_t>;

static size_t topk = 100;

static inline size_t step_delta(size_t nprobe) {
    if (nprobe < 200)                return 1;
    else if (nprobe < 400)           return 2;
    else if (nprobe < 700)           return 4;
    else if (nprobe <= 1500)         return 10;
    else if (nprobe <= 2000)         return 20;
    else if (nprobe <= 4000)         return 50;
    else                             return 100;
}

static inline std::pair<double,double>
evaluate_one(const index_type& ivf, const data_type& query, const gt_type& gt,
             size_t nprobe, bool use_hacc) {
    const size_t nq = query.rows();
    const size_t total_count = nq * topk;

    rabitqlib::StopW stopw;
    size_t total_correct = 0;
    double total_time_us = 0.0;

    std::vector<PID> results(topk);
    for (size_t i = 0; i < nq; ++i) {
        stopw.reset();
        ivf.search(&query(i,0), topk, nprobe, results.data(), use_hacc);
        total_time_us += stopw.get_elapsed_micro();

        for (size_t j = 0; j < topk; ++j) {
            auto pid = results[j];
            for (size_t k = 0; k < topk; ++k) {
                if (gt(i,k) == pid) { ++total_correct; break; }
            }
        }
    }
    double recall = double(total_correct) / double(total_count);
    double qps    = double(nq) / (total_time_us / 1e6);
    return {recall, qps};
}

int main(int argc, char** argv) {
    if (argc < 8) {
        std::cerr
            << "Usage: " << argv[0]
            << " <index_path> <query.fvecs> <gt.ivecs> <out.csv> <class_name> <target_recall> <test_round> [use_hacc]\n";
        return 1;
    }

    const char* index_file = argv[1];
    const char* query_file = argv[2];
    const char* gt_file    = argv[3];
    const char* csv_path   = argv[4];
    const std::string class_name = argv[5];
    const double target_recall = std::stod(argv[6]);
    const size_t test_round = static_cast<size_t>(std::stoul(argv[7]));

    bool use_hacc = true;
    if (argc > 8) {
        std::string hacc_str(argv[8]);
        if (hacc_str == "false") {
            use_hacc = false;
            std::cout << "Do not use Hacc FastScan\n";
        }
    }

    data_type query;
    gt_type gt;
    rabitqlib::load_vecs<float, data_type>(query_file, query);
    rabitqlib::load_vecs<uint32_t, gt_type>(gt_file, gt);

    index_type ivf;
    ivf.load(index_file);

    std::vector<size_t> all_nprobes;
    all_nprobes.push_back(5);
    for (size_t i = 10;  i < 200;  i += 10)  all_nprobes.push_back(i);
    for (size_t i = 200; i < 400;  i += 20)  all_nprobes.push_back(i);
    for (size_t i = 400; i <= 700; i += 40)  all_nprobes.push_back(i);
    for (size_t i = 700; i <= 1500; i += 100) all_nprobes.push_back(i);
    for (size_t i = 1500; i <= 2000; i += 200) all_nprobes.push_back(i);
    for (size_t i = 2000; i <= 4000; i += 500) all_nprobes.push_back(i);
    all_nprobes.push_back(6000);
    all_nprobes.push_back(10000);
    all_nprobes.push_back(15000);

    const size_t K = ivf.num_clusters();
    for (auto& v : all_nprobes) if (v > K) v = K;
    std::sort(all_nprobes.begin(), all_nprobes.end());
    all_nprobes.erase(std::unique(all_nprobes.begin(), all_nprobes.end()), all_nprobes.end());

    double sum_recall = 0.0, sum_qps = 0.0;
    double sum_nprobe = 0.0;

    for (size_t r = 0; r < test_round; ++r) {
        bool   found_above = false;
        size_t best_n_above = 0;
        double best_recall_above = 0.0, best_qps_above = 0.0;

        bool   have_below = false;
        size_t best_n_below = 0;
        double best_recall_below = -1.0, best_qps_below = 0.0;

        for (size_t idx = 0; idx < all_nprobes.size(); ++idx) {
            size_t nprobe = all_nprobes[idx];
            auto [rec, qps] = evaluate_one(ivf, query, gt, nprobe, use_hacc);

            if (rec >= target_recall) {
                found_above = true;
                best_n_above = nprobe;
                best_recall_above = rec;
                best_qps_above = qps;

                while (best_n_above > 1) {
                    size_t d = step_delta(best_n_above);
                    size_t cand = (best_n_above > d ? best_n_above - d : 1);
                    if (cand == best_n_above) break;

                    auto [rec2, qps2] = evaluate_one(ivf, query, gt, cand, use_hacc);
                    if (rec2 >= target_recall) {
                        best_n_above = cand;
                        best_recall_above = rec2;
                        best_qps_above = qps2;
                    } else {
                        break;
                    }
                }
                break;
            } else {
                if (rec > best_recall_below ||
                    (rec == best_recall_below && qps > best_qps_below)) {
                    have_below = true;
                    best_n_below = nprobe;
                    best_recall_below = rec;
                    best_qps_below = qps;
                }
            }
        }

        double round_recall, round_qps;
        size_t round_nprobe = 0;
        if (found_above) {
            round_recall = best_recall_above;
            round_qps    = best_qps_above;
            round_nprobe = best_n_above;
            std::cout << "[Round " << (r+1) << "] TARGET HIT -> "
                      << "recall=" << std::fixed << std::setprecision(6) << round_recall
                      << ", QPS=" << round_qps
                      << ", nprobe=" << round_nprobe << "\n";
        } else if (have_below) {
            round_recall = best_recall_below;
            round_qps    = best_qps_below;
            round_nprobe = best_n_below;
            std::cout << "[Round " << (r+1) << "] TARGET NOT REACHED -> "
                      << "recall=" << std::fixed << std::setprecision(6) << round_recall
                      << ", QPS=" << round_qps
                      << ", nprobe=" << round_nprobe << "\n";
        } else {
            std::cerr << "[Round " << (r+1) << "] No nprobe evaluated? Check list.\n";
            return 2;
        }

        sum_recall += round_recall;
        sum_qps    += round_qps;
        sum_nprobe += static_cast<double>(round_nprobe);
    }

    const double avg_recall = sum_recall / double(test_round);
    const double avg_qps    = sum_qps / double(test_round);
    const double avg_nprobe = sum_nprobe / double(test_round);

    std::ofstream csv(csv_path, std::ios::app);
    if (!csv) {
        std::cerr << "Failed to open csv file: " << csv_path << '\n';
        return 3;
    }

    if (csv.tellp() == 0) csv << "class,target_recall,nprobe,real_recall,QPS\n";

    csv.imbue(std::locale::classic());
    csv << std::fixed << std::setprecision(6);

    csv << class_name << ','
        << target_recall << ','
        << avg_nprobe << ','
        << avg_recall << ','
        << avg_qps << '\n';

    std::cout << "FINAL_AVG\t" << class_name
              << '\t' << target_recall
              << '\t' << std::fixed << std::setprecision(6) << avg_recall
              << '\t' << avg_qps
              << "\tavg_nprobe=" << avg_nprobe
              << '\n';

    return 0;
}
