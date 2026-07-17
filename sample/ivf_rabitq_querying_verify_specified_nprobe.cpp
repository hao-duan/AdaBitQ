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

// 分段 delta 规则（细调用）
//static inline size_t step_delta(size_t nprobe) {
//    if (nprobe < 200)                return 1;
//    else if (nprobe < 400)           return 2;
//    else if (nprobe < 700)           return 4;
//    else if (nprobe <= 1500)         return 10;
//    else if (nprobe <= 2000)         return 20;
//    else if (nprobe <= 4000)         return 50;
//    else                             return 100;  // >4000 兜底
//}
//static inline size_t step_delta(size_t nprobe) {
//    if (nprobe < 50)                return 1;
//    else if (nprobe < 200)           return 2;
//    else if (nprobe < 400)           return 4;
//    else if (nprobe < 800)           return 8;
//    else if (nprobe < 1200)         return 10;
//    else if (nprobe < 1600)         return 20;
//    else if (nprobe < 2200)         return 30;
//    else if (nprobe < 4000)         return 50;
//    else                             return 100;  // >4000 兜底
//}
static inline size_t step_delta(size_t nprobe) {
    if (nprobe < 50)                return 1;
    else if (nprobe < 100)           return 2;
    else if (nprobe < 200)           return 4;
    else if (nprobe < 400)           return 8;
    else if (nprobe < 800)           return 12;
    else if (nprobe < 1200)         return 20;
    else if (nprobe < 1600)         return 40;
    else if (nprobe < 2200)         return 60;
    else if (nprobe < 4000)         return 80;
    else                             return 100;  // >4000 兜底
}

// 评估某个 nprobe 的 recall/QPS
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

        // 朴素 recall@topk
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
    if (argc < 9) {
    std::cerr
        << "Usage: " << argv[0]
        << " <index_path> <query.fvecs> <gt.ivecs> <out.csv> <class_name> <target_recall> <test_round> <initial_nprobe> [use_hacc]\n";
    return 1;
}

    const char* index_file = argv[1];
    const char* query_file = argv[2];
    const char* gt_file    = argv[3];
    const char* csv_path   = argv[4];
    const std::string class_name = argv[5];
    const double target_recall = std::stod(argv[6]);
    const size_t test_round = static_cast<size_t>(std::stoul(argv[7]));
    size_t initial_nprobe = static_cast<size_t>(std::stoul(argv[8]));

    bool use_hacc = true;
    if (argc > 9) {
        std::string hacc_str(argv[9]);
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

    // 不超过簇数
    const size_t K = ivf.num_clusters();
    if (initial_nprobe < 1) initial_nprobe = 1;
    if (initial_nprobe > K) initial_nprobe = K;

    // 多轮评测：每一轮找到“满足目标的最小 nprobe”（若达不到，则取目标线下方最好方案），记录该轮的 recall / QPS
    double sum_recall = 0.0, sum_qps = 0.0;
    double sum_nprobe = 0.0;

    for (size_t r = 0; r < test_round; ++r) {
        bool   found_above = false;
        size_t best_n_above = 0;
        double best_recall_above = 0.0, best_qps_above = 0.0;

        bool   have_below = false;
        size_t best_n_below = 0;
        double best_recall_below = -1.0, best_qps_below = 0.0;

        // 主扫描，从外部传入的 initial_nprobe 开始评估
        size_t nprobe = initial_nprobe;
        auto [rec, qps] = evaluate_one(ivf, query, gt, nprobe, use_hacc);

        if (rec >= target_recall) {
            // 命中目标：向下细调到“仍满足目标的最小 nprobe”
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
        } else {
            // 未命中目标：向上增大 nprobe，直到达到目标或达到最大簇数 K
            have_below = true;
            best_n_below = nprobe;
            best_recall_below = rec;
            best_qps_below = qps;

            while (nprobe < K) {
                size_t d = step_delta(nprobe);
                size_t cand = nprobe + d;
                if (cand > K) cand = K;
                if (cand == nprobe) break;

                auto [rec2, qps2] = evaluate_one(ivf, query, gt, cand, use_hacc);

                if (rec2 >= target_recall) {
                    found_above = true;
                    best_n_above = cand;
                    best_recall_above = rec2;
                    best_qps_above = qps2;

                    // 达到目标后，沿用原逻辑向下细调
                    while (best_n_above > 1) {
                        size_t d2 = step_delta(best_n_above);
                        size_t cand2 = (best_n_above > d2 ? best_n_above - d2 : 1);
                        if (cand2 == best_n_above) break;

                        auto [rec3, qps3] = evaluate_one(ivf, query, gt, cand2, use_hacc);
                        if (rec3 >= target_recall) {
                            best_n_above = cand2;
                            best_recall_above = rec3;
                            best_qps_above = qps3;
                        } else {
                            break;
                        }
                    }
                    break;
                } else {
                    if (rec2 > best_recall_below ||
                        (rec2 == best_recall_below && qps2 > best_qps_below)) {
                        best_n_below = cand;
                        best_recall_below = rec2;
                        best_qps_below = qps2;
                    }
                }

                nprobe = cand;
            }
        }

        double round_recall, round_qps;
        size_t round_nprobe = 0;
        if (found_above) {
            round_recall = best_recall_above;
            round_qps    = best_qps_above;
            round_nprobe = best_n_above;   // 新增
            std::cout << "[Round " << (r+1) << "] TARGET HIT -> "
                      << "recall=" << std::fixed << std::setprecision(6) << round_recall
                      << ", QPS=" << round_qps
                      << ", nprobe=" << round_nprobe << "\n";
        } else if (have_below) {
            round_recall = best_recall_below;
            round_qps    = best_qps_below;
            round_nprobe = best_n_below;   // 新增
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

    // 修改：增加 nprobe 字段
    if (csv.tellp() == 0) csv << "class,target_recall,nprobe,real_recall,QPS\n";

    csv.imbue(std::locale::classic());
    csv << std::fixed << std::setprecision(6);

    // 注意：nprobe 写平均值（可保留 1 位小数或 0 位；这里用 6 位统一）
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
