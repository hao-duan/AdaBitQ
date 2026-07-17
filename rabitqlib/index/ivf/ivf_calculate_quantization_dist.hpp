#pragma once

#include <immintrin.h>
#include <omp.h>

#include <algorithm>
#include <cassert>
#include <limits>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <iostream>
#include <vector>
#include <unordered_map>
#include <chrono>
#ifdef _OPENMP
#include <omp.h>
#endif


#include "defines.hpp"
#include "fastscan/fastscan.hpp"
#include "index/estimator.hpp"
#include "index/ivf/cluster.hpp"
#include "index/ivf/initializer.hpp"
#include "index/query.hpp"
#include "quantization/data_layout.hpp"
#include "quantization/rabitq.hpp"
#include "utils/buffer.hpp"
#include "utils/memory.hpp"
#include "utils/rotator.hpp"
#include "utils/space.hpp"

#define RABITQ_SAFE_DEGEN_FALLBACK 1

namespace rabitqlib::ivf_calculate_quantization_dist{
using rabitqlib::ivf::Cluster;
using rabitqlib::ivf::Initializer;
using rabitqlib::ivf::FlatInitializer;
using rabitqlib::ivf::HNSWInitializer;

struct PairHash {
    template <class T1, class T2>
    std::size_t operator()(const std::pair<T1, T2>& p) const noexcept {
        std::size_t h1 = std::hash<T1>{}(p.first);
        std::size_t h2 = std::hash<T2>{}(p.second);
        // 64-bit mix
        return h1 ^ (h2 + 0x9e3779b97f4a7c15ULL + (h1<<6) + (h1>>2));
    }
};

static inline float sanitize_sqdist(float v, float neg_eps = 1e-6f) {
    if (!std::isfinite(v)) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    if (v < 0.f) {
        if (v >= -neg_eps) return 0.f;
        return std::numeric_limits<float>::quiet_NaN();
    }
    return v;
}

static inline float pick_valid_sqdist(float primary, float fallback, float neg_eps = 1e-6f) {
    float v = sanitize_sqdist(primary, neg_eps);
    return std::isfinite(v) ? v : fallback;
}

static inline float finalize_sqdist(float v, float neg_eps = 1e-6f) {
    v = sanitize_sqdist(v, neg_eps);
    if (!std::isfinite(v)) return 0.f;
    return (v < 0.f) ? 0.f : v;
}

using DistanceKey = std::pair<size_t, PID>;
using DistanceMap = std::unordered_map<DistanceKey, std::vector<float>, PairHash>;

class IVF {
   private:
    Initializer* initer_ = nullptr;      // initializer for find candidate cluster
    char* batch_data_ = nullptr;         // 1-bit code and factors
    char* ex_data_ = nullptr;            // code for remaining bits
    PID* ids_ = nullptr;                 // PID of vectors (orgnized by clusters)
    size_t num_;                         // num of data points
    size_t dim_;                         // dimension of data points
    size_t padded_dim_;                  // dimension after padding,
    size_t num_cluster_;                 // num of centroids (clusters)
    size_t ex_bits_;                     // total bits = ex_bits_ + 1
    RotatorType type_;                   // type of rotator
    Rotator<float>* rotator_ = nullptr;  // Data Rotator
    std::vector<Cluster> cluster_lst_;   // List of clusters in ivf
    MetricType metric_type_ = rabitqlib::METRIC_L2;  // metric type
    float (*ip_func_)(const float*, const uint8_t*, size_t) = nullptr;

    mutable std::vector<std::unique_ptr<std::unordered_map<PID, size_t>>> id2pos_cache_;

    inline void ensure_id2pos_cache() const {
        if (id2pos_cache_.size() != num_cluster_) {
            id2pos_cache_.clear();
            id2pos_cache_.resize(num_cluster_);
        }
    }
    inline const std::unordered_map<PID, size_t>& id2pos_for_cluster(size_t g) const {
        ensure_id2pos_cache();
        if (!id2pos_cache_[g]) {
        #ifdef _OPENMP
            #pragma omp critical(rabitq_ivf_id2pos_build)
            {
                if (!id2pos_cache_[g]) {
                    auto mp = std::make_unique<std::unordered_map<PID, size_t>>();
                    const auto& cl = cluster_lst_[g];
                    const PID* ids = cl.ids();
                    mp->reserve(cl.num());
                    for (size_t i = 0; i < cl.num(); ++i) {
                        (*mp)[ids[i]] = i;
                    }
                    id2pos_cache_[g] = std::move(mp);
                }
            }
        #else
            auto mp = std::make_unique<std::unordered_map<PID, size_t>>();
            const auto& cl = cluster_lst_[g];
            const PID* ids = cl.ids();
            mp->reserve(cl.num());
            for (size_t i = 0; i < cl.num(); ++i) {
                (*mp)[ids[i]] = i;
            }
            id2pos_cache_[g] = std::move(mp);
        #endif
        }
        return *id2pos_cache_[g];
    }

    void quantize_cluster(
        Cluster&,
        const std::vector<PID>&,
        const float*,
        const float*,
        float*,
        const quant::RabitqConfig&
    );

    [[nodiscard]] size_t ids_bytes() const { return sizeof(PID) * num_; }

    // get num of bytes used for 1-bit code and corresponding factors
    [[nodiscard]] size_t batch_data_bytes(const std::vector<size_t>& cluster_sizes) const {
        assert(cluster_sizes.size() == num_cluster_);  // num of clusters
        size_t total_blocks = 0;
        for (auto size : cluster_sizes) {
            total_blocks += div_round_up(size, fastscan::kBatchSize);
        }
        return total_blocks * BatchDataMap<float>::data_bytes(padded_dim_);
    }

    [[nodiscard]] size_t ex_data_bytes() const {
        return ExDataMap<float>::data_bytes(padded_dim_, ex_bits_) * num_;
    }

    void allocate_memory(const std::vector<size_t>&);

    void init_clusters(const std::vector<size_t>&);

    void free_memory() {
        ::delete initer_;
        std::free(batch_data_);
        std::free(ex_data_);
        std::free(ids_);
    }

   public:
    explicit IVF() {}
    explicit IVF(
        size_t,
        size_t,
        size_t,
        size_t,
        MetricType metric_type = rabitqlib::METRIC_L2,
        RotatorType type = RotatorType::FhtKacRotator
    );

    ~IVF();

    void construct(const float*, const float*, const PID*, bool);

    void save(const char*) const;

    void load(const char*);

     /**
     *
     *
     */
    void eval_quantized_dists_for_ids(
        const float* queries,
        size_t Nq,
        const std::unordered_map<std::pair<size_t, PID>, std::vector<PID>, PairHash>& idx_true_qg,
        std::unordered_map<std::pair<size_t, PID>, std::vector<float>, PairHash>& dists_out,
        bool use_hacc = true,
        bool enable_parallel = true
    ) const;

    [[nodiscard]] size_t padded_dim() const { return this->padded_dim_; }

    [[nodiscard]] size_t num_clusters() const { return this->num_cluster_; }
};

inline IVF::IVF(
    size_t n,
    size_t dim,
    size_t cluster_num,
    size_t bits,
    MetricType metric_type,
    RotatorType type
)
    : num_(n)
    , dim_(dim)
    , padded_dim_(dim)
    , num_cluster_(cluster_num)
    , ex_bits_(bits - 1)
    , type_(type)
    , metric_type_(metric_type) {
    if (bits < 1 || bits > 9) {
        std::cerr << "Invalid number of bits for quantization in IVF::IVF\n";
        std::cerr << "Expected: 1 to 9  Input:" << bits << '\n';
        std::cerr.flush();
        exit(1);
    };
    rotator_ = choose_rotator<float>(dim, type, round_up_to_multiple(dim_, 64));
    padded_dim_ = rotator_->size();
    /* check size */
    assert(padded_dim_ % 64 == 0);
    assert(padded_dim_ >= dim_);
}

inline IVF::~IVF() {
    delete rotator_;
    free_memory();
}

/**
 * @brief Construct clusters in IVF
 *
 * @param data Data objects (N*DIM)
 * @param centroids Centroid vectors (K*DIM)
 * @param clustter_ids Cluster ID for each data objects
 */
inline void IVF::construct(
    const float* data, const float* centroids, const PID* cluster_ids, bool faster = false
) {
    std::cout << "Start IVF construction...\n";

    // get id list for each cluster
    std::cout << "\tLoading clustering information...\n";
    std::vector<size_t> counts(num_cluster_, 0);
    std::vector<std::vector<PID>> id_lists(num_cluster_);
    for (size_t i = 0; i < num_; ++i) {
        PID cid = cluster_ids[i];
        if (cid >= num_cluster_) {
            std::cerr << "Bad cluster id\n";
            exit(1);
        }
        id_lists[cid].push_back(static_cast<PID>(i));
        counts[cid] += 1;
    }

    allocate_memory(counts);

    // init the cluster list
    init_clusters(counts);

    // all rotated centroids
    std::vector<float> rotated_centroids(num_cluster_ * padded_dim_);

    quant::RabitqConfig config;
    if (faster) {
        config = quant::faster_config(padded_dim_, ex_bits_ + 1);
    }

    /* Quantize each cluster */
#pragma omp parallel for schedule(dynamic)
    for (size_t i = 0; i < num_cluster_; ++i) {
        const float* cur_centroid = centroids + (i * dim_);
        float* cur_rotated_c = &rotated_centroids[i * padded_dim_];
        Cluster& cp = cluster_lst_[i];
        quantize_cluster(cp, id_lists[i], data, cur_centroid, cur_rotated_c, config);
    }

    this->initer_->add_vectors(rotated_centroids.data());
}

inline void IVF::allocate_memory(const std::vector<size_t>& cluster_sizes) {
    std::cout << "Allocating memory for IVF...\n";
    if (num_cluster_ < 20000UL) {
        this->initer_ = new FlatInitializer(padded_dim_, num_cluster_);
    } else {
        this->initer_ = new HNSWInitializer(padded_dim_, num_cluster_);
    }
    this->batch_data_ =
        memory::align_allocate<64, char, true>(batch_data_bytes(cluster_sizes));
    if (ex_bits_ > 0) {
        this->ex_data_ = memory::align_allocate<64, char, true>(ex_data_bytes());
    }
    this->ids_ = memory::align_allocate<64, PID, true>(ids_bytes());

    this->ip_func_ = select_excode_ipfunc(ex_bits_);
}

/**
 * @brief intialize the cluster list: finding idx for all data
 */
inline void IVF::init_clusters(const std::vector<size_t>& cluster_sizes) {
    this->cluster_lst_.reserve(num_cluster_);
    size_t added_vectors = 0;
    size_t added_batches = 0;
    for (size_t i = 0; i < num_cluster_; ++i) {
        // find data location for current cluster
        size_t num = cluster_sizes[i];
        size_t num_batches = div_round_up(num, fastscan::kBatchSize);

        char* current_batch_data =
            batch_data_ + (BatchDataMap<float>::data_bytes(padded_dim_) * added_batches);
        char* current_ex_data =
            ex_data_ +
            (added_vectors * ExDataMap<float>::data_bytes(padded_dim_, ex_bits_));
        PID* ids = ids_ + added_vectors;

        Cluster cur_cluster(num, current_batch_data, current_ex_data, ids);
        this->cluster_lst_.push_back(std::move(cur_cluster));

        added_vectors += num;
        added_batches += num_batches;
    }
}

inline void IVF::quantize_cluster(
    Cluster& cp,
    const std::vector<PID>& IDs,
    const float* data,
    const float* cur_centroid,
    float* rotated_centroid,
    const quant::RabitqConfig& config
) {
    size_t num_points = IDs.size();
    if (cp.num() != num_points) {
        std::cerr << "Size of cluster and IDs are inequivalent\n";
        std::cerr << "Cluster: " << cp.num() << " IDs: " << num_points << '\n';
        exit(1);
    }

    // copy ids
    std::copy(IDs.begin(), IDs.end(), cp.ids());

    // rotate centroid
    this->rotator_->rotate(cur_centroid, rotated_centroid);

    // rotate vectors for this cluster
    std::vector<float> rotated_data(padded_dim_ * num_points);
    for (size_t i = 0; i < num_points; ++i) {
        rotator_->rotate(data + (IDs[i] * dim_), rotated_data.data() + (i * padded_dim_));
    }

    char* batch_data = cp.batch_data();
    char* ex_data = cp.ex_data();
    for (size_t i = 0; i < num_points; i += fastscan::kBatchSize) {
        size_t n = std::min(fastscan::kBatchSize, num_points - i);

        quant::quantize_split_batch(
            rotated_data.data() + (i * padded_dim_),
            rotated_centroid,
            n,
            padded_dim_,
            ex_bits_,
            batch_data,
            ex_data,
            metric_type_,
            config
        );

        batch_data += BatchDataMap<float>::data_bytes(padded_dim_);
        ex_data += ExDataMap<float>::data_bytes(padded_dim_, ex_bits_) * n;
    }
}

inline void IVF::save(const char* filename) const {
    if (cluster_lst_.size() == 0) {
        std::cerr << "IVF not constructed\n";
        return;
    }

    std::ofstream output(filename, std::ios::binary);

    /* Save meta data */
    output.write(reinterpret_cast<const char*>(&num_), sizeof(size_t));
    output.write(reinterpret_cast<const char*>(&dim_), sizeof(size_t));
    output.write(reinterpret_cast<const char*>(&num_cluster_), sizeof(size_t));
    output.write(reinterpret_cast<const char*>(&ex_bits_), sizeof(size_t));
    output.write(reinterpret_cast<const char*>(&type_), sizeof(type_));
    output.write(reinterpret_cast<const char*>(&metric_type_), sizeof(metric_type_));

    /* Save number of vectors of each cluster */
    std::vector<size_t> cluster_sizes;
    cluster_sizes.reserve(num_cluster_);
    for (const auto& cur_cluster : cluster_lst_) {
        cluster_sizes.push_back(cur_cluster.num());
    }
    output.write(
        reinterpret_cast<const char*>(cluster_sizes.data()),
        static_cast<long>(sizeof(size_t) * num_cluster_)
    );


    /* Save rotator */
    this->rotator_->save(output);

    /* Save data */
    this->initer_->save(output, filename);
    output.write(
        reinterpret_cast<const char*>(batch_data_),
        static_cast<long>(batch_data_bytes(cluster_sizes))
    );
    output.write(
        reinterpret_cast<const char*>(ex_data_), static_cast<long>(ex_data_bytes())
    );
    output.write(reinterpret_cast<const char*>(ids_), static_cast<long>(ids_bytes()));

    output.close();
}

inline void IVF::load(const char* filename) {
    std::cout << "Loading IVF...\n";
    std::ifstream input(filename, std::ios::binary);
    assert(input.is_open());

    /* Load meta data */
    std::cout << "\tLoading meta data...\n";
    input.read(reinterpret_cast<char*>(&this->num_), sizeof(size_t));
    input.read(reinterpret_cast<char*>(&this->dim_), sizeof(size_t));
    input.read(reinterpret_cast<char*>(&this->num_cluster_), sizeof(size_t));
    input.read(reinterpret_cast<char*>(&this->ex_bits_), sizeof(size_t));
    input.read(reinterpret_cast<char*>(&type_), sizeof(type_));
    input.read(reinterpret_cast<char*>(&metric_type_), sizeof(metric_type_));

    rotator_ = choose_rotator<float>(dim_, type_, round_up_to_multiple(dim_, 64));
    padded_dim_ = rotator_->size();

    /* Load number of vectors of each cluster */
    std::vector<size_t> cluster_sizes(num_cluster_, 0);
    input.read(
        reinterpret_cast<char*>(cluster_sizes.data()),
        static_cast<long>(sizeof(size_t) * num_cluster_)
    );

    size_t tmp =
        std::accumulate(cluster_sizes.begin(), cluster_sizes.end(), static_cast<size_t>(0));
    if (tmp != num_) {
        std::cerr << "The sum of cluster num != total number of points\n";
        exit(1);
    }

    /* Load rotator */
    this->rotator_->load(input);

    /* Load data */
    free_memory();
    allocate_memory(cluster_sizes);
    this->initer_->load(input, filename);
    input.read(batch_data_, static_cast<long>(batch_data_bytes(cluster_sizes)));
    input.read(ex_data_, static_cast<long>(ex_data_bytes()));
    input.read(reinterpret_cast<char*>(ids_), static_cast<long>(ids_bytes()));

    /* Init each cluster */
    init_clusters(cluster_sizes);

    input.close();
    std::cout << "Index loaded\n";
}

inline void IVF::eval_quantized_dists_for_ids(
    const float* queries,
    size_t Nq,
    const std::unordered_map<std::pair<size_t, PID>, std::vector<PID>, PairHash>& idx_true_qg,
    std::unordered_map<std::pair<size_t, PID>, std::vector<float>, PairHash>& dists_out,
    bool use_hacc,
    bool enable_parallel
) const {
    dists_out.clear();
    if (metric_type_ != METRIC_L2) {
        std::cerr << "[IVF::eval_quantized_dists_for_ids] Only METRIC_L2 is supported.\n";
        std::abort();
    }

    std::vector<float> rotated_queries(static_cast<size_t>(Nq) * padded_dim_);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(enable_parallel)
#endif
    for (size_t qi = 0; qi < Nq; ++qi) {
        rotator_->rotate(queries + qi * dim_, rotated_queries.data() + qi * padded_dim_);
    }

    std::vector<std::pair<size_t, PID>> tasks;
    tasks.reserve(idx_true_qg.size());
    for (const auto& kv : idx_true_qg) tasks.emplace_back(kv.first);

    dists_out.reserve(tasks.size());

    const size_t kBatch = fastscan::kBatchSize;
    const size_t bytes_per_batch = BatchDataMap<float>::data_bytes(padded_dim_);
    const size_t bytes_per_vec_ex = ExDataMap<float>::data_bytes(padded_dim_, ex_bits_);

#ifdef _OPENMP
#pragma omp parallel if(enable_parallel)
#endif
    {
        std::vector<std::pair<std::pair<size_t, PID>, std::vector<float>>> local_results;
        local_results.reserve(64);

#ifdef _OPENMP
#pragma omp for schedule(dynamic)
#endif
        for (int ti = 0; ti < static_cast<int>(tasks.size()); ++ti) {
            const auto& key = tasks[ti];
            const size_t qi = key.first;
            const PID g = key.second;

            auto it_ids = idx_true_qg.find(key);
            if (it_ids == idx_true_qg.end()) continue;

            const auto& ids = it_ids->second;
            if (qi >= Nq || static_cast<size_t>(g) >= num_cluster_ || ids.empty()) {
                local_results.emplace_back(key, std::vector<float>{});
                continue;
            }

            const auto& cl = cluster_lst_[g];
            const size_t Ng = cl.num();
            const float* qrot = rotated_queries.data() + qi * padded_dim_;

            float g_add_norm = std::sqrt(euclidean_sqr(qrot, initer_->centroid(g), padded_dim_));
            SplitBatchQuery<float> q_obj(qrot, padded_dim_, ex_bits_, metric_type_, use_hacc);
            q_obj.set_g_add(g_add_norm);

            const auto& id2pos = id2pos_for_cluster(g);

            std::vector<float> out(ids.size(), std::numeric_limits<float>::quiet_NaN());

            struct Hit {
                size_t bid;
                size_t out_idx;
                size_t i_in_batch;
            };

            std::vector<Hit> hits;
            hits.reserve(ids.size());

            for (size_t t = 0; t < ids.size(); ++t) {
                auto itp = id2pos.find(ids[t]);
                if (itp == id2pos.end()) continue;
                const size_t pos = itp->second;
                hits.push_back(Hit{pos / kBatch, t, pos % kBatch});
            }

            if (!hits.empty()) {
                std::sort(hits.begin(), hits.end(),
                          [](const Hit& a, const Hit& b) { return a.bid < b.bid; });

                size_t cur = 0;
                while (cur < hits.size()) {
                    const size_t bid = hits[cur].bid;
                    const size_t batch_start = bid * kBatch;
                    if (batch_start >= Ng) {
                        while (cur < hits.size() && hits[cur].bid == bid) ++cur;
                        continue;
                    }

                    const char* batch_data = cl.batch_data() + bytes_per_batch * bid;
                    const char* ex_data_base =
                        (ex_bits_ > 0) ? (cl.ex_data() + bytes_per_vec_ex * batch_start) : nullptr;

                    std::array<float, fastscan::kBatchSize> est_distance;
                    std::array<float, fastscan::kBatchSize> low_distance;
                    std::array<float, fastscan::kBatchSize> ip_x0_qr;

                    split_batch_estdist(
                        batch_data, q_obj, padded_dim_,
                        est_distance.data(), low_distance.data(), ip_x0_qr.data(),
                        use_hacc
                    );

                    while (cur < hits.size() && hits[cur].bid == bid) {
                        const size_t out_idx    = hits[cur].out_idx;
                        const size_t i_in_batch = hits[cur].i_in_batch;

                        float dist2;
                        if (ex_bits_ == 0) {
                            dist2 = est_distance[i_in_batch];
                        } else {
                            const char* ex_ptr = ex_data_base + bytes_per_vec_ex * i_in_batch;

                            dist2 = split_distance_boosting(
                                ex_ptr, ip_func_, q_obj, padded_dim_, ex_bits_,
                                ip_x0_qr[i_in_batch]
                            );

#if RABITQ_SAFE_DEGEN_FALLBACK
                            ConstExDataMap<float> ex_map(ex_ptr, padded_dim_, ex_bits_);
                            const bool degenerate =
                                (ex_map.f_add_ex() == 0.0f) && (ex_map.f_rescale_ex() == 0.0f);

                            if (degenerate || !std::isfinite(dist2) || !(dist2 > 0.f)) {
                                const float fb = est_distance[i_in_batch];
                                dist2 = fb;
                            }
#endif
                        }

                        if (!(dist2 > 0.f) || !std::isfinite(dist2)) {
                            const float fb = est_distance[i_in_batch];
                            dist2 = fb;
                        }

                        out[out_idx] = dist2;
                        ++cur;
                    }
                }
            }
            // ----------------------------------------------------------------------

            local_results.emplace_back(key, std::move(out));
        } // omp for

#ifdef _OPENMP
#pragma omp critical(rabitq_ivf_merge_results)
#endif
        {
            for (auto & kv : local_results) {
                dists_out.emplace(kv.first, std::move(kv.second));
            }
        }
    } // omp parallel
}

}

