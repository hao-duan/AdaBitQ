#pragma once

#include <immintrin.h>
#include <omp.h>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <iostream>
#include <vector>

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

namespace rabitqlib::ivf_dynamic_bit {
using rabitqlib::ivf::Cluster;
using rabitqlib::ivf::Initializer;
using rabitqlib::ivf::FlatInitializer;
using rabitqlib::ivf::HNSWInitializer;

using ExIpFunc = float (*)(const float*, const uint8_t*, size_t);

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
    std::vector<size_t> cluster_ex_bits_;  // length = num_cluster_, each in [1..9]
    RotatorType type_;                   // type of rotator
    Rotator<float>* rotator_ = nullptr;  // Data Rotator
    std::vector<Cluster> cluster_lst_;   // List of clusters in ivf
    MetricType metric_type_ = rabitqlib::METRIC_L2;  // metric type
    float (*ip_func_)(const float*, const uint8_t*, size_t) = nullptr;
    std::vector<size_t>  cluster_ex_stride_bytes_;  // size = num_cluster_
    std::vector<ExIpFunc> cluster_ip_funcs_;        // size = num_cluster_

    void quantize_cluster(
        Cluster&,
        const std::vector<PID>&,
        const float*,
        const float*,
        float*,
        size_t,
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

    [[nodiscard]] size_t ex_data_bytes(const std::vector<size_t>& cluster_sizes) const {
        unsigned long long total_bytes_ull = 0ULL;

        #pragma omp parallel for reduction(+:total_bytes_ull) schedule(static)
        for (std::int64_t i = 0; i < static_cast<std::int64_t>(num_cluster_); ++i) {
            const size_t n   = static_cast<size_t>(cluster_sizes[i]);
            const size_t ex_bits_i = static_cast<size_t>(cluster_ex_bits_[i]) ;

            const size_t step_per_cluster =
                ExDataMap<float>::data_bytes(padded_dim_, ex_bits_i) * n;
            total_bytes_ull += static_cast<unsigned long long>(step_per_cluster);
        }
        return static_cast<size_t>(total_bytes_ull);
    }

    void allocate_memory(const std::vector<size_t>&);

    void init_clusters(const std::vector<size_t>&);

    void free_memory() {
        ::delete initer_;
        std::free(batch_data_);
        std::free(ex_data_);
        std::free(ids_);
    }
    void search_cluster(
        const Cluster& cur_cluster,
        const SplitBatchQuery_wo_ex_bits<float>& q_obj,
        buffer::SearchBuffer<float>& knns,
        bool use_hacc,
        size_t ex_bits_sc,
        ExIpFunc ip_func_sc,
        size_t ex_stride_sc
    ) const;

    void scan_one_batch(
        const char* batch_data,
        const char* ex_data,
        const PID* ids,
        const SplitBatchQuery_wo_ex_bits<float>& q_obj,
        buffer::SearchBuffer<float>& knns,
        size_t num_points,
        bool use_hacc,
        size_t ex_bits_sob,
        ExIpFunc ip_func_sob,
        size_t ex_stride_sob
    ) const;

   public:
    explicit IVF() {}
    explicit IVF(
        size_t,
        size_t,
        size_t,
        std::vector<size_t>& ,
        MetricType metric_type = rabitqlib::METRIC_L2,
        RotatorType type = RotatorType::FhtKacRotator
    );

    ~IVF();

    void construct(const float*, const float*, const PID*, bool);

    void save(const char*) const;

    void load(const char*);

    void search(const float*, size_t, size_t, PID*, bool) const;

    [[nodiscard]] size_t padded_dim() const { return this->padded_dim_; }

    [[nodiscard]] size_t num_clusters() const { return this->num_cluster_; }
};

inline IVF::IVF(
    size_t n,
    size_t dim,
    size_t cluster_num,
    std::vector<size_t>& cluster_ex_bits_vector,
    MetricType metric_type,
    RotatorType type
)
    : num_(n)
    , dim_(dim)
    , padded_dim_(dim)
    , num_cluster_(cluster_num)
//    , ex_bits_(bits - 1)
    , cluster_ex_bits_(cluster_ex_bits_vector)
    , type_(type)
    , metric_type_(metric_type) {
    for (size_t i = 0; i < num_cluster_; ++i) {
        if (cluster_ex_bits_[i] < 0 || cluster_ex_bits_[i] > 8) {
            std::cerr << "Invalid ex_bits for cluster " << i
                      << ", expected in [1..8], got " << cluster_ex_bits_[i] << '\n';
            std::cerr.flush();
            exit(1);
        }
    }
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
        if (cid > num_cluster_) {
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

    /* Quantize each cluster */
#pragma omp parallel for schedule(dynamic)
    for (size_t i = 0; i < num_cluster_; ++i) {
        const float* cur_centroid = centroids + (i * dim_);
        float* cur_rotated_c = &rotated_centroids[i * padded_dim_];
        Cluster& cp = cluster_lst_[i];
//        quantize_cluster(cp, id_lists[i], data, cur_centroid, cur_rotated_c, config);

        const size_t ex_bits_i = static_cast<size_t>(cluster_ex_bits_[i]);
        quant::RabitqConfig cfg_i;
        if (faster) {
            cfg_i = quant::faster_config(padded_dim_, ex_bits_i + 1);
        }
//        quantize_cluster(cp, id_lists[i], data, cur_centroid, cur_rotated_c, config)
        quantize_cluster(cp, id_lists[i], data, cur_centroid, cur_rotated_c, ex_bits_i, cfg_i);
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
    const size_t total_ex_bytes = ex_data_bytes(cluster_sizes);

    if (total_ex_bytes > 0) {
        this->ex_data_ = memory::align_allocate<64, char, true>(total_ex_bytes);
    }
    this->ids_ = memory::align_allocate<64, PID, true>(ids_bytes());

    this->ip_func_ = nullptr;
}

/**
 * @brief intialize the cluster list: finding idx for all data
 */
inline void IVF::init_clusters(const std::vector<size_t>& cluster_sizes) {
    this->cluster_lst_.reserve(num_cluster_);
    cluster_ex_stride_bytes_.resize(num_cluster_);
    cluster_ip_funcs_.resize(num_cluster_);

    size_t added_vectors = 0;
    size_t added_batches = 0;
    size_t ex_offset = 0;
    for (size_t i = 0; i < num_cluster_; ++i) {
        // find data location for current cluster
        size_t num = cluster_sizes[i];
        size_t num_batches = div_round_up(num, fastscan::kBatchSize);

        char* current_batch_data =
            batch_data_ + (BatchDataMap<float>::data_bytes(padded_dim_) * added_batches);

//        char* current_ex_data = ex_data_ + (added_vectors * ExDataMap<float>::data_bytes(padded_dim_, ex_bits_));
        char* current_ex_data = ex_data_ + ex_offset;

        const size_t ex_bits_i = cluster_ex_bits_[i];

        const size_t ex_stride_i = ExDataMap<float>::data_bytes(padded_dim_, ex_bits_i);
        cluster_ex_stride_bytes_[i] = ex_stride_i;

        const size_t mapped_bits = (ex_bits_i == 0) ? 1 : ex_bits_i;
        cluster_ip_funcs_[i] = select_excode_ipfunc(mapped_bits);

        const size_t step_per_cluster = ExDataMap<float>::data_bytes(padded_dim_, ex_bits_i) * num;
        ex_offset += step_per_cluster;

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
    size_t ex_bits,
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
            ex_bits,
            batch_data,
            ex_data,
            metric_type_,
            config
        );

        batch_data += BatchDataMap<float>::data_bytes(padded_dim_);
        ex_data += ExDataMap<float>::data_bytes(padded_dim_, ex_bits) * n;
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

    output.write(reinterpret_cast<const char*>(cluster_ex_bits_.data()), static_cast<long>(sizeof(size_t) * num_cluster_));

    /* Save rotator */
    this->rotator_->save(output);

    /* Save data */
    this->initer_->save(output, filename);
    output.write(
        reinterpret_cast<const char*>(batch_data_),
        static_cast<long>(batch_data_bytes(cluster_sizes))
    );

    const size_t total_ex_bytes = ex_data_bytes(cluster_sizes);
    output.write(reinterpret_cast<const char*>(ex_data_), static_cast<long>(total_ex_bytes));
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

    cluster_ex_bits_.resize(num_cluster_);
    input.read(reinterpret_cast<char*>(cluster_ex_bits_.data()), static_cast<long>(sizeof(size_t) * num_cluster_));

    /* Load rotator */
    this->rotator_->load(input);

    /* Load data */
    free_memory();

    allocate_memory(cluster_sizes);

    this->initer_->load(input, filename);
    input.read(batch_data_, static_cast<long>(batch_data_bytes(cluster_sizes)));

//    input.read(ex_data_, static_cast<long>(ex_data_bytes()));
    const size_t total_ex_bytes = ex_data_bytes(cluster_sizes);
    input.read(ex_data_, static_cast<long>(total_ex_bytes));
    input.read(reinterpret_cast<char*>(ids_), static_cast<long>(ids_bytes()));

    /* Init each cluster */
    init_clusters(cluster_sizes);

    input.close();
    std::cout << "Index loaded\n";
}

inline void IVF::search(
    const float* __restrict__ query,
    size_t k,
    size_t nprobe,
    PID* __restrict__ results,
    bool use_hacc = true
) const {
    nprobe = std::min(nprobe, num_cluster_);  // corner case
    std::vector<float> rotated_query(padded_dim_);
    this->rotator_->rotate(query, rotated_query.data());

    // use initer to get closest nprobe centroids
    std::vector<AnnCandidate<float>> centroid_dist(nprobe);
    this->initer_->centroids_distances(rotated_query.data(), nprobe, centroid_dist);

    buffer::SearchBuffer knns(k);


    SplitBatchQuery_wo_ex_bits<float> q_obj(
        rotated_query.data(), padded_dim_, metric_type_, use_hacc
    );

    for (size_t i = 0; i < nprobe; ++i) {
        PID cid = centroid_dist[i].id;
        float dist = centroid_dist[i].distance;
        const Cluster& cur_cluster = cluster_lst_[cid];
        const size_t ex_bits_i = cluster_ex_bits_[cid];

        q_obj.set_ex_bits(ex_bits_i);

        if (metric_type_ == METRIC_L2) {
            q_obj.set_g_add(dist);
        } else if (metric_type_ == METRIC_IP) {
            auto g_add_ip = dot_product<float>(
                rotated_query.data(), initer_->centroid(cid), padded_dim_
            );
            q_obj.set_g_add(dist, g_add_ip);
        } else {
            // unsupported
            std::cerr << "Invalid quantize metric type, only support L2 and IP metric\n "
                      << std::flush;
            return;
        }
        // q_obj.set_g_add(dist);

        const ExIpFunc ip_func_sc = cluster_ip_funcs_[cid];
        const size_t ex_stride_sc = cluster_ex_stride_bytes_[cid];

//        search_cluster(cur_cluster, q_obj, knns, use_hacc);
        search_cluster(cur_cluster, q_obj, knns, use_hacc, ex_bits_i, ip_func_sc, ex_stride_sc);
    }

    knns.copy_results(results);
}

inline void IVF::search_cluster(
    const Cluster& cur_cluster,
    const SplitBatchQuery_wo_ex_bits<float>& q_obj,
    buffer::SearchBuffer<float>& knns,
    bool use_hacc,
    size_t ex_bits_sc,
    ExIpFunc ip_func_sc,
    size_t ex_stride_sc
) const {
    size_t iter = cur_cluster.num() / fastscan::kBatchSize;
    size_t remain = cur_cluster.num() - (iter * fastscan::kBatchSize);

    const char* batch_data = cur_cluster.batch_data();
    const char* ex_data = cur_cluster.ex_data();
    const PID* ids = cur_cluster.ids();

    /* Compute distances block by block */
    for (size_t i = 0; i < iter; ++i) {
        scan_one_batch(batch_data, ex_data, ids, q_obj, knns, fastscan::kBatchSize, use_hacc, ex_bits_sc, ip_func_sc, ex_stride_sc);

        batch_data += BatchDataMap<float>::data_bytes(padded_dim_);
//        ex_data += ExDataMap<float>::data_bytes(padded_dim_, ex_bits_sc) * fastscan::kBatchSize;
        ex_data += ex_stride_sc * fastscan::kBatchSize;
        ids += fastscan::kBatchSize;
    }

    if (remain > 0) {
        // scan the last block
        scan_one_batch(batch_data, ex_data, ids, q_obj, knns, remain, use_hacc, ex_bits_sc, ip_func_sc, ex_stride_sc);
    }
}

inline void IVF::scan_one_batch(
    const char* batch_data,
    const char* ex_data,
    const PID* ids,
    const SplitBatchQuery_wo_ex_bits<float>& q_obj,
    buffer::SearchBuffer<float>& knns,
    size_t num_points,
    bool use_hacc,
    size_t ex_bits_sob,
    ExIpFunc ip_func_sob,
    size_t ex_stride_sob
) const {
    std::array<float, fastscan::kBatchSize> est_distance;  // estimated distance
    std::array<float, fastscan::kBatchSize> low_distance;  // lower distance
    std::array<float, fastscan::kBatchSize> ip_x0_qr;      // inner product of the 1st bit

    split_batch_estdist_wo_ex_bits(
        batch_data,
        q_obj,
        padded_dim_,
        est_distance.data(),
        low_distance.data(),
        ip_x0_qr.data(),
        use_hacc
    );

    float distk = knns.top_dist();

    if (ex_bits_sob == 0) {
        for (size_t i = 0; i < num_points; ++i) {
            PID id = ids[i];
            float ex_dist = est_distance[i];
            knns.insert(id, ex_dist);
            distk = knns.top_dist();
        }
        return;
    }

//    ExIpFunc ip_func_local = select_excode_ipfunc(ex_bits_sob);

    // incremental distance computation - V2
    for (size_t i = 0; i < num_points; ++i) {
        float lower_dist = low_distance[i];
        if (lower_dist < distk) {
            PID id = ids[i];
            ConstExDataMap<float> cur_ex(ex_data, padded_dim_, ex_bits_sob);
            float ex_dist = split_distance_boosting(
                ex_data, ip_func_sob, q_obj, padded_dim_, ex_bits_sob, ip_x0_qr[i]
            );
            knns.insert(id, ex_dist);
            distk = knns.top_dist();
        }
        ex_data += ex_stride_sob;
    }
}
}