import os
import subprocess
import struct
from typing import Any, Dict, Tuple, Iterable, Optional, List, Union, Literal
import numpy as np
import pandas as pd
import cupy as cp
import cupyx.scipy.sparse as cpx_sp
from scipy.sparse import csr_matrix
import time
from tqdm import tqdm
import json
import shutil
import math

from get_data_for_bit_allocation import (topnprobe_by_centers, build_p_probe, group_indices_by_cluster,
                                                compute_true_dists_with_ids_for_probed, compute_dist_errors_by_bit,
                                                save_idx_true_qg_npz, load_quant_dists_qg, get_stats, save_cluster_counts)
from get_fitting_curve_formula import *
from bit_allocation import *
from finetune_tools_for_updation import *
from utils_python.data_rw import read_fvecs, read_ivecs, save_fvecs, save_ivecs

def _round_bit_to_int(bit_val):
    return int(math.floor(float(bit_val) + 0.5))

def record_best_b_nprobe(best_b_nprobe_dict, target_recall, version, best_b, nprobe):
    target_recall_key = str(target_recall)
    version_key = str(version)
    best_b_key = str(_round_bit_to_int(best_b))

    if target_recall_key not in best_b_nprobe_dict:
        best_b_nprobe_dict[target_recall_key] = {}

    if version_key not in best_b_nprobe_dict[target_recall_key]:
        best_b_nprobe_dict[target_recall_key][version_key] = {}

    best_b_nprobe_dict[target_recall_key][version_key][best_b_key] = int(nprobe)

if __name__ == "__main__":
    dataset_name = 'msong'
    cluster_num = 4096

    root_dataset_dir = './data/{}'.format(dataset_name)

    mode = 'bd_change'
    bit_allocation_target = 'CR_improvement_best'

    metric = "euclidean"
    all_nprobes = [10, 15, 20, 30, 40, 60, 80, 100, 150, 200, 300, 400, 500, 600, 800, 1000, 1200, 1400, 1600, 1800, 2200]
    topK = 128
    q_batch = 1024

    bits = [1, 2, 3, 4, 5, 6, 7, 8, 9]

    target_recall = 0.9

    alpha_T = 1.0
    lambda_penalty = 0.0

    query_path = os.path.join(root_dataset_dir, '{}_query.fvecs'.format(dataset_name))

    best_b_path = os.path.join(root_dataset_dir, '{}_{}_best_b_{}.json'.format(dataset_name, cluster_num, mode))
    best_alpha_B_path = os.path.join(root_dataset_dir, '{}_{}_best_alpha_B_{}.json'.format(dataset_name, cluster_num, mode))
    best_group_k_path = os.path.join(root_dataset_dir, '{}_{}_best_group_k_{}.json'.format(dataset_name, cluster_num, mode))

    alpha_B_lis = [0.833, 0.909]
    group_k_lis = [16, 64]

    updation_time_path = os.path.join(root_dataset_dir, 'updation_time_data_{}.json'.format(mode))
    allocated_total_bits_record_path = os.path.join(root_dataset_dir, "allocated_total_bits_{}.json".format(mode))
    best_b_nprobe_path = os.path.join(root_dataset_dir, 'best_b_nprobe_{}.json'.format(mode))

    if os.path.exists(updation_time_path):
        with open(updation_time_path, "r", encoding="utf-8") as f:
            updation_time_data = json.load(f)
    else:
        updation_time_data = {}

    target_recall_key = str(target_recall)
    if target_recall_key not in updation_time_data or not isinstance(updation_time_data[target_recall_key], dict):
        updation_time_data[target_recall_key] = {}

    if os.path.exists(allocated_total_bits_record_path):
        with open(allocated_total_bits_record_path, "r", encoding="utf-8") as f:
            records = json.load(f)
            bits_total_dict = {
                (r["bit_allocation_target"], r["target_recall"], r["version"], r["JS_E"], r["alpha_B"], r["group_k"]):r["bit_total"]
                for r in records}
    else:
        bits_total_dict = {}

    if os.path.exists(best_b_nprobe_path):
        with open(best_b_nprobe_path, "r", encoding="utf-8") as f:
            best_b_nprobe_dict = json.load(f)
    else:
        best_b_nprobe_dict = {}

    init_probe_query_record_path = os.path.join(root_dataset_dir, 'probe_query_record_{}.csv'.format(mode))
    init_cluster_DCC_by_bit_dir_path = os.path.join(root_dataset_dir, '{}_clusters_DCC_by_bit_{}'.format(dataset_name, mode))
    init_risk_mat_path = os.path.join(root_dataset_dir, '{}_{}_risk_mat_{}.npz'.format(dataset_name, cluster_num, mode))

    for cur_updated_version in tqdm(range(1,7), total = len(range(1, 7))):
        with open(best_b_path, "r", encoding="utf-8") as f:
            b_config_data = json.load(f)

        with open(best_alpha_B_path, "r", encoding="utf-8") as f:
            alpha_B_config_data = json.load(f)

        if cur_updated_version == 1:
            last_best_b = b_config_data[str(target_recall)]['init']
            last_best_alpha_B = alpha_B_config_data[str(target_recall)][bit_allocation_target]['init']

            last_probe_query_record_path = os.path.join(root_dataset_dir, 'probe_query_record_{}.csv'.format(mode))
            last_cluster_DCC_by_bit_dir_path = os.path.join(root_dataset_dir,
                                                            '{}_clusters_DCC_by_bit_{}'.format(dataset_name, mode))

            last_risk_mat_path = os.path.join(root_dataset_dir, '{}_{}_risk_mat_{}.npz'.format(dataset_name, cluster_num, mode))
            last_risk_mat_sorted_path = os.path.join(root_dataset_dir,
                                        '{}_{}_{}_risk_mat_sorted_{}.npz'.format(dataset_name, cluster_num, target_recall, mode))
            last_time_mat_path = os.path.join(root_dataset_dir,
                                              '{}_{}_{}_time_mat_{}.npz'.format(dataset_name, cluster_num, target_recall, mode))
            last_time_mat_sorted_path = os.path.join(root_dataset_dir,
                                        '{}_{}_{}_time_mat_sorted_{}.npz'.format(dataset_name, cluster_num, target_recall, mode))

        else:
            last_best_b = b_config_data[str(target_recall)][f'{mode}_V{cur_updated_version - 1}']
            last_best_alpha_B = alpha_B_config_data[str(target_recall)][bit_allocation_target][f'{mode}_V{cur_updated_version - 1}']

            last_probe_query_record_path = os.path.join(root_dataset_dir, 'probe_query_record_{}_V{}.csv'.format(mode, cur_updated_version - 1))
            last_cluster_DCC_by_bit_dir_path = os.path.join(root_dataset_dir,
                                                '{}_clusters_DCC_by_bit_{}_V{}'.format(dataset_name, mode, cur_updated_version - 1))

            last_risk_mat_path = os.path.join(root_dataset_dir,
                                    '{}_{}_risk_mat_{}_V{}.npz'.format(dataset_name, cluster_num, mode, cur_updated_version - 1))
            last_risk_mat_sorted_path = os.path.join(root_dataset_dir,
                                    '{}_{}_{}_risk_mat_sorted_{}_V{}.npz'.format(dataset_name, cluster_num, target_recall,
                                                                                                  mode, cur_updated_version - 1))
            last_time_mat_path = os.path.join(root_dataset_dir,
                                    '{}_{}_{}_time_mat_{}_V{}.npz'.format(dataset_name, cluster_num, target_recall,
                                                                                                  mode, cur_updated_version - 1))
            last_time_mat_sorted_path = os.path.join(root_dataset_dir,
                                    '{}_{}_{}_time_mat_sorted_{}_V{}.npz'.format(dataset_name, cluster_num, target_recall,
                                                                                                  mode, cur_updated_version - 1))

        base_path = os.path.join(root_dataset_dir, '{}_base_{}_V{}.fvecs'.format(dataset_name, mode, cur_updated_version))
        centroids_path = os.path.join(root_dataset_dir, '{}_centroids_{}_{}_V{}.fvecs'.format(dataset_name, cluster_num, mode, cur_updated_version))
        clusterids_path = os.path.join(root_dataset_dir, '{}_clusterids_{}_{}_V{}.ivecs'.format(dataset_name, cluster_num, mode, cur_updated_version))
        groundtruth_path = os.path.join(root_dataset_dir, '{}_groundtruth_{}_V{}.ivecs'.format(dataset_name, mode, cur_updated_version))

        idx_true_qg_path = os.path.join(root_dataset_dir, '{}_idx_true_qg_{}_V{}.npz'.format(dataset_name, mode, cur_updated_version))
        quantization_dists_qg_dir_path = os.path.join(root_dataset_dir, '{}_quantization_dists_qg_{}_V{}'.format(dataset_name, mode,cur_updated_version))

        probe_query_record_path = os.path.join(root_dataset_dir, 'probe_query_record_{}_V{}.csv'.format(mode, cur_updated_version))
        cluster_DCC_by_bit_dir_path = os.path.join(root_dataset_dir, '{}_clusters_DCC_by_bit_{}_V{}'.format(dataset_name, mode, cur_updated_version))

        curve_formula_dir_path = os.path.join(root_dataset_dir, '{}_curve_formula_by_bit_{}_V{}'.format(dataset_name, mode, cur_updated_version))

        risk_mat_txt_path = os.path.join(root_dataset_dir, '{}_{}_{}_risk_mat_{}_V{}.txt'.format(dataset_name, cluster_num, target_recall, mode, cur_updated_version))
        risk_mat_path = os.path.join(root_dataset_dir, '{}_{}_risk_mat_{}_V{}.npz'.format(dataset_name, cluster_num, mode, cur_updated_version))
        risk_mat_sorted_path = os.path.join(root_dataset_dir, '{}_{}_{}_risk_mat_sorted_{}_V{}.npz'.format(dataset_name, cluster_num, target_recall, mode, cur_updated_version))
        risk_mat_sorted_txt_path = os.path.join(root_dataset_dir,
                                            '{}_{}_{}_risk_mat_sorted_{}_V{}.txt'.format(dataset_name, cluster_num, target_recall, mode, cur_updated_version))
        risk_mat_anchor_txt_path = os.path.join(root_dataset_dir,
                                            '{}_{}_{}_risk_mat_anchor_{}_V{}.txt'.format(dataset_name, cluster_num, target_recall, mode, cur_updated_version))

        time_mat_path = os.path.join(root_dataset_dir, '{}_{}_{}_time_mat_{}_V{}.npz'.format(dataset_name, cluster_num, target_recall, mode, cur_updated_version))
        time_mat_sorted_path = os.path.join(root_dataset_dir,
                                     '{}_{}_{}_time_mat_sorted_{}_V{}.npz'.format(dataset_name, cluster_num, target_recall, mode, cur_updated_version))

        verify_query_record_path = os.path.join(root_dataset_dir, "verify_query_record_{}_V{}.csv".format(mode, cur_updated_version))

        os.makedirs(quantization_dists_qg_dir_path, exist_ok=True)
        os.makedirs(cluster_DCC_by_bit_dir_path, exist_ok=True)

        X_db = read_fvecs(base_path, None)
        C = read_fvecs(centroids_path, None)
        cluster_ids = read_ivecs(clusterids_path)
        cluster_ids = np.asarray(cluster_ids).reshape(-1)
        Q = read_fvecs(query_path, None)
        Nb, Nq, Nc = X_db.shape[0], Q.shape[0], C.shape[0]

        print(f'Current dataset size: {Nb}')

        temp_time_data = {}

        t1 = time.time()
        print('---------- Recompute basic metadata ----------')
        find_nprobe_query_record_path = f"./data/{dataset_name}/find_nprobe_verify_query_record_{mode}_V{cur_updated_version}.csv"

        if not os.path.exists(find_nprobe_query_record_path):
            print('----- Get DC_nprobe and probe_query_nprobes -----')
            index_path = f"./data/{dataset_name}/ivf_{cluster_num}_8_{mode}_V{cur_updated_version}.index"
            if not os.path.exists(index_path):
                cmd = ["./bin/ivf_rabitq_indexing", base_path, centroids_path,
                       clusterids_path, str(8), index_path]
                subprocess.run(cmd, check=True)

            cmd = ["./bin/ivf_rabitq_querying_find_nprobe",
                   index_path,
                   query_path,
                   groundtruth_path,
                   find_nprobe_query_record_path,
                   "bit_8", "0.99", "2"]
            subprocess.run(cmd, check=True)

        df = pd.read_csv(find_nprobe_query_record_path)
        best_nprobe = df.loc[0, "nprobe"]

        for idx, val in enumerate(all_nprobes):
            if val >= best_nprobe:
                DC_nprobe = val
                probe_query_nprobes = all_nprobes[:idx + 1]
                break
        else:
            DC_nprobe = all_nprobes[-1]
            probe_query_nprobes = all_nprobes

        print('----- Compute and sort distances between query vectors and centroids -----')
        topn_idx, _ = topnprobe_by_centers(Q, C, DC_nprobe, metric)

        print('----- Compute p_probe -----')
        p_probe_csr = build_p_probe(topn_idx, Nc=Nc, Nq=Nq)

        print('----- Compute true_dists_qg -----')
        groups, cluster_counts = group_indices_by_cluster(cluster_ids, Nc)
        true_dists_qg, idx_true_qg = compute_true_dists_with_ids_for_probed(Q, X_db, groups, topn_idx, topK=topK, q_batch=q_batch)
        save_idx_true_qg_npz(idx_true_qg_path, idx_true_qg)

        print(f'----------------Recompute the distance-error and distance-time vectors under last_best_b after QD or BD changes----------------')
        index_path = f"./data/{dataset_name}/ivf_{cluster_num}_{str(last_best_b)}_{mode}_V{cur_updated_version}.index"
        if not os.path.exists(index_path):
            cmd = ["./bin/ivf_rabitq_indexing",
                   base_path,
                   centroids_path,
                   clusterids_path,
                   str(last_best_b),
                   index_path]
            subprocess.run(cmd, check=True)

        print(f'-----Recompute the distance-error vector under last_best_b and DC_nprobe-----')
        quantization_dist_cmd = ["./bin/ivf_rabitq_calculate_quantization_dist",
                                 query_path,
                                 idx_true_qg_path,
                                 f"./data/{dataset_name}/ivf_{cluster_num}_{{bit}}_{mode}_V{cur_updated_version}.index",
                                 quantization_dists_qg_dir_path,
                                 "[" + str(last_best_b) + "]"
                                 ]
        subprocess.run(quantization_dist_cmd, check=True)

        print('-----Rerun probe queries under last_best_b and probe_query_nprobes, then compute the distance-time vector-----')
        probe_query_nprobes_str = '[' + ', '.join(str(x) for x in probe_query_nprobes) + ']'

        cmd = ["./bin/ivf_rabitq_querying_probe",
               "./data/{}/ivf_{}_(bit)_{}_V{}.index".format(dataset_name, cluster_num, mode, cur_updated_version),
               query_path,
               groundtruth_path,
               probe_query_record_path,
               cluster_DCC_by_bit_dir_path + "/DCC",
               probe_query_nprobes_str,
               "[" + str(last_best_b) + "]",
               "true"]
        subprocess.run(cmd, check=True)
        t2 = time.time()

        build_and_save_models(
            probe_csv_path=probe_query_record_path,
            dcc_dir=cluster_DCC_by_bit_dir_path,
            out_dir=curve_formula_dir_path,
            allowed_bits=[last_best_b],
            use_sklearn=True
        )

        RCB = RecallCurveBank(curve_formula_dir_path, use_pchip=True, extrapolation="linear")

        last_best_b_int = _round_bit_to_int(last_best_b)
        last_best_b_nprobe = int(RCB.estimate_nprobe(last_best_b_int,
                                                     np.array([target_recall], dtype=float))[0])

        bits_used = [last_best_b]
        dct_vec = np.zeros((len(bits_used),), dtype=float)  # (num_bits_used,)
        dcc_vec = np.zeros((len(bits_used), Nc), dtype=float)  # (num_bits_used, Nc)

        for i, b in enumerate(bits_used):
            dct_vec[i] = RCB.estimate_dct(b, np.array([target_recall], dtype=float))[0]
            dcc_all = RCB.estimate_dcc_many(b, np.array([target_recall], dtype=float), range(Nc))
            dcc_vec[i, :] = dcc_all[:, 0] if dcc_all.ndim == 2 else np.asarray(dcc_all).ravel()


        quantization_dists_qg_by_bit_at_b = load_quant_dists_qg(quantization_dists_qg_dir_path)
        dist_errors_by_bit_at_b = compute_dist_errors_by_bit(true_dists_qg, quantization_dists_qg_by_bit_at_b)
        D_vec_at_b = build_D_tilde(dist_errors_by_bit_at_b, p_probe_csr, [last_best_b])

        print('----- Resort D_vec_at_b and reorder T_vec_at_b accordingly -----')
        order = np.argsort(-D_vec_at_b, kind='mergesort')

        D_vec_at_b_sorted = D_vec_at_b[:, order]

        print('----- Load the previous distance-error and distance-time matrices -----')
        idx = bits.index(last_best_b)

        last_D_sorted_npz = np.load(last_risk_mat_sorted_path)
        last_D_sorted_matrix = last_D_sorted_npz['D']

        last_D_vec_at_b = last_D_sorted_matrix[idx].ravel()

        print('---------------- Decide whether to update from old and new distance-error and distance-time vectors under last_best_b ----------------')
        need_update, stats = gate_update(D_vec_at_b_sorted, last_D_vec_at_b, theta_JS=0.01)
        JS_E = stats['JS_E']
        print("need_update:", need_update)
        print(stats)
        t3 = time.time()

        # If an update is needed, run the incremental fine-tuning pipeline below.
        if need_update:
            if last_best_b <= 2:
                offsets = [0, 2, 4]
            elif 3 <= last_best_b <= 4:
                offsets = [-1, 0, 2]
            elif last_best_b == 5:
                offsets = [-2, 0, 3]
            elif 6 <= last_best_b <= 7:
                offsets = [-2, 0, 2]
            elif 8 <= last_best_b <= 9:
                offsets = [-4, -2, 0]

            anchor_bits = pick_anchor_bits_new(last_best_b, offsets)
            temp_anchor_bits = [b for b in anchor_bits if b != last_best_b]

            # Collect new data for temp_anchor_bits.
            temp_anchor_bits_str = '[' + ', '.join(str(x) for x in temp_anchor_bits) + ']'
            for bit in temp_anchor_bits:
                index_path = f"./data/{dataset_name}/ivf_{cluster_num}_{str(bit)}_{mode}_V{cur_updated_version}.index"
                if not os.path.exists(index_path):
                    cmd = ["./bin/ivf_rabitq_indexing",
                           base_path,
                           centroids_path,
                           clusterids_path,
                           str(bit),
                           index_path]
                    subprocess.run(cmd, check=True)

            print(f'----- Recompute distance-error vectors under temp_anchor_bits and DC_nprobe -----')
            quantization_dist_cmd = ["./bin/ivf_rabitq_calculate_quantization_dist",
                                     query_path,
                                     idx_true_qg_path,
                                     f"./data/{dataset_name}/ivf_{cluster_num}_{{bit}}_{mode}_V{cur_updated_version}.index",
                                     quantization_dists_qg_dir_path,
                                     temp_anchor_bits_str
                                     ]
            subprocess.run(quantization_dist_cmd, check=True)

            quantization_dists_qg_by_bit_anchor = load_quant_dists_qg(quantization_dists_qg_dir_path)
            dist_errors_by_bit_anchor = compute_dist_errors_by_bit(true_dists_qg, quantization_dists_qg_by_bit_anchor)
            print(dist_errors_by_bit_anchor.keys())
            if last_best_b not in dist_errors_by_bit_anchor.keys():
                dist_errors_by_bit_anchor[last_best_b] = dist_errors_by_bit_at_b[last_best_b]

            D_anchor = build_D_tilde(dist_errors_by_bit_anchor, p_probe_csr, anchor_bits)
            print('D_anchor')
            print(D_anchor)
            save_mat_txt(D_anchor.T, bits, risk_mat_anchor_txt_path, sep=",")
            inactive_clusters = np.all(D_anchor <= 0.0, axis=0)  # (Nc,)

            print('----- Rerun probe queries under temp_anchor_bits and probe_query_nprobes, then compute distance-time vectors -----')
            cmd = ["./bin/ivf_rabitq_querying_probe",
                   "./data/{}/ivf_{}_(bit)_{}_V{}.index".format(dataset_name, cluster_num, mode, cur_updated_version),
                   query_path,
                   groundtruth_path,
                   probe_query_record_path,
                   cluster_DCC_by_bit_dir_path + "/DCC",
                   probe_query_nprobes_str,
                   temp_anchor_bits_str,
                   "true"]
            subprocess.run(cmd, check=True)

            # Use new data from the anchor bits to fine-tune old data for the other bits.
            init_D_npz = np.load(init_risk_mat_path)
            init_D = init_D_npz['D']

            # Write the fine-tuned probe data directly to disk.
            adjust_probe_data(init_probe_query_record_path, probe_query_record_path, bits, anchor_bits,
                              probe_query_record_path, ref_axis_bit=last_best_b)
            adjust_dcc_data(init_cluster_DCC_by_bit_dir_path, cluster_DCC_by_bit_dir_path, bits, anchor_bits,
                            cluster_DCC_by_bit_dir_path, ref_axis_bit=last_best_b, inactive_clusters=inactive_clusters)

            # Build the fine-tuned distance-error matrix.
            cluster_weights = load_cluster_weights_from_dcc(cluster_DCC_by_bit_dir_path, bit=last_best_b, mode="sum")
            D = calibrate_D_matrix(init_D, bits, anchor_bits, D_anchor, cluster_weights=cluster_weights)
            save_mat_txt(D.T, bits, risk_mat_txt_path, sep=",")
            save_mat_bin(D, risk_mat_path, key='D')
            t4 = time.time()

            # Continue with the previous bit-allocation pipeline.
            # If target_recall is unchanged, reuse the alpha_B that produced the best QPS at that target recall.
            # Fit curves from data across all bits.
            build_and_save_models(
                probe_csv_path=probe_query_record_path,
                dcc_dir=cluster_DCC_by_bit_dir_path,
                out_dir=curve_formula_dir_path,
                allowed_bits=bits,
                use_sklearn=True
            )

            RCB = RecallCurveBank(curve_formula_dir_path, use_pchip=True, extrapolation="linear")

            best_b, _, _, _, _ = compute_constraints_from_recall(target_recall, Nb, RCB, bits)

            lower = max(last_best_b - 2, 3)
            upper = last_best_b + 1
            best_b = min(max(best_b, lower), upper)
            best_b, best_b_nprobe, B, T, T_matrix = compute_constraints_from_recall(target_recall, Nb, RCB, bits,
                                                                                    best_b=best_b)

            record_best_b_nprobe(best_b_nprobe_dict, target_recall, f'{mode}_V{cur_updated_version}', best_b,
                                 best_b_nprobe)
            print(f'best_b: {best_b}, best_b_nprobe: {best_b_nprobe}')

            write_best_b(best_b_path, target_recall, best_b, version=f'{mode}_V{cur_updated_version}')
            save_mat_bin(T_matrix, time_mat_path, key='T')

            print('--------------------- Rerun bit allocation ---------------------')
            for alpha_B in tqdm(alpha_B_lis, total=len(alpha_B_lis)):
                for group_k in tqdm(group_k_lis, total=len(group_k_lis)):
                    print(
                        f'---------------- target_recall: {target_recall}, alpha_B: {alpha_B}, group_k: {group_k}----------------')
                    print(
                        '---------------- Group clusters with 1D k-means and compute bit-group distance-error/time matrices ----------------')
                    cluster_id_to_rank, _, cluster_ids_sorted, D_sorted, T_matrix_sorted, D_group, T_matrix_group, seg_ments, group_counts = group_by_sorted_error_and_sum(
                        D, T_matrix, bits, best_b, group_k, cluster_counts)

                    save_mat_bin(D_sorted, risk_mat_sorted_path, key='D')
                    save_mat_txt(D_sorted.T, bits, risk_mat_sorted_txt_path, sep=",")
                    save_mat_bin(T_matrix_sorted, time_mat_sorted_path, key='T')

                    new_centroids_path = os.path.join(root_dataset_dir,
                                                      '{}_centroids_{}_{}_{}_{}_{}_{}_V{}.fvecs'.format
                                                      (dataset_name, cluster_num, target_recall, group_k, alpha_B,
                                                       alpha_T, mode, cur_updated_version))
                    new_clusterids_path = os.path.join(root_dataset_dir,
                                                       '{}_clusterids_{}_{}_{}_{}_{}_{}_V{}.ivecs'.format
                                                       (dataset_name, cluster_num, target_recall, group_k, alpha_B,
                                                        alpha_T, mode, cur_updated_version))
                    print('---------------- Solve group bit allocation ----------------')
                    res = None
                    for alpha_T_try in (1.0, 1.11):
                        try:
                            res = solve_group_bit_allocation_MILP(
                                D_tilde_group=D_group,
                                T_matrix_group=T_matrix_group,
                                bits=bits,
                                group_counts=group_counts,
                                B_total=B,
                                T_total=T,
                                alpha_B=alpha_B,
                                alpha_T=alpha_T_try,
                                lambda_penalty=lambda_penalty,
                                time_limit_s=None,
                                msg=False
                            )
                            print(f'used alpha_T: {alpha_T_try}')
                            break
                        except Exception:
                            res = None

                    if res is None:
                        print("Current allocation constraints are too tight; skipping")
                        continue

                    bits_per_group = res["bits_per_group"]  # (k,)
                    bits_per_cluster = expand_group_bits_to_sorted_clusters(
                        segments=seg_ments, bits_per_group=bits_per_group, Nc=cluster_num)

                    print(
                        '---------------- Reorder centroids and cluster_ids using cluster_id_to_rank and cluster_ids_sorted ----------------')
                    centroids_vectors = read_fvecs(centroids_path, None)
                    cluster_ids = read_ivecs(clusterids_path)
                    centroids_vectors_sorted, cluster_ids_ranked = reorder_centroids_and_remap_assignments(
                        centroids_vectors, cluster_ids, cluster_ids_sorted, cluster_id_to_rank)
                    save_fvecs(centroids_vectors_sorted, new_centroids_path)
                    save_ivecs(cluster_ids_ranked, new_clusterids_path)

                    bit_total = res["bit_total"]
                    time_total = res["time_total"]
                    print(f'Total bit constraint: {B}, current total bits: {bit_total}')
                    print(f'Total distance-time constraint: {T}, current total distance time: {time_total}')

                    bits_total_dict[
                        (bit_allocation_target, target_recall, cur_updated_version, JS_E, alpha_B, group_k)] = int(
                        bit_total)

                    bits_per_cluster4check_path = os.path.join(root_dataset_dir,
                                                               '{}_bits_per_cluster_{}_{}_{}_{}_{}_{}_V{}.txt'.format(
                                                                   dataset_name, cluster_num, target_recall, group_k,
                                                                   alpha_B, alpha_T, mode, cur_updated_version))
                    bits_per_cluster4run_path = os.path.join(root_dataset_dir,
                                                             '{}_bits_per_cluster_{}_{}_{}_{}_{}_{}_V{}.bvecs'.format(
                                                                 dataset_name, cluster_num, target_recall, group_k,
                                                                 alpha_B, alpha_T, mode, cur_updated_version))

                    save_bits_as_bvecs(bits_per_cluster4run_path, bits_per_cluster, cluster_num)
                    np.savetxt(
                        bits_per_cluster4check_path,
                        np.c_[np.arange(len(bits_per_cluster)), bits_per_cluster],
                        fmt="%d",
                        delimiter="\t",
                        header="cluster\tbit",
                        comments=""
                    )
            t5 = time.time()
            print('---------------- Start verification ----------------')
            best_alpha_B_QPS = 0
            best_alpha_B_CR = 0
            best_group_k_QPS = 0
            best_group_k_CR = 0

            index_path = os.path.join(root_dataset_dir,
                                      "ivf_{}_{}_{}_V{}.index".format(cluster_num, best_b, mode, cur_updated_version))
            if not os.path.exists(index_path):
                cmd = ["./bin/ivf_rabitq_indexing", base_path, centroids_path, clusterids_path, str(best_b), index_path]
                subprocess.run(cmd, check=True)

            class_record = "bit_{}".format(best_b)
            verify_db_cmd = ["./bin/ivf_rabitq_querying_verify_specified_nprobe",
                             index_path, query_path, groundtruth_path, verify_query_record_path,
                             class_record, f"{target_recall}", "3", str(best_b_nprobe)]
            subprocess.run(verify_db_cmd, check=True)

            base_QPS = get_best_QPS(verify_query_record_path, class_record, target_recall)
            if base_QPS is None:
                base_QPS = 0
            base_total_bits = Nb * best_b
            best_QPS = base_QPS
            best_total_bits = base_total_bits

            found_feasible = False

            for alpha_B in tqdm(alpha_B_lis, total=len(alpha_B_lis)):
                current_best_QPS = -1
                current_best_group_k = 0
                current_best_bit_total = None

                for group_k in tqdm(group_k_lis, total=len(group_k_lis)):
                    new_centroids_path = os.path.join(root_dataset_dir,
                                                      '{}_centroids_{}_{}_{}_{}_{}_{}_V{}.fvecs'.format
                                                      (dataset_name, cluster_num, target_recall, group_k, alpha_B,
                                                       alpha_T, mode, cur_updated_version))
                    new_clusterids_path = os.path.join(root_dataset_dir,
                                                       '{}_clusterids_{}_{}_{}_{}_{}_{}_V{}.ivecs'.format
                                                       (dataset_name, cluster_num, target_recall, group_k, alpha_B,
                                                        alpha_T, mode, cur_updated_version))

                    bits_per_cluster4run_path = os.path.join(
                        root_dataset_dir, '{}_bits_per_cluster_{}_{}_{}_{}_{}_{}_V{}.bvecs'.format(
                            dataset_name, cluster_num, target_recall, group_k, alpha_B, alpha_T, mode,
                            cur_updated_version))

                    index_path = os.path.join(root_dataset_dir, "ivf_{}_dynamic_bit_{}_{}_{}_{}.index".format(
                        cluster_num, target_recall, group_k, alpha_B, alpha_T))
                    class_record = "dynamic_bit_{}_{}_{}_{}".format(target_recall, group_k, alpha_B, alpha_T)
                    bit_allocation_verify(base_path, query_path, groundtruth_path, new_centroids_path,
                                          new_clusterids_path, index_path, bits_per_cluster4run_path,
                                          verify_query_record_path, class_record, target_recall, str(best_b_nprobe))
                    os.remove(index_path)

                    QPS = get_best_QPS(verify_query_record_path, class_record, target_recall)

                    if QPS is None:
                        QPS = 0
                    bit_total = bits_total_dict[
                        (bit_allocation_target, target_recall, cur_updated_version, JS_E, alpha_B, group_k)]

                    if QPS >= base_QPS:
                        if QPS > current_best_QPS:
                            current_best_QPS = QPS
                            current_best_group_k = group_k
                            current_best_bit_total = bit_total

                if current_best_group_k != 0:
                    best_alpha_B_CR = alpha_B
                    best_group_k_CR = current_best_group_k
                    best_QPS = current_best_QPS
                    best_total_bits = current_best_bit_total
                    found_feasible = True
                    break

            if best_alpha_B_CR == 0:
                best_alpha_B_CR = 0.833

            write_best_alpha_B(best_alpha_B_path, target_recall, best_alpha_B_CR, 'CR_improvement_best',
                               version=f'{mode}_V{cur_updated_version}')
            write_best_group_k(best_group_k_path, target_recall, best_group_k_CR, 'CR_improvement_best',
                               version=f'{mode}_V{cur_updated_version}')
            t6 = time.time()

        else:
            shutil.copy(last_probe_query_record_path, probe_query_record_path)
            copy_folder_contents(last_cluster_DCC_by_bit_dir_path, cluster_DCC_by_bit_dir_path)

            shutil.copy(last_risk_mat_path, risk_mat_path)
            shutil.copy(last_risk_mat_sorted_path, risk_mat_sorted_path)
            shutil.copy(last_time_mat_path, time_mat_path)
            shutil.copy(last_time_mat_sorted_path, time_mat_sorted_path)
            t4 = time.time()

            D_npz = np.load(risk_mat_path)
            D = D_npz['D']

            build_and_save_models(
                probe_csv_path=probe_query_record_path,
                dcc_dir=cluster_DCC_by_bit_dir_path,
                out_dir=curve_formula_dir_path,
                allowed_bits=bits,
                use_sklearn=True
            )

            RCB = RecallCurveBank(curve_formula_dir_path, use_pchip=True, extrapolation="linear")

            best_b, best_b_nprobe, B, T, T_matrix = compute_constraints_from_recall(target_recall, Nb, RCB, bits,
                                                                                    best_b=last_best_b)

            record_best_b_nprobe(best_b_nprobe_dict, target_recall, f'{mode}_V{cur_updated_version}', best_b,
                                 best_b_nprobe)
            print(f'best_b: {best_b}, nprobe: {best_b_nprobe}')

            write_best_b(best_b_path, target_recall, best_b, version=f'{mode}_V{cur_updated_version}')
            save_mat_bin(T_matrix, time_mat_path, key='T')

            print('--------------------- Rerun bit allocation ---------------------')
            for alpha_B in tqdm([last_best_alpha_B], total=len([last_best_alpha_B])):
                for group_k in tqdm(group_k_lis, total=len(group_k_lis)):
                    print(
                        f'---------------- target_recall: {target_recall}, alpha_B: {alpha_B}, group_k: {group_k}----------------')
                    print(
                        '---------------- Group clusters with 1D k-means and compute bit-group distance-error/time matrices ----------------')
                    cluster_id_to_rank, _, cluster_ids_sorted, D_sorted, T_matrix_sorted, D_group, T_matrix_group, seg_ments, group_counts = group_by_sorted_error_and_sum(
                        D, T_matrix, bits, best_b, group_k, cluster_counts)

                    save_mat_bin(D_sorted, risk_mat_sorted_path, key='D')
                    save_mat_txt(D_sorted.T, bits, risk_mat_sorted_txt_path, sep=",")
                    save_mat_bin(T_matrix_sorted, time_mat_sorted_path, key='T')

                    new_centroids_path = os.path.join(root_dataset_dir,
                                                      '{}_centroids_{}_{}_{}_{}_{}_{}_V{}.fvecs'.format
                                                      (dataset_name, cluster_num, target_recall, group_k, alpha_B,
                                                       alpha_T, mode, cur_updated_version))
                    new_clusterids_path = os.path.join(root_dataset_dir,
                                                       '{}_clusterids_{}_{}_{}_{}_{}_{}_V{}.ivecs'.format
                                                       (dataset_name, cluster_num, target_recall, group_k, alpha_B,
                                                        alpha_T, mode, cur_updated_version))
                    print('---------------- Solve group bit allocation ----------------')
                    res = None
                    for alpha_T_try in (1.0, 1.11):
                        try:
                            res = solve_group_bit_allocation_MILP(
                                D_tilde_group=D_group,
                                T_matrix_group=T_matrix_group,
                                bits=bits,
                                group_counts=group_counts,
                                B_total=B,
                                T_total=T,
                                alpha_B=alpha_B,
                                alpha_T=alpha_T_try,
                                lambda_penalty=lambda_penalty,
                                time_limit_s=None,
                                msg=False
                            )
                            print(f'used alpha_T: {alpha_T_try}')
                            break
                        except Exception:
                            res = None

                    if res is None:
                        print("Current allocation constraints are too tight; skipping")
                        continue

                    bits_per_group = res["bits_per_group"]  # (k,)
                    bits_per_cluster = expand_group_bits_to_sorted_clusters(
                        segments=seg_ments, bits_per_group=bits_per_group, Nc=cluster_num)

                    print(
                        '---------------- Reorder centroids and cluster_ids using cluster_id_to_rank and cluster_ids_sorted ----------------')
                    centroids_vectors = read_fvecs(centroids_path, None)
                    cluster_ids = read_ivecs(clusterids_path)
                    centroids_vectors_sorted, cluster_ids_ranked = reorder_centroids_and_remap_assignments(
                        centroids_vectors, cluster_ids, cluster_ids_sorted, cluster_id_to_rank)
                    save_fvecs(centroids_vectors_sorted, new_centroids_path)
                    save_ivecs(cluster_ids_ranked, new_clusterids_path)

                    bit_total = res["bit_total"]
                    time_total = res["time_total"]
                    print(f'Total bit constraint: {B}, current total bits: {bit_total}')
                    print(f'Total distance-time constraint: {T}, current total distance time: {time_total}')

                    bits_total_dict[
                        (bit_allocation_target, target_recall, cur_updated_version, JS_E, alpha_B, group_k)] = int(bit_total)

                    bits_per_cluster4check_path = os.path.join(root_dataset_dir,
                                                               '{}_bits_per_cluster_{}_{}_{}_{}_{}_{}_V{}.txt'.format(
                                                                   dataset_name, cluster_num, target_recall, group_k,
                                                                   alpha_B, alpha_T, mode, cur_updated_version))
                    bits_per_cluster4run_path = os.path.join(root_dataset_dir,
                                                             '{}_bits_per_cluster_{}_{}_{}_{}_{}_{}_V{}.bvecs'.format(
                                                                 dataset_name, cluster_num, target_recall, group_k,
                                                                 alpha_B, alpha_T, mode, cur_updated_version))

                    save_bits_as_bvecs(bits_per_cluster4run_path, bits_per_cluster, cluster_num)
                    np.savetxt(
                        bits_per_cluster4check_path,
                        np.c_[np.arange(len(bits_per_cluster)), bits_per_cluster],
                        fmt="%d",
                        delimiter="\t",
                        header="cluster\tbit",
                        comments=""
                    )
            t5 = time.time()
            print('---------------- Start verification ----------------')
            best_alpha_B_QPS = 0
            best_alpha_B_CR = 0
            best_group_k_QPS = 0
            best_group_k_CR = 0

            index_path = os.path.join(root_dataset_dir,
                                      "ivf_{}_{}_{}_V{}.index".format(cluster_num, best_b, mode, cur_updated_version))
            if not os.path.exists(index_path):
                cmd = ["./bin/ivf_rabitq_indexing",
                       base_path, centroids_path, clusterids_path, str(best_b), index_path]
                subprocess.run(cmd, check=True)

            class_record = "bit_{}".format(best_b)
            verify_db_cmd = ["./bin/ivf_rabitq_querying_verify_specified_nprobe",
                             index_path, query_path, groundtruth_path, verify_query_record_path,
                             class_record, f"{target_recall}", "3", str(best_b_nprobe)]
            subprocess.run(verify_db_cmd, check=True)

            base_QPS = get_best_QPS(verify_query_record_path, class_record, target_recall)
            if base_QPS is None:
                base_QPS = 0
            base_total_bits = Nb * best_b
            best_QPS = base_QPS
            best_total_bits = base_total_bits

            for alpha_B in tqdm([last_best_alpha_B], total=len([last_best_alpha_B])):
                current_best_QPS = -1
                current_best_group_k = None
                current_best_bit_total = None

                for group_k in tqdm(group_k_lis, total=len(group_k_lis)):
                    new_centroids_path = os.path.join(root_dataset_dir,
                                                      '{}_centroids_{}_{}_{}_{}_{}_{}_V{}.fvecs'.format
                                                      (dataset_name, cluster_num, target_recall, group_k, alpha_B,
                                                       alpha_T, mode, cur_updated_version))
                    new_clusterids_path = os.path.join(root_dataset_dir,
                                                       '{}_clusterids_{}_{}_{}_{}_{}_{}_V{}.ivecs'.format
                                                       (dataset_name, cluster_num, target_recall, group_k, alpha_B,
                                                        alpha_T, mode, cur_updated_version))

                    bits_per_cluster4run_path = os.path.join(root_dataset_dir,
                                                             '{}_bits_per_cluster_{}_{}_{}_{}_{}_{}_V{}.bvecs'.format(
                                                                 dataset_name, cluster_num, target_recall, group_k,
                                                                 alpha_B, alpha_T, mode, cur_updated_version))

                    # Run verification queries to collect performance data.
                    index_path = os.path.join(root_dataset_dir,
                                              "ivf_{}_dynamic_bit_{}_{}_{}_{}.index".format(cluster_num, target_recall,
                                                                                            group_k, alpha_B, alpha_T))
                    class_record = "dynamic_bit_{}_{}_{}_{}".format(target_recall, group_k, alpha_B, alpha_T)
                    bit_allocation_verify(base_path, query_path, groundtruth_path, new_centroids_path,
                                          new_clusterids_path, index_path, bits_per_cluster4run_path,
                                          verify_query_record_path, class_record, target_recall, str(best_b_nprobe))
                    os.remove(index_path)

                    QPS = get_best_QPS(verify_query_record_path, class_record, target_recall)

                    if QPS is None:
                        QPS = 0
                    bit_total = bits_total_dict[
                        (bit_allocation_target, target_recall, cur_updated_version, JS_E, alpha_B, group_k)]

                    if QPS > current_best_QPS:
                        current_best_QPS = QPS
                        current_best_group_k = group_k
                        current_best_bit_total = bit_total

                if current_best_group_k is not None:
                    best_alpha_B_CR = alpha_B
                    best_group_k_CR = current_best_group_k
                    best_QPS = current_best_QPS
                    best_total_bits = current_best_bit_total

            if best_alpha_B_CR == 0:
                best_alpha_B_CR = 0.833

            write_best_alpha_B(best_alpha_B_path, target_recall, best_alpha_B_CR, 'CR_improvement_best',
                               version=f'{mode}_V{cur_updated_version}')
            write_best_group_k(best_group_k_path, target_recall, best_group_k_CR, 'CR_improvement_best',
                               version=f'{mode}_V{cur_updated_version}')
            t6 = time.time()

        temp_time_data['time4get_basic_data'] = t2 - t1
        temp_time_data['time4detect_updation'] = t3 - t2
        temp_time_data['time4update_data'] = t4 - t3
        temp_time_data['time4update_bit_allocation'] = t5 - t4
        temp_time_data['time4verify'] = t6 - t5
        temp_time_data['all_time4update'] = t6 - t1
        updation_time_data[target_recall_key]['{}_V{}'.format(mode, cur_updated_version)] = temp_time_data

        with open(updation_time_path, "w", encoding="utf-8") as f:
            json.dump(updation_time_data, f, ensure_ascii=False, indent=4)

        records = [
            {
                "bit_allocation_target": bit_allocation_target,
                "target_recall": float(target_recall),
                "version": int(cur_updated_version),
                "JS_E": float(JS_E),
                "alpha_B": float(alpha_B),
                "group_k": int(group_k),
                "bit_total": int(bit_total),
            }
            for (bit_allocation_target, target_recall, cur_updated_version, JS_E, alpha_B, group_k), bit_total in
            bits_total_dict.items()
        ]

        with open(allocated_total_bits_record_path, "w", encoding="utf-8") as f:
            json.dump(records, f, ensure_ascii=False, indent=4)

        with open(best_b_nprobe_path, "w", encoding="utf-8") as f:
            json.dump(best_b_nprobe_dict, f, ensure_ascii=False, indent=4)
