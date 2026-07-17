#!/usr/bin/env python3
import os
import subprocess
from tqdm import tqdm
import json

def number_to_json_key(value):
    value = float(value)

    if value.is_integer():
        return str(int(value))

    return str(value)


def bit_allocation(dataset, best_b_nprobe_dict):
    target_recall_lis = [0.9]

    alpha_T = 1.0
    alpha_B_lis = [0.833, 0.909]
    group_k_lis = [16, 64]

    for alpha_B in tqdm(alpha_B_lis, total=len(alpha_B_lis)):
        print(f'********************* alpha_B: {alpha_B} *********************')
        for target_recall in tqdm(target_recall_lis, total=len(target_recall_lis)):
            recall_key = number_to_json_key(target_recall)
            inner_dict = best_b_nprobe_dict[recall_key]

            if len(inner_dict) != 1:
                raise ValueError(
                    f"best_b_nprobe_dict[{recall_key!r}] must contain exactly one key-value pair, "
                    f"but currently contains {len(inner_dict)}"
                )

            init_nprobe = next(iter(inner_dict.values()))
            
            for group_k in tqdm(group_k_lis, total=len(group_k_lis)):
                print(f'********************* target_recall: {target_recall}, group_k: {group_k} *********************')
                try:
                    index_path = f"./data/{dataset}/ivf_4096_dynamic_bit_{target_recall}_{group_k}_{alpha_B}_{alpha_T}.index"
                    verify_db_cmd1 = ["./bin/ivf_rabitq_indexing_dynamic_bit",
                                   f"./data/{dataset}/{dataset}_base.fvecs",
                                   f"./data/{dataset}/{dataset}_centroids_4096_{target_recall}_{group_k}_{alpha_B}_{alpha_T}.fvecs",
                                   f"./data/{dataset}/{dataset}_clusterids_4096_{target_recall}_{group_k}_{alpha_B}_{alpha_T}.ivecs",
                                   f"./data/{dataset}/{dataset}_bits_per_cluster_4096_{target_recall}_{group_k}_{alpha_B}_{alpha_T}.bvecs",
                                   index_path]

                    verify_db_cmd2 = ["./bin/ivf_rabitq_querying_dynamic_bit_verify_specified_nprobe",
                                   index_path,
                                   f"./data/{dataset}/{dataset}_query.fvecs",
                                   f"./data/{dataset}/{dataset}_groundtruth.ivecs",
                                   f"./data/{dataset}/verify_query_record.csv",
                                   f"dynamic_bit_{target_recall}_{group_k}_{alpha_B}_{alpha_T}",
                                   f"{target_recall}", "3", str(init_nprobe)]

                    if not os.path.exists(index_path):
                      subprocess.run(verify_db_cmd1, check=True)
                    subprocess.run(verify_db_cmd2, check=True)
                    os.remove(index_path)
                except Exception as e:
                     continue

def bit_allocation_main_experiment(dataset, best_b_nprobe_dict):
    target_recall_lis = [0.9]

    alpha_T = 1.0
    alpha_B_lis = [0.99]
    group_k_lis = [16, 64]

    if dataset == 'msong':
        best_b_dic = {0.9: [2.5, 3, 3.5, 4, 4.5, 5, 5.5, 6, 6.5, 7, 7.5, 8, 8.5, 9],
                      0.95: [3.0, 3.5, 4, 4.5, 5, 5.5, 6, 6.5, 7, 7.5, 8, 8.5, 9],
                      0.99: [5.5, 6, 6.5, 7, 7.5, 8, 8.5, 9]}
    if dataset == 'tiny':
        best_b_dic = {0.9: [3.5, 4, 4.5, 5, 5.5, 6, 6.5, 7, 7.5, 8, 8.5, 9],
                      0.95: [4.5, 5, 5.5, 6, 6.5, 7, 7.5, 8, 8.5, 9],
                      0.99: [7.2, 7.5, 8, 8.5, 9]}
    if dataset == 'gist':
        best_b_dic = {0.9: [2.5, 3, 3.5, 4, 4.5, 5, 5.5, 6, 6.5, 7, 7.5, 8, 8.5, 9],
                      0.95: [3.5, 4, 4.5, 5, 5.5, 6, 6.5, 7, 7.5, 8, 8.5, 9],
                      0.99: [7, 7.5, 8, 8.5, 9]}
    if dataset == 'openai':
        best_b_dic = {0.9: [2.5, 3, 3.5, 4, 4.5, 5, 5.5, 6, 6.5, 7, 7.5, 8, 8.5, 9],
                      0.95: [3, 3.5, 4, 4.5, 5, 5.5, 6, 6.5, 7, 7.5, 8, 8.5, 9],
                      0.99: [6, 6.5, 7, 7.5, 8, 8.5, 9]}
    if dataset == 'deep':
        best_b_dic = {0.9: [3, 3.5, 4, 4.5, 5, 5.5, 6, 6.5, 7, 7.5, 8, 8.5, 9],
                      0.95: [4.5, 5, 5.5, 6, 6.5, 7, 7.5, 8, 8.5, 9],
                      0.99: [7, 7.5, 8, 8.5, 9]}
    if dataset == 'yandex_deep':
        best_b_dic = {0.9: [4, 4.5, 5, 5.5, 6, 6.5, 7, 7.5, 8, 8.5, 9],
                      0.95: [5, 5.5, 6, 6.5, 7, 7.5, 8, 8.5, 9],
                      0.99: [7.7, 8, 8.5, 9]}

    for target_recall in tqdm(target_recall_lis, total = len(target_recall_lis)):
        recall_key = number_to_json_key(target_recall)
        inner_dict = best_b_nprobe_dict[recall_key]
        best_b_lis  = best_b_dic[target_recall]

        for best_b in tqdm(best_b_lis, total=len(best_b_lis)):
            best_b_key = number_to_json_key(best_b)

            if best_b_key not in inner_dict:
                raise KeyError(
                    f"Could not find "
                    f"best_b={best_b_key!r}"
                    f" in best_b_nprobe_dict[{recall_key!r}]"
                )

            init_nprobe = inner_dict[best_b_key]

            for alpha_B in tqdm(alpha_B_lis, total=len(alpha_B_lis)):
                for group_k in tqdm(group_k_lis, total=len(group_k_lis)):
                        print(f'---------------- target_recall: {target_recall}, best_b: {best_b}, alpha_B: {alpha_B}, group_k: {group_k}----------------')
                        try:
                            index_path = f"./data/{dataset}/ivf_4096_dynamic_bit_{target_recall}_{best_b}_{group_k}_{alpha_B}_{alpha_T}.index"
                            verify_db_cmd1 = ["./bin/ivf_rabitq_indexing_dynamic_bit",
                                           f"./data/{dataset}/{dataset}_base.fvecs",
                                           f"./data/{dataset}/{dataset}_centroids_4096_{target_recall}_{best_b}_{group_k}_{alpha_B}_{alpha_T}.fvecs",
                                           f"./data/{dataset}/{dataset}_clusterids_4096_{target_recall}_{best_b}_{group_k}_{alpha_B}_{alpha_T}.ivecs",
                                           f"./data/{dataset}/{dataset}_bits_per_cluster_4096_{target_recall}_{best_b}_{group_k}_{alpha_B}_{alpha_T}.bvecs",
                                           index_path]

                            verify_db_cmd2 = ["./bin/ivf_rabitq_querying_dynamic_bit_verify_specified_nprobe",
                                           index_path,
                                           f"./data/{dataset}/{dataset}_query.fvecs",
                                           f"./data/{dataset}/{dataset}_groundtruth.ivecs",
                                           f"./data/{dataset}/verify_query_record_main_experiment.csv",
                                           f"dynamic_bit_{target_recall}_{best_b}_{group_k}_{alpha_B}_{alpha_T}",
                                           f"{target_recall}", "3", str(init_nprobe)]

                            if not os.path.exists(index_path):
                              subprocess.run(verify_db_cmd1, check=True)
                            subprocess.run(verify_db_cmd2, check=True)
                            os.remove(index_path)
                        except Exception as e:
                             continue

def bit_allocation_updation_qd_change(dataset, mode, best_b_nprobe_dict):
    target_recall_lis = [0.9]
    alpha_T = 1.0
    v_lis = [1,2,3,4,5,6]

    alpha_B_lis = [0.833, 0.909]
    group_k_lis = [16,64]

    for target_recall in tqdm(target_recall_lis, total=len(target_recall_lis)):
        print(f'********************* target_recall: {target_recall} *********************')
        recall_key = number_to_json_key(target_recall)

        for version in v_lis:
            version_key = f"{mode}_V{version}"

            if recall_key not in best_b_nprobe_dict:
                raise KeyError(
                    f"best_b_nprobe_dict does not contain target recall {recall_key!r}"
                )

            if version_key not in best_b_nprobe_dict[recall_key]:
                raise KeyError(
                    f"best_b_nprobe_dict[{recall_key!r}] does not contain "
                    f"{version_key!r}"
                )

            inner_dict = best_b_nprobe_dict[recall_key][version_key]

            if len(inner_dict) != 1:
                raise ValueError(
                    f"best_b_nprobe_dict[{recall_key!r}][{version_key!r}] "
                    f"must contain exactly one key-value pair, but currently contains {len(inner_dict)}"
                )

            init_nprobe = next(iter(inner_dict.values()))

            for alpha_B in tqdm(alpha_B_lis, total=len(alpha_B_lis)):
                for group_k in tqdm(group_k_lis, total=len(group_k_lis)):
                    print(f'********************* version: {version}, alpha_B: {alpha_B}, group_k: {group_k} *********************')
                    try:
                        index_path = f"./data/{dataset}/ivf_4096_dynamic_bit_{target_recall}_{group_k}_{alpha_B}_{alpha_T}_{mode}_V{version}.index"
                        verify_db_cmd1 = ["./bin/ivf_rabitq_indexing_dynamic_bit",
                                       f"./data/{dataset}/{dataset}_base.fvecs",
                                       f"./data/{dataset}/{dataset}_centroids_4096_{target_recall}_{group_k}_{alpha_B}_{alpha_T}_{mode}_V{version}.fvecs",
                                       f"./data/{dataset}/{dataset}_clusterids_4096_{target_recall}_{group_k}_{alpha_B}_{alpha_T}_{mode}_V{version}.ivecs",
                                       f"./data/{dataset}/{dataset}_bits_per_cluster_4096_{target_recall}_{group_k}_{alpha_B}_{alpha_T}_{mode}_V{version}.bvecs",
                                       index_path]

                        verify_db_cmd2 = ["./bin/ivf_rabitq_querying_dynamic_bit_verify_specified_nprobe",
                                       index_path,
                                       f"./data/{dataset}/{dataset}_query_{mode}_V{version}.fvecs",
                                       f"./data/{dataset}/{dataset}_groundtruth_{mode}_V{version}.ivecs",
                                       f"./data/{dataset}/verify_query_record_{mode}_V{version}.csv",
                                       f"dynamic_bit_{target_recall}_{group_k}_{alpha_B}_{alpha_T}",
                                       f"{target_recall}", "3", str(init_nprobe)]

                        if not os.path.exists(index_path):
                          subprocess.run(verify_db_cmd1, check=True)
                        subprocess.run(verify_db_cmd2, check=True)
                        os.remove(index_path)
                    except Exception as e:
                         continue

def bit_allocation_updation_bd_change(dataset, mode, best_b_nprobe_dict):
    target_recall_lis = [0.9]
    alpha_T = 1.0
    v_lis = [1,2,3,4,5,6]

    alpha_B_lis = [0.833, 0.909]
    group_k_lis = [16,64]

    for target_recall in tqdm(target_recall_lis, total=len(target_recall_lis)):
        print(f'********************* target_recall: {target_recall} *********************')
        recall_key = number_to_json_key(target_recall)

        for version in v_lis:
            version_key = f"{mode}_V{version}"

            if recall_key not in best_b_nprobe_dict:
                raise KeyError(
                    f"best_b_nprobe_dict does not contain target recall {recall_key!r}"
                )

            if version_key not in best_b_nprobe_dict[recall_key]:
                raise KeyError(
                    f"best_b_nprobe_dict[{recall_key!r}] does not contain "
                    f"{version_key!r}"
                )

            inner_dict = best_b_nprobe_dict[recall_key][version_key]

            if len(inner_dict) != 1:
                raise ValueError(
                    f"best_b_nprobe_dict[{recall_key!r}][{version_key!r}] "
                    f"must contain exactly one key-value pair, but currently contains {len(inner_dict)}"
                )

            init_nprobe = next(iter(inner_dict.values()))

            for alpha_B in tqdm(alpha_B_lis, total=len(alpha_B_lis)):
                for group_k in tqdm(group_k_lis, total=len(group_k_lis)):
                    print(f'********************* version: {version}, alpha_B: {alpha_B}, group_k: {group_k} *********************')
                    try:
                        index_path = f"./data/{dataset}/ivf_4096_dynamic_bit_{target_recall}_{group_k}_{alpha_B}_{alpha_T}_{mode}_V{version}.index"
                        verify_db_cmd1 = ["./bin/ivf_rabitq_indexing_dynamic_bit",
                                       f"./data/{dataset}/{dataset}_base_{mode}_V{version}.fvecs",
                                       f"./data/{dataset}/{dataset}_centroids_4096_{target_recall}_{group_k}_{alpha_B}_{alpha_T}_{mode}_V{version}.fvecs",
                                       f"./data/{dataset}/{dataset}_clusterids_4096_{target_recall}_{group_k}_{alpha_B}_{alpha_T}_{mode}_V{version}.ivecs",
                                       f"./data/{dataset}/{dataset}_bits_per_cluster_4096_{target_recall}_{group_k}_{alpha_B}_{alpha_T}_{mode}_V{version}.bvecs",
                                       index_path]

                        verify_db_cmd2 = ["./bin/ivf_rabitq_querying_dynamic_bit_verify_specified_nprobe",
                                       index_path,
                                       f"./data/{dataset}/{dataset}_query.fvecs",
                                       f"./data/{dataset}/{dataset}_groundtruth_{mode}_V{version}.ivecs",
                                       f"./data/{dataset}/verify_query_record_{mode}_V{version}.csv",
                                       f"dynamic_bit_{target_recall}_{group_k}_{alpha_B}_{alpha_T}",
                                       f"{target_recall}", "3", str(init_nprobe)]

                        if not os.path.exists(index_path):
                          subprocess.run(verify_db_cmd1, check=True)
                        subprocess.run(verify_db_cmd2, check=True)
                        os.remove(index_path)
                    except Exception as e:
                         continue

def load_nprobe(best_b_nprobe_path):
    with open(best_b_nprobe_path, "r", encoding="utf-8") as f:
        best_b_nprobe_dict = json.load(f)

    return best_b_nprobe_dict

if __name__ == '__main__':
     dataset = 'msong'

     root_dataset_dir = './data/{}'.format(dataset)

     mode = 'initial_bit_allocation'

     if mode == 'initial_bit_allocation':
         best_b_nprobe_path = os.path.join(root_dataset_dir, 'best_b_nprobe_main_experiment.json')
         best_b_nprobe_dict = load_nprobe(best_b_nprobe_path)

         bit_allocation_main_experiment(dataset, best_b_nprobe_dict)
         
     elif mode == 'qd_change':
         best_b_nprobe_path = os.path.join(root_dataset_dir, 'best_b_nprobe_qd_change.json')
         best_b_nprobe_dict = load_nprobe(best_b_nprobe_path)

         bit_allocation_updation_qd_change(dataset, mode, best_b_nprobe_dict)
         
     elif mode == 'bd_change':
         best_b_nprobe_path = os.path.join(root_dataset_dir, 'best_b_nprobe_bd_change.json')
         best_b_nprobe_dict = load_nprobe(best_b_nprobe_path)

         bit_allocation_updation_bd_change(dataset, mode, best_b_nprobe_dict)
