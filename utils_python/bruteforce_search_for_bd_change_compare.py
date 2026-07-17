import sys

sys.path.append('./utils')
import os
import struct
import numpy as np
import cupy as cp
from cuml.neighbors import NearestNeighbors
from tqdm import tqdm
import time
import random
from sklearn.neighbors import NearestNeighbors as NearestNeighbors_CPU

from data_rw import read_bvecs, read_fvecs, save_ivecs


def process_search(args):
    dataset_name, base_path, query_path, groundtruth_path = args

    if 'sift' in dataset_name:
        base_vectors = read_fvecs(base_path, None)
        query_vectors = read_fvecs(query_path, None)
    else:
        base_vectors = read_fvecs(base_path, None)
        query_vectors = read_fvecs(query_path, None)

    print('Starting exact nearest-neighbor search')
    try:
        print(base_vectors.shape)
        print(query_vectors.shape)
        base_vectors = cp.asarray(base_vectors)
        query_vectors = cp.asarray(query_vectors)

        nn = NearestNeighbors(n_neighbors=100, algorithm='brute', metric='euclidean')
        nn.fit(base_vectors)

        t1 = time.time()
        _, indices = nn.kneighbors(query_vectors)
        indices = np.asarray(indices.get())
        t2 = time.time()

        search_time = t2 - t1

        del base_vectors
        del query_vectors
        del nn

    except:
        nn = NearestNeighbors_CPU(n_neighbors=100, algorithm='brute', metric='euclidean')
        nn.fit(base_vectors)

        t1 = time.time()
        _, indices = nn.kneighbors(query_vectors)
        t2 = time.time()

        search_time = t2 - t1

        del base_vectors
        del query_vectors
        del nn

    save_ivecs(indices, groundtruth_path)
    print(f'Exact nearest-neighbor search finished, search time: {search_time} secs')


if __name__ == '__main__':
    root_dir = "../data"
    dataset_name = 'msong'

    root_dataset_dir = '../data/{}/bd_change_compare'.format(dataset_name)

    mode = 'bd_change'

    query_path = os.path.join(root_dataset_dir, '{}_query.fvecs'.format(dataset_name))

    for v in tqdm(range(1,7), total = len(range(1,7))):
        base_path = os.path.join(root_dataset_dir, '{}_base_{}_V{}.fvecs'.format(dataset_name, mode, v))
        groundtruth_path = os.path.join(root_dataset_dir, '{}_groundtruth_{}_V{}.ivecs'.format(dataset_name, mode, v))

        task = (dataset_name, base_path, query_path, groundtruth_path)

        process_search(task)









