import os
import pandas as pd
import struct
import numpy as np
import h5py
from data_rw import save_bvecs, save_fvecs

def read_fbin(filename, start_idx=0, chunk_size=None):
    """ Read *.fbin file that contains float32 vectors
    Args:
        :param filename (str): path to *.fbin file
        :param start_idx (int): start reading vectors from this index
        :param chunk_size (int): number of vectors to read.
                                 If None, read all vectors
    Returns:
        Array of float32 vectors (numpy.ndarray)
    """
    with open(filename, "rb") as f:
        nvecs, dim = np.fromfile(f, count=2, dtype=np.int32)
        nvecs = (nvecs - start_idx) if chunk_size is None else chunk_size
        arr = np.fromfile(f, count=nvecs * dim, dtype=np.float32,
                          offset=start_idx * 4 * dim)
    return arr.reshape(nvecs, dim)

def read_hdf5(file_path):
    data = h5py.File(file_path, 'r')
    print("Datasets and groups: ", list(data.keys()))

    base_data = data['train']
    query_data = data['test']

    return base_data, query_data

if __name__ == '__main__':
    current_directory = os.getcwd()
    parent_directory = os.path.dirname(current_directory)


    hdf5_file_path = os.path.join(parent_directory, 'data/deep/deep.hdf5')
    b_data_path = os.path.join(parent_directory, 'data/deep/deep_base.fvecs')
    q_data_path = os.path.join(parent_directory, 'data/deep/deep_query.fvecs')

    base_data, query_data = read_hdf5(hdf5_file_path)
    print(base_data.shape)
    print(query_data.shape)
    save_fvecs(np.asarray(base_data), b_data_path)
    save_fvecs(np.asarray(query_data), q_data_path)