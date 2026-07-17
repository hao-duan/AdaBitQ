import os
import struct
import random
from pathlib import Path
from typing import Optional, Sequence

import numpy as np


def read_fvecs_header(fvecs_path: str):
    """
    Read basic metadata of a .fvecs file.

    .fvecs format:
        int32 dim
        float32 vector[dim]
        int32 dim
        float32 vector[dim]
        ...

    Returns
    -------
    n : int
        Number of vectors.
    dim : int
        Vector dimension.
    vector_size_bytes : int
        Bytes occupied by one vector record, including the 4-byte dimension header.
    """
    fvecs_path = Path(fvecs_path)

    if not fvecs_path.exists():
        raise FileNotFoundError(f"Input file does not exist: {fvecs_path}")

    file_size = fvecs_path.stat().st_size

    with open(fvecs_path, "rb") as f:
        dim_bytes = f.read(4)
        if len(dim_bytes) < 4:
            raise ValueError("Invalid .fvecs file: cannot read dimension header.")

        dim = struct.unpack("i", dim_bytes)[0]

    if dim <= 0:
        raise ValueError(f"Invalid vector dimension: {dim}")

    vector_size_bytes = 4 + dim * 4

    if file_size % vector_size_bytes != 0:
        raise ValueError(
            f"File size is not aligned with .fvecs format. "
            f"file_size={file_size}, vector_size_bytes={vector_size_bytes}"
        )

    n = file_size // vector_size_bytes

    return n, dim, vector_size_bytes


def read_selected_fvecs(
    fvecs_path: str,
    indices: Sequence[int],
):
    """
    Read selected vectors from a .fvecs file by indices.

    Parameters
    ----------
    fvecs_path : str
        Input .fvecs file path.
    indices : Sequence[int]
        Vector indices to read.

    Returns
    -------
    vectors : np.ndarray
        Selected vectors with shape [len(indices), dim], dtype float32.
    """
    n, dim, vector_size_bytes = read_fvecs_header(fvecs_path)

    indices = list(indices)

    if len(indices) == 0:
        raise ValueError("indices should not be empty.")

    if min(indices) < 0 or max(indices) >= n:
        raise IndexError(
            f"Index out of range. Valid range is [0, {n - 1}], "
            f"but got min={min(indices)}, max={max(indices)}"
        )

    vectors = np.empty((len(indices), dim), dtype=np.float32)

    with open(fvecs_path, "rb") as f:
        for out_i, idx in enumerate(indices):
            offset = idx * vector_size_bytes
            f.seek(offset)

            dim_read = np.fromfile(f, dtype=np.int32, count=1)[0]
            if dim_read != dim:
                raise ValueError(
                    f"Inconsistent dimension at index {idx}: "
                    f"expected {dim}, got {dim_read}"
                )

            vec = np.fromfile(f, dtype=np.float32, count=dim)
            if vec.shape[0] != dim:
                raise ValueError(f"Failed to read full vector at index {idx}")

            vectors[out_i] = vec

    return vectors


def write_fvecs(
    output_path: str,
    vectors: np.ndarray,
):
    """
    Write vectors to a .fvecs file.

    Parameters
    ----------
    output_path : str
        Output .fvecs file path.
    vectors : np.ndarray
        Vectors with shape [n, dim].
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    vectors = np.asarray(vectors, dtype=np.float32)

    if vectors.ndim != 2:
        raise ValueError(f"vectors must be 2D, but got shape {vectors.shape}")

    n, dim = vectors.shape

    with open(output_path, "wb") as f:
        for i in range(n):
            np.array([dim], dtype=np.int32).tofile(f)
            vectors[i].astype(np.float32).tofile(f)


def random_sample_fvecs(
    input_fvecs_path: str,
    output_fvecs_path: str,
    sample_size: int = 1000,
    seed: Optional[int] = 42,
    sort_indices: bool = True,
):
    """
    Randomly sample vectors from a .fvecs file and write them to a new .fvecs file.

    Parameters
    ----------
    input_fvecs_path : str
        Input .fvecs file path.
    output_fvecs_path : str
        Output .fvecs file path.
    sample_size : int
        Number of vectors to sample.
    seed : Optional[int]
        Random seed. If None, use non-deterministic random sampling.
    sort_indices : bool
        Whether to sort sampled indices before reading.
        Sorting can reduce disk seek overhead.

    Returns
    -------
    sampled_indices : list[int]
        The sampled vector indices.
    """
    n, dim, _ = read_fvecs_header(input_fvecs_path)

    if sample_size <= 0:
        raise ValueError(f"sample_size must be positive, but got {sample_size}")

    if sample_size > n:
        raise ValueError(
            f"sample_size cannot be larger than number of vectors. "
            f"sample_size={sample_size}, n={n}"
        )

    rng = random.Random(seed)
    sampled_indices = rng.sample(range(n), sample_size)

    read_indices = sorted(sampled_indices) if sort_indices else sampled_indices

    vectors = read_selected_fvecs(input_fvecs_path, read_indices)

    write_fvecs(output_fvecs_path, vectors)

    print(f"Input file: {input_fvecs_path}")
    print(f"Output file: {output_fvecs_path}")
    print(f"Total vectors in input: {n}")
    print(f"Vector dimension: {dim}")
    print(f"Sampled vectors: {sample_size}")

    return read_indices


if __name__ == "__main__":
    current_directory = os.getcwd()
    parent_directory = os.path.dirname(current_directory)

    dataset_name = 'yandex_deep'

    raw_q_data_path = os.path.join(parent_directory, f'data/{dataset_name}/{dataset_name}_query_all.fvecs')
    q_data_path = os.path.join(parent_directory, f'data/{dataset_name}/{dataset_name}_query.fvecs')

    sampled_indices = random_sample_fvecs(
        input_fvecs_path=raw_q_data_path,
        output_fvecs_path=q_data_path,
        sample_size=1000,
        seed=42,
        sort_indices=True,
    )