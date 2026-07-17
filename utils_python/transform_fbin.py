import os
from pathlib import Path
import numpy as np


def read_fbin_header(fbin_path: str):
    """
    Read .fbin header.

    .fbin format:
        uint32 n
        uint32 d
        float32 data[n, d]
    """
    fbin_path = Path(fbin_path)

    with open(fbin_path, "rb") as f:
        n = int(np.fromfile(f, dtype=np.uint32, count=1)[0])
        d = int(np.fromfile(f, dtype=np.uint32, count=1)[0])

    return n, d


def fbin_to_fvecs(
    fbin_path: str,
    fvecs_path: str,
    max_vectors: int | None = None,
    block_size: int = 1000000,
):
    """
    Convert an .fbin file to .fvecs format.

    If max_vectors is provided, only convert the first max_vectors vectors.
    If max_vectors is None, convert the whole file.

    Parameters
    ----------
    fbin_path:
        Input .fbin file path.
    fvecs_path:
        Output .fvecs file path.
    max_vectors:
        Number of vectors to convert from the beginning of the file.
        None means converting all vectors.
    block_size:
        Number of vectors processed per block.
        Larger block_size is faster but uses more memory.
    """
    fbin_path = Path(fbin_path)
    fvecs_path = Path(fvecs_path)

    n, d = read_fbin_header(str(fbin_path))

    if max_vectors is None:
        out_n = n
    else:
        out_n = min(int(max_vectors), n)

    print(f"Input file: {fbin_path}")
    print(f"Output file: {fvecs_path}")
    print(f"Input vectors: {n:,}")
    print(f"Dimension: {d}")
    print(f"Vectors to convert: {out_n:,}")
    print(f"Block size: {block_size:,}")

    # .fbin data starts after 8-byte header.
    x = np.memmap(
        fbin_path,
        dtype=np.float32,
        mode="r",
        offset=8,
        shape=(n, d),
    )

    # Structured dtype: one int32 dimension followed by d float32 values.
    fvec_dtype = np.dtype([
        ("dim", "<i4"),
        ("vec", "<f4", (d,))
    ])

    fvecs_path.parent.mkdir(parents=True, exist_ok=True)

    with open(fvecs_path, "wb") as fout:
        for start in range(0, out_n, block_size):
            end = min(start + block_size, out_n)
            cur_n = end - start

            block = np.empty(cur_n, dtype=fvec_dtype)
            block["dim"] = d
            block["vec"] = np.asarray(x[start:end], dtype=np.float32)

            block.tofile(fout)

            print(f"Written {end:,}/{out_n:,} vectors", flush=True)

    expected_size = out_n * (4 + d * 4)
    actual_size = os.path.getsize(fvecs_path)

    print("Done.")
    print(f"Expected output size: {expected_size / 1e9:.2f} GB")
    print(f"Actual output size:   {actual_size / 1e9:.2f} GB")

def fbin_first_100m_to_fvecs(
    fbin_path: str,
    fvecs_path: str,
    block_size: int = 1000000,
):
    """
    Read an .fbin file, take the first 100M vectors,
    and save them as a new .fvecs file.
    """
    return fbin_to_fvecs(
        fbin_path=fbin_path,
        fvecs_path=fvecs_path,
        max_vectors=100_000_000,
        block_size=block_size,
    )


def fbin_all_to_fvecs(
    fbin_path: str,
    fvecs_path: str,
    block_size: int = 1000000,
):
    """
    Read the whole .fbin file and save it as a new .fvecs file.
    """
    return fbin_to_fvecs(
        fbin_path=fbin_path,
        fvecs_path=fvecs_path,
        max_vectors=None,
        block_size=block_size,
    )

def fbin_random_sample_to_fvecs(
    fbin_path: str,
    fvecs_path: str,
    sample_vectors: int = 100_000_000,
    block_size: int = 1000000,
    seed: int | None = 42,
):
    """
    Randomly sample vectors from an .fbin file and save them as .fvecs.

    This function samples exactly sample_vectors vectors without replacement.
    It scans the input file block by block, avoiding storing all sampled indices
    in memory.

    Notes
    -----
    The sampled vectors are written in the same relative order as they appear
    in the original file, not in fully shuffled order.
    """

    fbin_path = Path(fbin_path)
    fvecs_path = Path(fvecs_path)

    n, d = read_fbin_header(str(fbin_path))

    out_n = min(int(sample_vectors), n)

    print(f"Input file: {fbin_path}")
    print(f"Output file: {fvecs_path}")
    print(f"Input vectors: {n:,}")
    print(f"Dimension: {d}")
    print(f"Random sampled vectors: {out_n:,}")
    print(f"Block size: {block_size:,}")
    print(f"Seed: {seed}")

    rng = np.random.default_rng(seed)

    # .fbin data starts after 8-byte header.
    x = np.memmap(
        fbin_path,
        dtype=np.float32,
        mode="r",
        offset=8,
        shape=(n, d),
    )

    # .fvecs: int32 dim + float32 vector
    fvec_dtype = np.dtype([
        ("dim", "<i4"),
        ("vec", "<f4", (d,))
    ])

    fvecs_path.parent.mkdir(parents=True, exist_ok=True)

    remaining_to_sample = out_n
    remaining_vectors = n
    written = 0

    with open(fvecs_path, "wb") as fout:
        for start in range(0, n, block_size):
            end = min(start + block_size, n)
            cur_n = end - start

            if remaining_to_sample <= 0:
                break

            cur_sample_n = rng.hypergeometric(
                ngood=remaining_to_sample,
                nbad=remaining_vectors - remaining_to_sample,
                nsample=cur_n,
            )

            if cur_sample_n > 0:
                local_indices = rng.choice(
                    cur_n,
                    size=cur_sample_n,
                    replace=False,
                )

                local_indices.sort()

                sampled_vecs = np.asarray(
                    x[start:end][local_indices],
                    dtype=np.float32,
                )

                block = np.empty(cur_sample_n, dtype=fvec_dtype)
                block["dim"] = d
                block["vec"] = sampled_vecs

                block.tofile(fout)

                written += cur_sample_n

            remaining_to_sample -= cur_sample_n
            remaining_vectors -= cur_n

            print(
                f"Scanned {end:,}/{n:,}, written {written:,}/{out_n:,}",
                flush=True,
            )

    expected_size = out_n * (4 + d * 4)
    actual_size = os.path.getsize(fvecs_path)

    print("Done.")
    print(f"Expected output size: {expected_size / 1e9:.2f} GB")
    print(f"Actual output size:   {actual_size / 1e9:.2f} GB")

    if actual_size != expected_size:
        print("Warning: output size does not match expected size!")


def fbin_random_100m_to_fvecs(
    fbin_path: str,
    fvecs_path: str,
    block_size: int = 1000000,
    seed: int | None = 42,
):
    """
    Randomly sample 100M vectors from an .fbin file
    and save them as a new .fvecs file.
    """
    return fbin_random_sample_to_fvecs(
        fbin_path=fbin_path,
        fvecs_path=fvecs_path,
        sample_vectors=100_000_000,
        block_size=block_size,
        seed=seed,
    )

if __name__ == "__main__":
    current_directory = os.getcwd()
    parent_directory = os.path.dirname(current_directory)

    dataset_name = 'yandex_deep'

    raw_b_data_path = os.path.join(parent_directory, f'data/{dataset_name}/base.fbin')
    raw_q_data_path = os.path.join(parent_directory, f'data/{dataset_name}/query.fbin')

    b_data_path = os.path.join(parent_directory, f'data/{dataset_name}/base.fvecs')
    b_data_random_path = os.path.join(parent_directory, f'data/{dataset_name}/base_random.fvecs')
    q_data_path = os.path.join(parent_directory, f'data/{dataset_name}/query.fvecs')



    # Randomly sample 100M vectors from base.fbin
    fbin_random_100m_to_fvecs(
        fbin_path=raw_b_data_path,
        fvecs_path=b_data_random_path,
        block_size=1000000,
        seed=42,
    )
