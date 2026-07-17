# AdaBitQ: Adaptive Bit Quantization for IVF-RaBitQ in Vector Databases

---

## Project Structure

> **Note:** AdaBitQ is implemented on top of the **RaBitQ Library**. For the code architecture related to index construction and query processing, please refer to the RaBitQ Library: https://github.com/VectorDB-NTU/RaBitQ-Library. Only the core code files of AdaBitQ are described below.


| Folder/File                                                                             | Description                                                                                                                                                                                                                              |
|-----------------------------------------------------------------------------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| **data**                                                                                | Stores the original vector datasets, collected data, data generated during runtime, and experimental data.                                                                                                                               |
| **rabitqlib/index/ivf**                                                                 | Contains the implementations of IVF-RaBitQ and AdaBitQ.                                                                                                                                                                                  |
| rabitqlib/index/ivf/ivf_probe.hpp                                                       | Implements an IVF-RaBitQ probing variant for statistics data collection, including recall, QPS, SDCT, and DCC.                                                                                                                           |
| rabitqlib/index/ivf/ivf_calculate_quantization_dist.hpp                                 | Implements an IVF-RaBitQ variant for computing quantized distances of specified query-cluster-vector pairs.                                                                                                                              |
| rabitqlib/index/ivf/ivf_dynamic_bit.hpp                                                 | Implements the AdaBitQ index, where different clusters are quantized with different bit widths.                                                                                                                                          |
| **utils_python**                                                                        | Contains Python utilities for data I/O, ground-truth generation, vector format conversion, and random data sampling.                                                                                                                     |
| **sample**                                                                              | Contains drivers for index construction, querying, probing, and evaluation.                                                                                                                                                              |
| sample/ivf_rabitq_calculate_quantization_dist.cpp                                    | Computes and saves quantized distances for the specified dataset.                                                                                                                                                                        |
| sample/ivf_rabitq_querying_probe.cpp                                                | Runs IVF-RaBitQ probing across specified bits and *nprobe* values, recording recall, QPS, SDCT, and DCC.                                                                                                                                 |
| sample/ivf_rabitq_querying_find_nprobe.cpp                                           | Searches for the smallest *nprobe* that reaches a target recall for a fixed-bit IVF-RaBitQ index, and records recall, QPS, and the selected *nprobe*.                                                                                    |
| sample/ivf_rabitq_indexing_dynamic_bit.cpp                                           | Constructs an AdaBitQ index based on a bit allocation scheme.                                                                                                                                                                            |
| sample/ivf_rabitq_querying_dynamic_bit_verify_specified_nprobe.cpp                   | Evaluates query performance of AdaBitQ from an initial *nprobe*, adjusting it to find a near-minimal setting that satisfies the target recall.                                                                                           |
| sample/ivf_rabitq_querying_verify.cpp                                                | Evaluates query performance of a fixed-bit IVF-RaBitQ index by scanning a predefined *nprobe* list, then records the first setting that reaches the target recall.                                                                       |
| sample/ivf_rabitq_querying_verify_specified_nprobe.cpp                               | Evaluates query performance of a fixed-bit IVF-RaBitQ index from an initial *nprobe*, adjusting it to find a near-minimal setting that satisfies the target recall.                                                                      |
| get_data_for_bit_allocation.py                                                       | Collects the data required for bit allocation, including cluster-level quantization errors, probing statistics, and other necessary data.                                                                                                |
| get_fitting_curve_formula.py / <br> get_fitting_curve_formula_base_change.py     | Fits recall-QPS, recall-SDCT, and recall-DCC curves under each available bit width, and saves them for later prediction.                                                                                                                 |
| bit_allocation\*.py                                                                  | Implements AdaBitQ's bit-allocation pipeline, including quantization error matrix construction, cluster grouping, MILP-based bit allocation, and allocation scheme evaluation.                                                           |
| finetune_tools_for_updation.py                                                       | Provides helper functions for bit allocation updates, including JS-divergence calculation, anchor-bit selection, and historical profiling data calibration.                                                                              |
| update_bit_allocation_for_bd_change.py / <br> update_bit_allocation_for_qd_change.py | Implements bit allocation update workflows when the base dataset or query dataset changes, and then regenerates new allocation schemes and evaluates them. Note: `bd` represents the base dataset and `qd` represents the query dataset. |
| workload_generator_bd_change.py / <br> workload_generator_qd_change.py           | Generates synthetic changing workloads for base dataset changes and query dataset changes.                                                                                                                                               |
| evaluate.py                                                                          | Provides batch evaluations for AdaBitQ.                                                                                                                                                                                                  |

---

## Usage Instructions

### Environment Setup

- Create an environment with **Python 3.10**, then install dependencies.

```bash
conda create -n AdaBitQ python=3.10
conda activate AdaBitQ
pip install --extra-index-url https://pypi.nvidia.com cuml-cu11
pip install cupy-cuda11x
pip install -r requirements.txt
```

> **Note:** The reference environment uses **CUDA 11.8**. Please choose compatible versions of **cuML** and **CuPy** for your setup.
> To install **cuML** and **CuPy**:

- **For CUDA 11.x**: use the commands shown above.
- **For CUDA 12.x**: you can use the command shown below.

```bash
pip install --extra-index-url https://pypi.nvidia.com cuml-cu12==25.8.*
```

> You can also refer to: [https://docs.rapids.ai/install/#prerequisites](https://docs.rapids.ai/install/#prerequisites), [https://pypi.org/search/?q=cupy&page=1](https://pypi.org/search/?q=cupy&page=1).

---

### Dataset Preparation

Create a subdirectory under `./data` and name it using the lowercase name of the dataset to be used. For example, for the `Msong` dataset:

```bash
mkdir -p ./data/msong
```

Download the dataset archive and extract its contents into the corresponding dataset directory under `./data`. The `msong.tar.gz` archive is already provided in `./data/msong` and can be extracted using the following command.

```bash
tar -xzvf ./data/msong/msong.tar.gz -C ./data/msong --strip-components=1
```

Cluster the base vectors of the Msong dataset.

```bash
python ./python/ivf.py ./data/msong/msong_base.fvecs 4096 ./data/msong/msong_centroids_4096.fvecs ./data/msong/msong_clusterids_4096.ivecs
```

Generate a ground-truth file for 100-nearest-neighbor search.

```bash
cd ./utils_python
python bruteforce_search.py
cd ..
```

### Data Collection

Collect cluster-level quantization errors, probing statistics, and other necessary data.

```bash
python get_data_for_bit_allocation.py
```

Fit recall-QPS, recall-SDCT, and recall-DCC curves under each available bit width.

```bash
python get_fitting_curve_formula.py
```


### Bit Allocation
Generate a bit-allocation scheme for a given target recall and average quantization bit budget.

```bash
python bit_allocation_main_experiment.py
```

- For memory-constrained scenarios:

```bash
python bit_allocation.py
```

**Note:** This process generates multiple candidate allocation schemes, evaluates their performance according to predefined rules, and returns one of them. If you want to generate all candidate schemes first and evaluate them collectively, you can comment out the performance evaluation section in the corresponding code file and run `evaluate.py` for batch evaluation. In `bit_allocation_main_experiment.py`, the relevant codes are located at lines 1055-1113.

```bash
python evaluate.py
```

### Bit Allocation Update

Run `workload_generator_bd_change.py` or `workload_generator_qd_change.py` to generate changing workloads over multiple rounds.
```bash
python workload_generator_bd_change.py
# or
python workload_generator_qd_change.py
```

Generate the corresponding ground-truth file for each changing workload.

```bash
cd ./utils_python
python bruteforce_search_bd_change.py
# or
python bruteforce_search_qd_change.py
cd ..
```

Generate the initial bit allocation scheme and the associated data for the initial workload at the target recall.

```bash
python bit_allocation.py
```

After each workload change, generate a corresponding bit allocation scheme for the new workload.

```bash
python update_bit_allocation_for_bd_change.py
# or
python update_bit_allocation_for_qd_change.py
```

---

## Examples

Some data is provided under `AdaBitQ/data`:

- **Msong dataset and the files generated by clustering its base vectors**: `msong/msong.tar.gz`, `msong/msong_centroids_4096.fvecs`, `msong/msong_clusterids_4096.ivecs`
- **Experimental data**: `experiments`


**Quick start** (from the project root `AdaBitQ`):

The following example uses the Msong dataset with a target recall of 0.9.

```bash
# Compile
mkdir build bin
cd build
cmake ..
make
cd ..

# Dataset Preparation
tar -xzvf ./data/msong/msong.tar.gz -C ./data/msong --strip-components=1
cd ./utils_python
python bruteforce_search.py
cd ..

# Data Collection
python get_data_for_bit_allocation.py
python get_fitting_curve_formula.py

# Bit Allocation (Evaluation under Static Workload)
python bit_allocation_main_experiment.py

# Bit Allocation Update (Evaluation under Query Dataset Changes)
python workload_generator_qd_change.py
cd ./utils_python
python bruteforce_search_qd_change.py
cd ..
python update_bit_allocation_for_qd_change.py
```
