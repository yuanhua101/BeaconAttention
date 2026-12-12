# Beacon Attention

**Accepted at AAAI 2027**

[Paper (PDF)](docs/BeaconAttention.pdf) · [Appendix (PDF)](docs/Appendix.pdf) · [Citation](#citation)

Beacon Attention accelerates long-context prefill in SGLang with dynamic token pruning and learned gain compensation.

## Installation

We used Llama-3.1-8B-Instruct on a single A100. Install Python 3.12, CUDA 12.8 with nvcc, and a C++ compiler with OpenMP on Linux.

```bash
export CUDA_HOME=/usr/local/cuda-12.8
export MODEL_PATH=/path/to/Llama-3.1-8B-Instruct

bash scripts/prepare_sglang.sh
python -m pip install torch==2.9.1 torchvision==0.24.1 torchaudio==2.9.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e ./upstream/sglang/python
python -m pip install numpy tqdm
```

## Evaluation

The repository includes gain predictors for τ = 0.15 and 0.20. Both benchmarks also run full attention as a baseline.

### RULER and prefill speed

Prepare the 13 RULER tasks with [TokenSparse](https://github.com/dongwonjo/Token-Sparse-Attention). The expected layout is `<root>/<length>/<task>/validation.jsonl`.

```bash
export RULER_DATA_ROOT=/path/to/ruler/models/0e9e39f249a16976918f6564b8830bc894c89659
bash scripts/ruler.sh
python scripts/prefill_speed.py
```

The speed report uses all 416 requests at each length from 16K to 128K.

### LongBench v2

```bash
python evaluate_longbench_v2.py --model "$MODEL_PATH" --data_path /path/to/LongBench-v2/data.json \
  --modes full_attention per_layer --taus 0.15 0.2 --max_new_tokens 128 \
  --fuse_kernel_fast --save_root runs/longbench_v2
```

## Training

To retrain both predictors, point `LONGBENCH_DATA_ROOT` to the 21 [LongBench v1](https://github.com/THUDM/LongBench/tree/main/LongBench) task files. The script collects two prompts per task and fits a CatBoost model for each sparse layer.

```bash
python -m pip install catboost==1.2.10
export LONGBENCH_DATA_ROOT=/path/to/LongBench/data
bash scripts/train_trees.sh
```

To train one predictor, run `bash scripts/train_trees.sh 0.15`. The weights are saved to `runs/fits/0.15/gqa_gain_coefficients.json`.

## License

[Apache 2.0](LICENSE) covers our code. The paper and appendix retain their respective copyrights. See [third-party notices](THIRD_PARTY.md).

## Acknowledgments

We thank the [SGLang](https://github.com/sgl-project/sglang) team for the inference runtime and the [TokenSparse](https://github.com/dongwonjo/Token-Sparse-Attention), [RULER](https://github.com/NVIDIA/RULER) and [LongBench](https://github.com/THUDM/LongBench) teams for their evaluation tools and datasets.

## Citation

[Download BibTeX](CITATION.bib)

```bibtex
@inproceedings{xiao2027beaconattention,
  author    = {Xiao, Yuanhua and Wang, Jihe and Sun, Zhiyu and Wu, Linying and
               An, Jianfeng and Qiu, Meikang and Wang, Danghui},
  title     = {{Beacon Attention}: {Q-K} Bidirectional Highlights for Dynamic Token
               Pruning with Active Compensation for Efficient Sparse Prefill},
  booktitle = {Proceedings of the {AAAI} Conference on Artificial Intelligence},
  year      = {2027}
}
```
