# Tools

This folder contains miscellaneous tools, scripts, and helpers for working with models, datasets, and training pipelines.

## Contents

- [`assets/`](./assets) — Folder containing miscellaneous assets used by the tools, such as templates, example files, and configuration snippets.
- [`slurm/`](./slurm) — Folder containing SLURM job scripts for cluster-managed environments. Before submitting, update the scripts with your cluster-specific settings and correct paths for your artifacts/workspace. **These are templates, not ready-to-run scripts.**
- [`aggregate_evals.py`](./aggregate_evals.py) — Aggregate `lm-evaluation-harness` results across models into a Markdown report and comparison plots.
- [`benchmark_lm.py`](./benchmark_lm.py) — Benchmark a given LM in terms of throughput and language drift, using vLLM as backend.
- [`compute_hyperparams.py`](./compute_hyperparams.py) — Compute training hyperparameters like learning rate, batch size, and steps based on model size and training configuration (uses the heuristics from the [DeepSeek LLM scaling laws paper](https://arxiv.org/abs/2401.02954)).
- [`convert_dataset_to_hf.py`](./convert_dataset_to_hf.py) — Convert JSONL or Parquet dataset shards into a Hugging Face Dataset format and optionally upload it to the Hub.
- [`convert_gguf.py`](./convert_gguf.py) — Convert a Hugging Face model to GGUF (BF16) and quantize it (Q8_0, Q4_K_M) with llama.cpp, then check the GGUF tokenizer against the Hugging Face one.
- [`convert_hf_to_gguf_spm.py`](./convert_hf_to_gguf_spm.py) — Wrapper around llama.cpp's `convert_hf_to_gguf.py` that exports SentencePiece-style BPE (Metaspace) tokenizers, such as Tucano's. Usually called by `convert_gguf.py`.
- [`count_tokens.py`](./count_tokens.py) — Create token count reports for a pretraining corpus.
- [`distributed_test.py`](./distributed_test.py) — GPU Communication Benchmark / LLM Gradient All-Reduce Simulation.
- [`download.py`](./download.py) — Download and cache Hugging Face repositories using patterns and authentication.
- [`env_doctor.sh`](./slurm/env_doctor.sh) — SLURM batch script to diagnose GPU/CUDA/PyTorch environment issues using env-doctor.
- [`extract_reasoning_traces.py`](./extract_reasoning_traces.py) — Extract reasoning traces from a conversational dataset (i.e., has `"messages"` array) and save them in JSONL format.
- [`inference_test.py`](./inference_test.py) — Run inference on a model using a sample dataset and save outputs.
- [`inspect_model.py`](./inspect_model.py) — Analyze model configuration, parameter counts, and MoE routing statistics.
- [`launch_trackio.py`](./launch_trackio.py) — Launch a Trackio dashboard for logging and visualizing training metrics.
- [`marvin_create_workspace.sh`](./slurm/marvin_create_workspace.sh) — Allocate a workspace and clone the repo on the Marvin HPC cluster.
- [`parse_run.py`](./parse_run.py) — Parse and summarize distributed training logs and emissions files.
- [`pdf2markdown.sh`](./slurm/pdf2markdown.sh) — Example SLURM batch job for converting PDFs to Markdown using Marker.
- [`quantize.sh`](./slurm/quantize.sh) — SLURM batch script that quantizes model folders to FP8 (`quantize_fp8.py`) and GGUF (`convert_gguf.py`).
- [`quantize_fp8.py`](./quantize_fp8.py) — Quantize a Hugging Face model to Fine-grained FP8 (E4M3, block-wise scales) and save it as a regular HF checkpoint.
- [`rendezvous_preflight.py`](./rendezvous_preflight.py) — Check whether all nodes can reach the multi-node rendezvous port before launching a distributed training job.
- [`reset_weights.py`](./reset_weights.py) — Reset selected model weights while optionally preserving or saving the modified model.
- [`resize_embedding_layer.py`](./resize_embedding_layer.py) — Validate and resize a model embedding layer to match tokenizer vocabulary size.
- [`subset_packed_tokens.py`](./subset_packed_tokens.py) — Carve a token-budgeted subset out of a packed (parquet) dataset folder by linking a selection of its shards into a new sibling folder.
- [`upload_ckpts_to_hf.py`](./upload_ckpts_to_hf.py) — Upload checkpoint directories to the Hugging Face Hub, one branch per training step.
- [`upload_quick.py`](./upload_quick.py) — Quickly upload files or folders to a Hugging Face repo with minimal arguments.
- [`upload.py`](./upload.py) — Upload a local directory to the Hugging Face Hub with optional repo creation.

## Usage Summary

### `aggregate_evals.py`
Aggregate `lm-evaluation-harness` results into a Markdown report (with a ranking table and Normalized Preferred Metric summary) plus optional comparison plots.

Example:
```bash
python tools/aggregate_evals.py --input models/.evals --outdir reports
```

`<input_dir>` must contain a `.evals_config.yaml` defining the benchmarks to report on and their random-chance baselines, plus one `*.yaml` result file per evaluated model (as produced by the `evals/` scripts).

Main parameters:
- `--input`, `-i`: directory with `*.yaml` result files and `.evals_config.yaml` (default: `.evals`).
- `--outdir`, `-o`: output directory for the report/plots (default: same as `--input`).
- `--decimals`: decimal places in the report tables (default: `4`).
- `--no-plot`: skip generating the comparison bar plots.

### `benchmark_lm.py`
Benchmark a given LM in terms of throughput and language drift, using vLLM as backend.

Example:
```bash
python tools/benchmark_lm.py \
  --model checkpoints/my-model \
  --prompts tools/assets/benchmark_prompts.jsonl \
  --target-language english \
  --batch-sizes 1,8 \
  --max-tokens 256 \
  --logprobs \
  --output-dir benchmarks
```

Main parameters:
- `--model`: model path or Hugging Face identifier.
- `--prompts`: path to a JSONL file or a directory of JSONL files containing the prompts.
- `--target-language`: target language for drift detection (default: `english`).
- `--batch-sizes`: comma-separated batch sizes to benchmark; `1` = sequential, `>1` = true batches (default: `1`).
- `--max-tokens`: max new output tokens per generation (default: model config, else `256`).
- `--logprobs`: enable per-token logprobs (top-1) for drift likelihood.
- `--mode`: `chat` or `completion` generation mode (default: `completion`).
- `--tensor-parallel-size`: number of GPUs to shard the model across (default: `1`).
- `--gpu-memory-utilization`: fraction of GPU memory reserved for weights and KV cache (default: `0.9`).
- `--output-dir`: directory for `<model>_results.jsonl` and `<model>_summary.md` (default: `benchmarks`).
- `--append-csv`: optional CSV to append per-request rows for cross-model comparison.

### `compute_hyperparams.py`
Compute training hyperparameters based on model size and training configuration.

Example:
```bash
python tools/compute_hyperparams.py \
  --n-layer 28 \
  --d-model 1536 \
  --l-seq 4096 \
  --params 670e6 \
  --tokens 408e9
```

Main parameters:
- `--n-layer`: number of transformer layers.
- `--d-model`: model hidden dimension.
- `--l-seq`: sequence length.
- `--params`: total model parameters (can be computed from other args).
- `--tokens`: total training tokens.

### `convert_dataset_to_hf.py`
Convert a dataset directory to HF format.

Example:
```bash
python tools/convert_dataset_to_hf.py \
  --directory_path ./data/my_dataset \
  --dataset_type jsonl \
  --output_path ./data/hf_dataset \
  --cache_dir ./data/.cache \
  --max_chunk_size_gb 5.0 \
  --new_repo_id username/my-dataset \
  --private \
  --token $HF_TOKEN
```

Main parameters:
- `--directory_path`: source directory containing JSONL or Parquet data.
- `--dataset_type`: source file type, either `jsonl` or `parquet`.
- `--output_path`: where to save converted dataset files.
- `--cache_dir`: dataset cache directory.
- `--max_chunk_size_gb`: max output chunk size in GB.
- `--new_repo_id`: optional Hugging Face repo to upload the dataset.
- `--private`: mark the created repo as private.
- `--token`: Hugging Face token (defaults to `HF_TOKEN`).

### `convert_gguf.py`
Convert a Hugging Face model to GGUF (BF16) and quantize it with llama.cpp (CPU only). The BF16 file is both an output and the source of every quantized file. Afterwards, the GGUF tokenizer is compared against the Hugging Face tokenizer on a few probe strings. Requires a llama.cpp checkout with `llama-quantize` and `llama-tokenize` built (see the installation steps in the script's docstring).

Example:
```bash
export LLAMA_CPP_DIR=$PWD/llama.cpp

# writes <out>/<name>-{BF16,Q8_0,Q4_K_M}.gguf
python tools/convert_gguf.py checkpoints/my-model gguf_out --types BF16 Q8_0 Q4_K_M

# one folder per type next to the model: my-model-BF16/, my-model-Q8_0/, my-model-Q4_K_M/
python tools/convert_gguf.py checkpoints/my-model checkpoints/my-model --per-type-dirs
```

Main parameters:
- `model_dir`: folder holding the source HF model.
- `output_dir`: where to write the `.gguf` files.
- `--per-type-dirs`: treat `output_dir` as a prefix, writing each type to `output_dir-<TYPE>/`.
- `--name`: file stem (default: model folder name).
- `--types`: GGUF types to produce, from `BF16`, `Q8_0`, `Q4_K_M` (default: all).
- `--llama-cpp-dir`: llama.cpp checkout with `build/bin/llama-quantize` (default: `$LLAMA_CPP_DIR`).
- `--threads`: threads for `llama-quantize` (default: `$SLURM_CPUS_PER_TASK` or all cores).
- `--overwrite`: rebuild files that already exist.
- `--skip-tokenizer-check`: do not compare GGUF and HF tokenization.

Sampling defaults from the model's `generation_config.json` are copied into the GGUF metadata, so edit that file before converting. SentencePiece-style BPE tokenizers (Metaspace pre-tokenizer) are exported with `convert_hf_to_gguf_spm.py`, which must sit next to this script.

### `convert_hf_to_gguf_spm.py`
Run llama.cpp's `convert_hf_to_gguf.py` with a SentencePiece-style BPE tokenizer export (Metaspace pre-tokenizer, byte fallback), which the stock converter cannot handle ("BPE pre-tokenizer was not recognized"). Models whose tokenizer has no Metaspace pre-tokenizer go through the stock converter unchanged. It patches llama.cpp internals and is only tested against the llama.cpp commit pinned in `convert_gguf.py`. Usually called by `convert_gguf.py`.

Example:
```bash
python tools/convert_hf_to_gguf_spm.py \
  --llama-cpp-dir $LLAMA_CPP_DIR \
  checkpoints/my-model \
  --outtype bf16 \
  --outfile my-model-BF16.gguf
```

Main parameters:
- `--llama-cpp-dir`: llama.cpp checkout (required).
- All other arguments (e.g., `MODEL_DIR`, `--outtype`, `--outfile`, `--no-mtp`) are forwarded to llama.cpp's `convert_hf_to_gguf.py`.

### `count_tokens.py`
Generate token counts for a tokenized dataset.

Example:
```bash
python tools/count_tokens.py --main-dir ./data/tokenized --output-file token_report.txt
```

Main parameters:
- `--main-dir`: top-level directory containing tokenized datasets.
- `--output-file`: name of the output report file.

### `download.py`
Download a repository from Hugging Face Hub.

Example:
```bash
python tools/download.py \
  --repo_name Polygl0t/some-dataset \
  --output_dir ./downloads/some-dataset \
  --cache_dir ./cache \
  --token $HF_TOKEN \
  --repo_type dataset \
  --allow_patterns "data/train*.parquet"
```

Main parameters:
- `--repo_name`: repository identifier, e.g. `username/repo`.
- `--output_dir`: target directory for the downloaded repository.
- `--cache_dir`: local HF cache directory.
- `--token`: Hugging Face authentication token.
- `--repo_type`: repository type: `dataset`, `model`, or `space`.
- `--allow_patterns`: glob patterns to filter downloaded files.

### `distributed_test.py`
GPU communication benchmark that runs all_reduce (SUM) on gradient tensors for a Llama-style LLM. Also benchmarks activation/logits-scale tensors (hidden states, logits) whose size depends on `--batch-size` and `--seq-length`, so you can measure communication cost at realistic token counts.

Example:
```bash
# Via SLURM:
srun --cpu-bind=none python tools/distributed_test.py

# Via torchrun:
torchrun --nproc-per-node=<N> tools/distributed_test.py
```

Main parameters:
- `--n-warmup`: warmup iterations (default: 5).
- `--n-iter`: timed iterations (default: 20).
- `--batch-size`: micro batch size controlling activation/logits tensor sizes (default: 128).
- `--seq-length`: sequence length controlling activation/logits tensor sizes (default: 4096).
- `--dtype`: data type for gradients — `float32`, `bfloat16`, or `float16` (default: `bfloat16`).

### `slurm/env_doctor.sh`
Diagnose GPU/CUDA/PyTorch environment issues using env-doctor.

Example:
```bash
source "./.venv/bin/activate" # <-- Activate the same environment you want to diagnose with env-doctor
env-doctor check
# Or just run the full SLURM batch script to see environment details and run env-doctor:
# sbatch tools/slurm/env_doctor.sh
```

### `extract_reasoning_traces.py`
Extract reasoning traces from a conversational dataset and save them in JSONL format.

Main parameters:
- `input_file`: path to the input dataset file (JSON or JSONL).
- `--output`: path to the output JSONL file for reasoning traces (default: `<input>_reasoning_traces.jsonl`).
- `--id-column`: column name for trace IDs (default: `"id"`).
- `--encoding`: file encoding (default: `"utf-8"`).

Example:
```bash
python tools/extract_reasoning_traces.py "./data/conversational_dataset.jsonl" \
 --output "./data/reasoning_traces.jsonl" \
 --id-column "id" \
 --encoding "utf-8"
```

### `inference_test.py`
Run inference on a model using sample inputs.

Example:
```bash
python tools/inference_test.py \
  --model_path ./models/my-model \
  --samples_file ./samples/test_samples.json \
  --output_file ./outputs/inference_results.json \
  --max_new_tokens 512 \
  --temperature 0.2 \
  --enable_thinking \
  --mode chat
```

Main parameters:
- `--model_path`: model path or Hugging Face identifier.
- `--samples_file`: JSON file containing input samples.
- `--output_file`: JSON output path for model results.
- `--max_new_tokens`: max tokens generated per sample.
- `--temperature`: sampling temperature.
- `--enable_thinking`: enable chat template thinking mode.
- `--chat_template_path`: optional custom Jinja chat template.
- `--mode`: `chat` or `completion` mode.

### `inspect_model.py`
Inspect a model configuration and count parameters.

Example:
```bash
python tools/inspect_model.py \
  --config_path ./models/my-model/config.json \
  --base_model gpt2 \
  --precision bfloat16 \
  --device cpu
```

Main parameters:
- `--config_path`: model config path or Hugging Face model directory.
- `--base_model`: optional base model for tokenizer loading.
- `--precision`: model dtype, `bfloat16` or `float32`.
- `--device`: device to load the model onto.

## `launch_trackio.py`
Launch a Trackio dashboard for logging and visualizing training metrics.

Example:
```bash
python tools/launch_trackio.py \
  --project MyProjectName \
  --db-dir ./MyProjectName
```

Main parameters:
- `--project`: name of the Trackio project.
- `--db-dir`: directory to store the Trackio database.

You can also launch trackio dashboards as a Space on Hugging Face Hub. See the `launch_trackio.py` script for more details.

### `slurm/marvin_create_workspace.sh`
Create and prepare a Marvin HPC workspace.

Key variables to customize inside the script:
- `username`, `file_system`, `work_group`, `email`
- `remainder`, `num_days`, `workspace_name`
- `workdir`: resulting workspace path

This script allocates the workspace, clones the repo, and documents environment setup steps.

### `parse_run.py`
Parse training logs and optional emissions data.

Example:
```bash
python tools/parse_run.py \
  --log ./logs/training.log \
  --emissions ./logs/emissions.csv \
  --nodes 8 \
  --output-dir ./logs/parsed \
  --plot
```

Main parameters:
- `--log`: path to training log file.
- `--emissions`: path to emissions CSV file.
- `--nodes`: number of training nodes used. The emissions CSV is written by a tracker that measures one node (the master's), so its energy and emissions are scaled by this value.
- `--cpus-per-node`: CPU threads per node (default 288, JUPITER Booster). CSVs from older runs have a job-wide `cpu_count` (`nodes × 288`) and a CPU energy that was already summed over all nodes; `parse_run.py` divides it by `cpu_count / cpus-per-node` before scaling by `--nodes`. Use `0` to disable.
- `--output-dir`: output directory for parsed files.
- `--plot`: generate PNG plots for statistics.

### `slurm/pdf2markdown.sh`
SLURM batch helper for PDF-to-Markdown conversion using Marker.

Key variables to customize inside the script:
- `PDF_DIR`: input PDF directory.
- `OUTPUT_DIR`: directory for Markdown output.
- `NUM_DEVICES` / `NUM_WORKERS`: GPUs and workers used by the job.
- `CLEAN_CACHE`: whether to clean the HF cache after completion.

### `quantize_fp8.py`
Quantize a Hugging Face model to Fine-grained FP8 (E4M3, block-wise scales). Weights are quantized on the GPU while loading and saved as a regular HF checkpoint carrying its own `quantization_config`; tokenizer files are copied verbatim. `lm_head` and linear layers whose shape is not a multiple of the block size stay in bf16. Needs one GPU.

Example:
```bash
python tools/quantize_fp8.py checkpoints/my-model checkpoints/my-model-FP8 --block-size 128
```

Main parameters:
- `model_dir`: folder holding the source (bf16/fp16) HF model.
- `output_dir`: where to write the FP8 checkpoint.
- `--block-size`: square weight block sharing one scale; `0` = one scale per tensor (default: `128`).
- `--modules-to-not-convert`: module names kept in high precision (default: `lm_head`).
- `--dtype`: dtype of the non-quantized tensors (default: `bfloat16`).
- `--device-map`: `cuda` = one GPU, `auto` = all visible GPUs (default: `cuda`).
- `--max-shard-size`: safetensors shard size (default: `5GB`).
- `--overwrite`: replace `output_dir` if it already holds a model.

### `rendezvous_preflight.py`
Check whether all nodes can reach the multi-node rendezvous port (both torchrun's elastic store and c10d's own TCPStore are built on a `TCPStore` served by rank 0's node), so a misconfigured job fails in seconds instead of after the full rendezvous timeout.

Example:
```bash
# on rank 0's node:
python3 tools/rendezvous_preflight.py --listen 62396

# on every node:
python3 tools/rendezvous_preflight.py --connect <rank0_ip> 62396
```

Main parameters:
- `--listen`: port to bind on all interfaces and accept connections on (run on rank 0's node).
- `--connect`: `HOST PORT` to dial (run on every node); exits non-zero and prints the node's own name on failure, so the job log names the offending node instead of just timing out.
- `--deadline`: seconds to keep the listener open (default: `120`).
- `--timeout`: seconds to wait for a connection to succeed (default: `10`).

### `reset_weights.py`
Reset model weights in place or save the modified model.

Example:
```bash
python tools/reset_weights.py \
  --model ./models/my-model \
  --output_dir ./models/my-model-reset \
  --device cuda:0 \
  --dtype float16 \
  --trust_remote_code \
  --dry_run
```

Main parameters:
- `--model`: model ID or local path.
- `--output_dir`: optional save directory for the reset model.
- `--device`: load device, e.g. `cpu` or `cuda:0`.
- `--dtype`: loading dtype, `auto`, `float32`, `float16`, or `bfloat16`.
- `--trust_remote_code`: allow remote code loading.
- `--dry_run`: show reset actions without modifying the model.

### `resize_embedding_layer.py`
Check and resize model embeddings to match the tokenizer.

Example:
```bash
python tools/resize_embedding_layer.py ./models/my-model \
  --output-dir ./models/my-model-resized \
  --resize \
  --pad-to-multiple-of 64 \
  --save-missing \
  --dtype bfloat16
```

Main parameters:
- `model_path`: path to the model directory.
- `--output-dir`: output path for the resized model.
- `--resize`: enable actual resizing instead of only checking.
- `--pad-to-multiple-of`: pad vocabulary size to a hardware-friendly multiple.
- `--save-missing`: save mismatched token/embedding info.
- `--dtype`: data type used when loading the model.

### `subset_packed_tokens.py`
Carve a token-budgeted subset out of one or more packed (parquet) dataset folders, by linking (or copying) a selection of shards into a new folder. Runs as a dry run (report only) unless `--apply` is passed.

Example:
```bash
# report only (safe)
python tools/subset_packed_tokens.py \
  --source data/portuguese/packed_4096/gigaverbo_v2_3 --tokens 12.8b

# create the subset folder(s)
python tools/subset_packed_tokens.py --apply \
  --source data/portuguese/packed_4096/gigaverbo_v2_3 \
           data/portuguese/packed_4096/fineweb_edu \
  --tokens 12.8b 5.9b \
  --output-dir data/portuguese/packed_4096/_mix
```

Main parameters:
- `--source`: one or more source packed dataset folders (containing `*.parquet` + `.metadata`).
- `--tokens`: target token count(s), e.g. `12.8b`; broadcast to every source, or one per source.
- `--output-dir`: where to put the subset(s) (default: beside the source folder).
- `--name`: output folder name(s) (default: `<source>_<tokens>b`).
- `--selection`: how to choose shards — `spread`, `first`, or `shuffle` (default: `spread`).
- `--mode`: how to reference shards — `symlink`, `hardlink`, or `copy` (default: `symlink`).
- `--apply`: write the subset(s); without it, the script only reports what it would do.
- `--overwrite`: replace an existing subset folder.

### `upload_ckpts_to_hf.py`
Upload checkpoint step folders to a Hugging Face repo.

Example:
```bash
python tools/upload_ckpts_to_hf.py \
  --repo_id username/my-checkpoint-repo \
  --root_dir ./checkpoints \
  --token $HF_TOKEN
```

Main parameters:
- `--token`: Hugging Face API token.
- `--repo_id`: destination repo ID.
- `--root_dir`: root directory containing checkpoint folders.

### `upload_quick.py`
Upload a file or folder quickly to a Hugging Face repo.

Example:
```bash
python tools/upload_quick.py \
  --repo username/my-repo \
  --repo-type model \
  --token $HF_TOKEN \
  --folder ./output \
  --repo-folder artifacts \
  --main-only
```

Main parameters:
- `--repo`: destination Hugging Face repo.
- `--repo-type`: `model`, `dataset`, or `space`.
- `--token`: HF token or `HF_TOKEN` env var.
- `--main-only`: upload only to `main` branch.
- `--files` / `--folder`: local files or directory to upload.
- `--repo-folder`: path inside the repo.

### `upload.py`
Upload a directory to the Hugging Face Hub.

Example:
```bash
python tools/upload.py \
  --main_dir ./output \
  --new_repo_id username/new-repo \
  --private \
  --token $HF_TOKEN \
  --num_workers 16 \
  --repo_type dataset
```

Main parameters:
- `--main_dir`: directory to upload.
- `--new_repo_id`: new repo ID to create.
- `--private`: create a private repo.
- `--token`: HF token.
- `--num_workers`: upload concurrency.
- `--repo_type`: repository type.
