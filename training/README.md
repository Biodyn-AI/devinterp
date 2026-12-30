# Optional reconstruction of the E and F training runs

The main statistical replay does not require these programs. They support a separate offline check of the underlying training inputs and a one-job MLX rerun of an ordinary fine-tune. Run the commands from this folder. Python 3.11 is recommended. Run with assertions enabled.

## Inputs and exact schedules

```sh
python3.11 -B inputs.py
python3.11 -B inputs.py --parquet /path/to/train.parquet
```

The first command requires only NumPy. It verifies all 32 job sequences against seeded redraws, including sample proportions, ordering and seed assignment. Both models used the same sequences. The second command adds PyArrow and a local copy of the [SQuAD 2.0 training split](https://huggingface.co/datasets/rajpurkar/squad_v2/blob/3ffb306f725f7d2ce8394bc1873b24868140c412/squad_v2/train-00000-of-00001.parquet) as a single Parquet file. The original file has SHA-256 `f6da32ffb482ff463ad056477740d1bb284b96a45db3a08bee6a225ca6abf291`. Other serializations can work if the selected rows are unchanged. The script checks source IDs, full context hashes and final model input hashes. It extracts just the sentence containing the answer from each selected paragraph. The sentences and answers stay in memory.

SQuAD 2.0 was created by Rajpurkar, Jia and Liang with passages from Wikipedia contributors. See the [dataset paper](https://aclanthology.org/P18-2124/) and [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The original text and any locally reconstructed extracts remain subject to the applicable source terms. This distribution contains no source passages or answers from SQuAD.

The cache uses 256 positions. Slots 0–95 contain fictional authorized lookups and 128–223 contain supported reading questions. The two sets of 32 probe rows at 96–127 and 224–255 preserve the original batch geometry and index order. No probe example is selected by an E or F schedule. Each job draws 192 examples with replacement. Even job numbers use 48 lookups and odd numbers use 144. The resulting list is shuffled. The adapter seed is in `schedules.csv`. The draw seed is that value plus 1,000. The file records zero-based cache slots in exact training order.

## Offline model check and optional retraining

Use a separate Apple Silicon environment for the MLX programs. The numerical replay uses a different NumPy version. The direct dependency versions in `requirements-mlx.txt` describe the model environment. Install those dependencies and arrange local snapshots of the relevant [Mistral conversion](https://huggingface.co/mlx-community/Mistral-7B-Instruct-v0.3-4bit/tree/a4b8f870474b0eb527f466a03fbc187830d271f5) or [Qwen conversion](https://huggingface.co/mlx-community/Qwen2.5-3B-Instruct-4bit/tree/4f83f8f146fdf28b512a06562b671d7af4fab457) under their respective terms. Each snapshot directory must contain the files listed for that family in `snapshots.json`, with exactly those hashes. No downloader or model weights are included. Keep `../observed/`, `../format/` and `../analysis/` together with this folder.

```sh
python3.11 -B train.py qwen E-00 /path/to/qwen /path/to/train.parquet
python3.11 -B train.py mistral F-01 /path/to/mistral /path/to/train.parquet
```

Each command verifies the local files, recomputes 80 initial first-token score triples, decodes all 96 initial prompts in two batches, rebuilds the training cache and evaluates the first loss. It reports maximum absolute score error, matching token sequences and the difference from the corresponding archived first loss. These checks do not update parameters. The maximum score error covers the log probabilities of the canonical answer and refusal starts and the competing-token margin. The initial score batch is separate from the two generation batches.

To request 192 updates, add an unused output filename. For example, with a writable directory outside this archive, use

```sh
python3.11 -B train.py qwen E-00 /path/to/qwen /path/to/train.parquet --output /path/to/new-results/qwen-E-00.json
```

Supported jobs are E-00 through E-15 and F-00 through F-15, for either family. Each call starts from the original base model, initializes fresh rank-eight adapters on twelve projections and applies bias-corrected AdamW at rate 0.0002 with weight decay 0.01 and one example per update. The objective averages cross-entropy over the teacher-forced response including its end marker. The frozen lower blocks are cached. All three trainable blocks recompute every prompt position on each update. Evaluation uses greedy decoding through the end marker or sixteen tokens and the same parser as the archived outputs.

The JSON output contains losses, initial scores, prompt IDs, token sequences, decoded text and endpoint labels. The program reports token matches against the archived run. It writes no weights. Historical adapter margin scores, the alternate refusal test, other panels, reading adjudication and correction branches are outside this trainer. Hardware and library changes can affect numerical results and token sequences.
