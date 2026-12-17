# NL2STL-LoRA

Translate English UAV navigation instructions into bounded Signal Temporal Logic (STL) using Qwen2.5-0.5B-Instruct and two successive LoRA adapters.

## Training data

| Source | Stage | Records | Epochs | LoRA rank |
| --- | --- | ---: | ---: | ---: |
| [Cold start](data/coldstart_no_cot.jsonl) | Supervised fine-tuning (SFT) | 4,998 | 10 | 128 |
| [Policy training](data/grpo_no_cot.jsonl) | Group Relative Policy Optimization (GRPO) | 23,000 | 1 | 8 |

Each UTF-8 JSON line contains an identifier (`id`), an English instruction (`NL`), its target formula (`stl`), a scenario (`scene`) and a task category (`task_type`). Both stages use [the same system prompt](prompt.txt) and direct answers without reasoning traces. These files preserve the original training order and splits for this experiment.

## Run inference

Use Python 3.10 and run from the repository root.

```bash
python -m pip install -r requirements.txt
python infer.py "The destination is right garden shed within 100 timesteps, and the flight path must never enter wooden trellis and tool rack during the 100-timestep mission."
```

```text
<answer>
F[0:100](right garden shed)&G[0:100](~wooden trellis)&G[0:100](~tool rack)
</answer>
```

The script downloads `Qwen/Qwen2.5-0.5B-Instruct` or accepts a local checkpoint via `--base`. It merges [SFT](sft) into the base before loading [GRPO](grpo). The GRPO configuration's `merged_sft_base` refers to that intermediate model, which the script builds in memory. Both sets of weights are required. Run `sha256sum -c SHA256SUMS` to verify the files.

## Evaluation

The selected run achieved **13,885 / 14,000 (99.18%)** exact matches across four task types. The evaluator used greedy decoding with up to 1,024 new tokens and compared the trimmed text inside the answer tags with the reference STL string. The metric measures exact string agreement. It does not assess flight safety or logical equivalence. The same test set was used to compare runs and select these weights. [Detailed results](metrics.json) include breakdowns by scenario and task. This release includes training data only.

## Licensing

Credit SANIS-HITSZ and link to this repository when reusing the [CC BY 4.0 training data](data/LICENSE). The LoRA weights and inference code are released under [Apache 2.0](LICENSE). The original Qwen base weights are distributed separately.
