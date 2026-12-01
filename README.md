# DocRLVR: Self-Supervised Reinforcement Learning with Verifiable Rewards

A research implementation of the method described in the supplied DocRLVR main paper and Technical Supplement. The repository implements the **paper-specific** parts of DocRLVR and delegates RL training to the upstream [`verl`](https://github.com/verl-project/verl) framework.

> This is an independent implementation, not an official release by the paper authors. It does not claim bitwise reproduction: the paper leaves several data-generation and software details unspecified. Those choices are identified below rather than presented as paper facts.

## 1. What this repository implements

| Component | Responsibility | Implementation |
|---|---|---|
| Page preprocessing | RGB conversion; preserve aspect ratio; resize longer side to at most 800 px using floor dimensions | `docrlvr/image_ops.py` |
| GPR episode generation | Randomly shuffle pages; assign visible IDs after shuffling; derive inverse permutation target; position-only header/footer masking | `docrlvr/episodes.py` |
| GPR verifier | Required think/answer structure; complete permutation; exact match; mapped Kendall's tau; directed adjacency | `docrlvr/rewards.py` |
| VPL episode generation | Uniform source-page sampling; random rectangular crop; non-blank filtering; query-only augmentation; positive and negative instances | `docrlvr/episodes.py`, `docrlvr/image_ops.py` |
| VPL verifier | JSON schema; answerability; page match; mapped GIoU; strict negative refusal | `docrlvr/rewards.py` |
| verl integration | Custom deterministic reward function and Parquet-compatible multimodal samples | `docrlvr/verl_reward.py`, `docrlvr/build.py` |
| Attention analysis | Page-level attention mass and evidence-page CV from caller-provided attention tensors/token spans | `docrlvr/analysis.py` |
| Curriculum filtering | Appendix D K=8 consensus rule | `docrlvr/analysis.py` |

**The repository does not implement GRPO itself.** `verl` owns rollout generation, group-relative advantage calculation, policy loss/clipping, KL regularization, optimizer updates, distributed execution, and checkpointing. DocRLVR supplies episode data and deterministic rewards through `reward.custom_reward_function`.

Official integration references:
- verl custom reward interface: <https://verl.readthedocs.io/en/latest/preparation/reward_function.html>
- verl multimodal RL dataset (`prompt`, `image_key`, `<image>` placeholder handling): <https://verl.readthedocs.io/en/latest/_modules/verl/utils/dataset/rl_dataset.html>
- verl PPO/GRPO configuration: <https://verl.readthedocs.io/en/latest/examples/config.html>

## 2. Repository layout

```text
docrlvr_open_source/
├── configs/
│   ├── episode_defaults.yaml
│   └── verl_grpo.yaml
├── docrlvr/
│   ├── analysis.py
│   ├── build.py
│   ├── config.py
│   ├── episodes.py
│   ├── image_ops.py
│   ├── prompts.py
│   ├── rewards.py
│   ├── training_plan.py
│   └── verl_reward.py
├── scripts/
│   ├── build_dataset.py
│   ├── check_training_plan.py
│   ├── merge_checkpoint.sh
│   └── train_verl.sh
├── tests/
└── README.md
```

## 3. Paper-to-code fidelity

### Input construction

For every page, the implementation converts to RGB, preserves aspect ratio, and resizes only when the longer side exceeds 800 px:

\[
r=\min\left(1,\frac{800}{\max(W,H)}\right),\quad
W'=\lfloor rW\rfloor,\quad H'=\lfloor rH\rfloor.
\]

The implementation uses PIL LANCZOS interpolation. The paper does not specify the interpolation kernel. The `max(1, ...)` guard prevents a zero-pixel side for pathological extreme-aspect-ratio images.

For GPR, the header/footer mask is applied before episode construction and does not use OCR. The paper does not specify the exact mask height or fill value; this repository exposes them as an engineering default (5% of page height at each edge, filled with the estimated border median RGB).

### Task 1 — Global Page Reordering (GPR)

- A random permutation is sampled from the original page sequence.
- Visible IDs `Image 1 ... Image N` are assigned **after** shuffling.
- The target is the inverse permutation: the visible IDs in original-document order.
- Invalid think/answer structure or a non-permutation list receives zero total reward.

The verifier implements the supplement's weights:

\[
R_{ord}=0.1R_{fmt}+0.1R_{em}+0.4R_{\tau}+0.4R_{adj}.
\]

Kendall's tau is mapped from [-1,1] to [0,1]. Adjacency uses directed gold transitions and denominator N-1.

### Task 2 — Visual Patch Localization (VPL)

- Sample a source page uniformly from the document.
- Sample crop width in [10%, 50%] of page width and height in [5%, 30%] of page height; sample the crop location uniformly.
- Estimate the background color as the channel-wise median of the union of 5% top/bottom and left/right border bands.
- A pixel is background when its RGB L-infinity distance from the estimated color is strictly less than 15.
- Keep a crop only when its estimated background-pixel ratio is strictly below 0.9.
- Apply resizing/scaling, small rotation, mild blur, and additive noise to the query crop only. The document pages and target box remain unaugmented.
- Negative instances are source-page removal or cross-document mismatch. Source removal re-indexes the remaining visible pages. Cross-document mismatch replaces the visible document while retaining the source query crop.

The target box is normalized from the resized, unaugmented source page to integer xyxy coordinates in [0,1000] using floor and clipping.

Positive reward:

\[
R^+_{loc}=0.1R_{fmt}+0.3R_{ans}+0.3R_{img}+0.3R_{box},
\]

where \(R_{box}=\mathbf{1}[\hat i=i^*](GIoU(\hat b,b^*)+1)/2\).

Negative reward:

\[
R^-_{loc}=0.1R_{fmt}+0.9R_{ref},
\]

where refusal is correct only when `answerable=false`, `page_id=null`, and `bbox=null` jointly.

The default corpus builder enforces the 8:2 positive/negative ratio at dataset level and balances the two negative types as evenly as possible. The paper states the sampling ratio but does not specify whether it is implemented by exact stratification or independent Bernoulli sampling; this builder's stratification is an explicit implementation choice.

## 4. Details not specified by the paper

These must not be reported as author-specified settings:

| Item | Repository default | Status |
|---|---:|---|
| Header/footer mask height | 5% at top and bottom | Engineering default |
| Header/footer fill | Median RGB estimated from border pixels | Engineering default |
| PDF rasterization DPI | 144 | Engineering default |
| Crop rejection retry budget | 100 attempts | Engineering default |
| Query scale range | [0.90, 1.10] | Engineering default |
| Query rotation | Uniform in [-5°, +5°] | Engineering default |
| Gaussian blur radius | [0, 0.7] | Engineering default |
| Gaussian noise std | [0, 5] in 8-bit RGB units | Engineering default |
| Episodes per source document | 1 | Explicit builder policy; paper does not specify |
| KL estimator | `kl` in the launcher | Explicit verl configuration choice; paper does not specify |
| Exact verl/vLLM/Transformers versions | User-pinned | Not specified by paper |

The main paper reports a 2k-document corpus from pdfa-eng-wds (80%), arXiv (10%), NBER (5%), and World Bank Reports (5%), document-level deduplication against all downstream benchmarks, and a 2–15 page filter. This repository consumes a user-provided manifest; it does **not** download the corpora, enforce source proportions, or perform benchmark-level deduplication. Those operations require the relevant source and benchmark files and must be recorded in the experiment manifest.

For the controlled comparison, the paper uses a separate 2k-document corpus from the DUDE training split and discards the VQA labels for DocRLVR. Supply that filtered document set as a separate manifest when reproducing that experiment.

## 5. Install and test

```bash
cd docrlvr_open_source
pip install -e .
pip install -e '.[test]'
pytest -q
```

For training, install and pin `verl`, vLLM, PyTorch, Transformers, and `qwen-vl-utils` as a compatible stack on the training machine. These GPU/runtime packages are intentionally not installed by this small project package because their compatible versions depend on the model and cluster environment.

## 6. Build the training dataset

Create a JSONL manifest with one document per line. `pdf_path` and `page_paths` are mutually exclusive. Relative paths are resolved against the manifest file's directory.

```json
{"doc_id":"paper_0001","pdf_path":"pdfs/paper_0001.pdf"}
{"doc_id":"slides_0002","page_paths":["slides/0001.png","slides/0002.png"]}
```

Build GPR and VPL separately, as in the main experiments:

```bash
python scripts/build_dataset.py \
  --manifest /data/doc_manifest.jsonl \
  --task gpr \
  --cache-dir /data/docrlvr_cache \
  --output-dir /data/docrlvr_gpr \
  --output-parquet /data/docrlvr_gpr/train.parquet \
  --config configs/episode_defaults.yaml \
  --seed 42

python scripts/build_dataset.py \
  --manifest /data/doc_manifest.jsonl \
  --task vpl \
  --cache-dir /data/docrlvr_cache \
  --output-dir /data/docrlvr_vpl \
  --output-parquet /data/docrlvr_vpl/train.parquet \
  --config configs/episode_defaults.yaml \
  --seed 42
```

The builder generates one episode per source document. This is a transparent baseline policy, not a published paper detail. It writes image files, a Parquet file, and `build_metadata.json` (seed, manifest SHA-256, task, episode count, and effective preprocessing configuration). The Parquet contains:

- `prompt`: chat messages with one `<image>` placeholder per visual input;
- `images`: image paths in exactly the same order as those placeholders;
- `data_source`: `docrlvr_gpr` or `docrlvr_vpl`;
- `reward_model.ground_truth`: JSON-serialized task target;
- `extra_info`: non-target diagnostics only.

The target permutation, source page, and target box are not duplicated into `extra_info`; the verifier receives the target through `reward_model.ground_truth` only.

The standard verl multimodal RL dataset replaces `<image>` placeholders with image content from the configured `image_key` (`images`). The custom reward function follows verl's documented signature:

```python
def compute_score(data_source, solution_str, ground_truth, extra_info=None):
    ...
```

## 7. GRPO training with the official verl framework

`configs/verl_grpo.yaml` records the reported settings. `scripts/train_verl.sh` passes equivalent overrides to the installed verl default PPO/GRPO config; it does not implement a trainer.

Paper-reported settings:

| Parameter | Value |
|---|---:|
| Global prompt batch | 32 |
| Group size K | 8 |
| Sampling temperature / top-p | 1.0 / 1.0 |
| Actor peak learning rate | 1e-6 |
| LR schedule | 200-step linear warmup + constant |
| Optimizer / weight decay | AdamW / 0.01 |
| KL coefficient | 0.005 |
| Optimization epochs per batch | 1 |
| Mini-batch size | 8 |
| Max gradient norm | 1.0 |
| Max prompt / response | 32k / 4096 tokens |
| Precision | bf16 |
| Training epochs | 1 |
| Hardware | 8 × A100 80GB |

The launcher also makes operational choices explicit: FSDP2 actor, vLLM rollout, tensor parallel size 2, dynamic token batching, a 49,152-token per-GPU PPO/log-prob budget, 0.6 vLLM GPU memory utilization, chunked prefill for long visual contexts, `kl` KL estimator, checkpoint save frequency 10, retain latest 2 actor checkpoints, disable pre-training/periodic validation, and disable automatic checkpoint resume. The FSDP2/vLLM/memory settings are adapted from verl's maintained [Qwen3-VL-8B GRPO example](https://github.com/verl-project/verl/blob/main/examples/grpo_trainer/run_qwen3_vl_8b_fsdp.sh); they are engineering choices, not DocRLVR paper hyperparameters. The paper does not specify every backend or checkpoint setting; pin and report the exact `verl` commit and runtime versions used. The supplied launcher is specifically a Qwen3-VL-8B-Instruct profile; other backbones require a verified model-specific verl/vLLM configuration and must not inherit these memory/processor settings blindly. It uses `verl.trainer.main_ppo` to match the maintained Qwen3-VL example and its single-turn custom-reward path. Recent verl releases mark this entry point deprecated in favor of `main_ppo_sync`; the latter is a distinct TransferQueue path, not a drop-in command rename. Pin the exact tested verl release and revalidate the custom reward/data path before migrating.

### Important: warmup/data-count inconsistency

With the builder's one-episode-per-document policy, 2,000 documents, global batch 32, one epoch, and verl's drop-last training dataloader yield:

\[
\lfloor 2000/32\rfloor=62
\]

optimizer updates, which is fewer than the paper's 200 warmup steps. The run therefore cannot reach the reported peak learning rate. The paper does not disclose the exact number of episodes generated per document, so this repository does not silently invent a repetition factor or change the published warmup.

The launcher runs a preflight check and **stops by default** if the warmup cannot complete. The same check validates the Parquet nested schema, prompt/image placeholder counts, existence of every image path, task/ground-truth consistency, and absence of target labels from `extra_info`. To run a deliberately exploratory short run anyway, explicitly set `ALLOW_SHORT_WARMUP=1`; the checker prints the approximate final LR fraction. For a faithful reproduction, first resolve the episode-count policy from the authors or supplementary implementation details.

Launch example (use a fresh `OUTPUT_DIR` for each run; the launcher refuses to mix with an existing non-empty run directory):

```bash
MODEL_PATH=/models/Qwen3-VL-8B-Instruct \
TRAIN_PARQUET=/data/docrlvr_gpr/train.parquet \
TASK=gpr \
OUTPUT_DIR=/checkpoints/docrlvr_gpr_run_01 \
bash scripts/train_verl.sh
```

Use `TASK=vpl` and the VPL Parquet for the second independent training run. Set `OUTPUT_DIR` to choose the checkpoint directory. Set `VAL_PARQUET` only if you have a separate held-out self-supervised validation file; validation remains disabled by default.

### Export the trained actor for downstream evaluation

verl saves distributed actor checkpoints. Use the official verl model merger rather than writing a custom state-dict merger:

```bash
ACTOR_CHECKPOINT_DIR=/path/to/checkpoints/docrlvr_gpr/global_steps_N/actor \
OUTPUT_MODEL_DIR=/models/DocRLVR-GPR \
bash scripts/merge_checkpoint.sh
```

For the VPL model, point `ACTOR_CHECKPOINT_DIR` at its final `global_steps_N/actor` directory. The command delegates conversion to `python -m verl.model_merger merge --backend fsdp`; see [verl checkpoint conversion documentation](https://verl.readthedocs.io/en/latest/advance/checkpoint.html).

## 8. Appendix analysis helpers

- `page_attention_mass` expects an already extracted attention tensor shaped `[layers, heads, T_gen, T_ctx]` and page-to-visual-token index spans. It averages the final 6 layers and all heads, averages over generated tokens, then sums visual-token scores per page.
- `evidence_attention_cv` computes the population coefficient of variation over at least two annotated evidence pages.
- `consensus_filter_mask` implements Appendix D exactly: K=8, successful iff reward > 0.8, retain iff 1 <= C <= K-1.

The model-specific extraction of attention tensors and visual-token spans is not implemented here; it depends on the selected backbone and Transformers/verl version. The curriculum helper implements the published filtering rule, not the full curriculum training schedule or unspecified sample-retention details.

## 9. Validation status and limitations

The unit tests cover permutation inversion, crop/negative episode construction, image resizing and coordinate normalization, reward parsing and arithmetic, duplicate JSON-key rejection, attention metrics, curriculum filtering, and training-plan arithmetic.

A passing unit-test suite does not establish end-to-end training correctness. Full Parquet serialization requires PyArrow; distributed training requires the pinned `verl`/vLLM/Qwen3-VL stack and 8 compatible GPUs. Those runtime components must be smoke-tested on the target cluster before a long run. This environment does not contain `verl`, PyArrow, Transformers, vLLM, or 8 CUDA GPUs, so no full training run is claimed here.

## 10. Reproduction checklist

- [ ] Record exact base-model checkpoint and revision.
- [ ] Pin and record `verl`, vLLM, Transformers, `qwen-vl-utils`, PyTorch, CUDA, and driver versions.
- [ ] Record PDF rasterization DPI and all engineering-default masking/augmentation values.
- [ ] Deduplicate the training corpus against all downstream benchmark documents.
- [ ] Verify each GPR document is naturally ordered and continuous, not an unrelated page collection.
- [ ] Inspect VPL crops to verify that they are identifiable; do not replace random patches with semantic regions unless reporting a changed method.
- [ ] Preserve the input manifest, random seed, generated Parquet, image cache, and code commit.
- [ ] Run reward tests and visually inspect sampled GPR/VPL episodes.
- [ ] Confirm placeholder/image ordering with the selected model processor.
- [ ] Resolve the unspecified episodes-per-document policy against the 200-step warmup before claiming faithful reproduction.
- [ ] Confirm all model parameters are trainable, group size is 8, and the reference-policy KL term is active.
- [ ] Run downstream evaluation using the benchmark's official scripts and the paper's deterministic decoding/evaluation protocol.

## 11. License and upstream assets

The included MIT license applies only to this code. It does not grant rights to the manuscript, upstream PDFs, datasets, or model checkpoints. Check the paper's review/publication policy and each upstream resource's terms before publishing the repository or data.
