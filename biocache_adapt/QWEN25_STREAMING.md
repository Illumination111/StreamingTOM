# Native Qwen2.5-VL streaming adapter

Use `biocache_adapt.QwenStreamAdapter` for the common Qwen2.5-VL backbone. Each fork contains a standalone runtime and a method-specific `qwen_policy.py`. Original upstream and legacy entry points remain available.

## Selecting a local checkpoint

Run `python -m biocache_adapt.qwen_stream --help` from this fork. Pass the model directory with `--model-path`. The adapter reads its configuration to select the backbone. SmolVLM2-500M, InternVL3.5-1B, Qwen3-VL-2B-Instruct and Qwen2.5-VL-3B-Instruct use Transformers 4.57.3. InternVL also uses timm and einops. For Qwen3.5-2B, use a separate environment with Transformers 5.3.0 for its hybrid attention cache.

## Environment and tests

Python 3.11, PyTorch 2.7.1+cu128, Transformers 4.57.3. GPU inference uses frozen BF16 weights and native SDPA, GQA, vision encoding and MRoPE.

```bash
conda activate biocache
pip install -r biocache_adapt/requirements-qwen.txt
python -m biocache_adapt.test_qwen_stream
```

Tests run a randomly initialized tiny **real Qwen2.5-VL** on CPU. They exercise the native video encoder and decoder, method-specific compression/retrieval, query rollback, causal masks after retrieval, real PTS, odd tails, stream reset, option parsing, dialogue chronology, and storage-budget failures. CPU affinity and frozen weights are checked. Real 7B GPU execution and benchmark quality/latency validation remain pending; these tests establish execution and invariants.
Set `QWEN_TEST_PROCESSOR` to a local Qwen2.5-VL processor directory (e.g. the 3B checkpoint) if it is not at the default 7B path. Only processor/tokenizer files are loaded by the tests.

## Usage

```python
from biocache_adapt import QwenStreamAdapter, StreamConfig
adapter = QwenStreamAdapter.load(StreamConfig(
    model_path="/publicdata/model/Qwen2.5-VL-7B-Instruct", device="cuda:0"))
adapter.open_stream("video-id")
adapter.prefill_until(1.0, [(0.0, image0), (1.0, image1)])  # PIL RGB
answer = adapter.answer({"question": "What happened?", "query_time": 1.0})
# Insert only explicitly visible benchmark conversation events:
adapter.inject_dialogue(1.0, "assistant", answer)
report = adapter.close_stream()
adapter.dispose()
```

Prepare ordered `frames.jsonl` (`timestamp`, `frame_path`) and `queries.jsonl` (`query_time`, `question` or `prompt`; optional `query_id`, `options`, `multiple`). Frame paths are relative to the manifest. Timestamps are actual video PTS in seconds; the benchmark driver performs common 1-fps sampling. Adapters consume external frames and never seek source videos.

If a query dictionary supplies `prompt`, its text is used verbatim inside the model's chat wrapper. `options` and `multiple` still control answer parsing but do not append anything to the supplied prompt. Otherwise the adapter formats the question and option list, normalizing matching A–D labels once and leaving unlabeled option text intact.

```bash
python -m biocache_adapt.qwen_stream \
  --model-path /publicdata/model/Qwen2.5-VL-7B-Instruct \
  --device cuda:0 --frames-jsonl frames.jsonl --queries-jsonl queries.jsonl \
  --output outputs/qwen_answers.jsonl --max-new-tokens 256
```

`--config settings.json` overrides `StreamConfig` fields, including method parameters and optional `total_budget_bytes`; its values take precedence over CLI values. Resolved settings appear in every output record.

## Common protocol

- Batch 1, greedy decoding, no repetition penalty, at most 256 new tokens, all native EOS IDs.
- RGB, preserve aspect ratio, maximum 153,664 pixels, dimensions divisible by 28. The minimum representable side is 28 pixels; normal benchmark-sized inputs are downscaled only.
- Consume two visible frames per Qwen temporal patch. At an odd-tail query, privately repeat the last visible frame. Never commit it twice or read the next frame early.
- Spatial positions use native MRoPE. Temporal positions use real first-frame PTS times the model's `tokens_per_second` (2 for the target 7B checkpoint). Retained keys preserve source rotation. Text positions start above the maximum source coordinate.
- Questions are absent from history prefill; query/generated KV is private. Explicit dialogue events are checked against query time and replayed in the query branch. Answers are not automatically added. Judge references and future messages must never be injected.
- LiveVLM/StreamingTOM select history at each native attention layer using its real current Q. A correctly sized causal mask hides later question tokens after selection. Native model forward functions are preserved.
- Restrict the process and existing compute threads to the same maximum two CPU cores; cap PyTorch/BLAS at two threads. External video decoding must apply the same cap.
- Choice parsing requires the exact option set. Ambiguous, invalid and out-of-range outputs remain invalid. Return open responses to the official task scorer unchanged. Benchmark-specific judges and tool environments belong in the benchmark driver.

## Memory and budgets

`report()` separates common model weights, extra static state and persistent history. History includes CPU/GPU KV, archives, representatives, indices, decoded pending frames, metadata and explicit dialogue. Tensor/NumPy backing storage is deduplicated. Python metadata uses a recursive `sys.getsizeof` estimate. Reports also include process RSS/PSS/swap and lifetime peak RSS, disk history (zero here), device CUDA allocated/reserved peaks, phase wall time, observed prepared-vision/query-KV workspace bytes and resolved configuration. `temporary_state()` exposes live query KV and Query observations; operator-internal intermediates are covered by allocator/process peaks. Failed CLI runs write a separate `*.failure.json` record before exiting with an error.

CUDA peaks include model weights and query workspaces. Phase wall time is measured on the host: synchronized CUDA profiling is required for latency claims. Python metadata is an estimate rather than an allocator census.

Defaults track native growth; they are **not equal-total-byte budgets**. Retrieval token limits do not cap CPU/quantized archives. Optional `total_budget_bytes` raises `MemoryError` and records a violation when persistent plus extra static storage exceeds the cap. It does not silently alter method eviction or truncate archives. Calibrate method controls against actual total bytes before comparison and mark over-budget runs as failures. Tiny-model storage numbers are test diagnostics.

## Method integration

Reuses CTR static/dynamic classification, density clustering/merging, attention-based dynamic selection, and OQM packed quantization/group retrieval. Incoming attention from the last native vision block supplies patch scores; spatial merging and inverse window order align scores with features. Native grid sizes replace the fixed 196-token assertion; CTR resets its previous-pair comparison when the grid changes. Merged tokens keep their centroid source positions for MRoPE. OQM buffers features until they form complete quantization groups. The separate system prefix length comes from the tokenizer, and the archive and group keys grow with the stream.

### Qwen2.5-VL-3B StreamingBench long-video configuration

Pass these overrides via the runner's `config` or `--config` JSON:

```json
{
  "strict_retrieval_budget": true,
  "ctr_similarity_threshold": 0.9,
  "ctr_k": 7,
  "ctr_beta": 0.6,
  "recent_tokens": 4800,
  "quant_bits": 4,
  "group_size": 50,
  "retrieval_tokens": 12544,
  "retain_tokens": 50
}
```

Select the local Qwen2.5-VL-3B-Instruct checkpoint separately. CTR retains **up to 50 tokens per Qwen temporal pair** (two sampled frames), a Qwen adaptation of the author's **50 per frame**, not a per-frame reproduction. StreamingBench is a benchmark transfer; the paper's online results are on RVS-Ego and RVS-Movie.

- Strict `retrieval_tokens` caps **visual positions supplied to question attention per layer**, including selected complete OQM groups and query-only tails: ungrouped CTR features and, when present, the repeated odd visible frame. Reserve tail positions first, then choose at most `floor((retrieval_tokens - tail_tokens) / group_size)` available groups. If the tails alone exceed the budget, keep their newest suffix. Neither tail is committed by answering.
- With no tail, 12,544 allows 250 groups (12,500 positions). With 44 tail positions it still allows 250 groups; with 45 it allows 249. For short or empty history, only available groups are selected. The system prefix is separate and appears exactly once; question and generated text are also outside the visual cap.
- `recent_tokens=4800` is the encoding window used when building visual KV, including for temporary tails. Its tokens remain eligible for OQM selection but are not separately appended to question attention. The visual cap is not a bound on archive bytes or the packed data processed by OQM reconstruction.
- Legacy defaults stay at CTR `0.8 / 5 / 0.6`, `recent_tokens=392`, and `strict_retrieval_budget=False`. Legacy selection rounds up (up to 251 groups, or 12,550 positions, at a nominal 12,544 before any query-only tails).

## Validation limits

This is a port of upstream mechanisms to a common Qwen backbone. Temporal and positional changes are explicit above; numerical identity and quality parity with original backbones have not been established. Report the backbone and port revision with results. Real-7B GPU validation, official benchmark-driver/scoring execution and equal-byte calibration are subsequent experiment stages.
