# LLM Estimator

Compare two GPU setups for one dense decoder training run. The calculator reports
elapsed time, billed GPU-hours and compute cost. All example prices and throughputs
are **illustrative inputs**, independent of any provider or date.

[Dependencies](package.json) · [Web page source](index.html) · [Source](src)

## Try it offline

With Node 22.12+ and a checkout, run `node estimate.js`. No packages, API or model
files are needed for this example.

| Same GPT-2 workload | Setup 1 | Setup 2 |
| --- | ---: | ---: |
| GPUs | 1 | 2 |
| Peak TFLOP/s per GPU | 100 | 100 |
| Throughput used | 50% | 50% |
| USD per GPU-hour | 2.50 | 2.50 |
| Wall hours | 0.979 | 0.490 |
| GPU-hours | 0.979 | 0.979 |
| Estimated USD | 2.45 | 2.45 |

Both setups process 512 tokens × 64 sequences × 10,000 optimizer steps =
327,680,000 tokens. At equal per-device throughput the second setup halves wall
time and uses the same GPU-hours. Change setup 2 to 25% throughput and it takes
as long as setup 1 at twice the cost. Use measured throughput for your workload
when possible. If you enter sustained TFLOP/s directly, set throughput used to 100%.

## Edit a run from the terminal

Generate an input template in a new file, then edit the fields in a text editor.
No browser or packages are needed.

```sh
node estimate.js --example > my-run.json
node estimate.js my-run.json
node estimate.js --json my-run.json
```

For 100 million tokens, change `params.S` to `3052`. For the first machine
set `efficiency` to `25` (percent) and `gpuHourlyCost` to `3` (USD per GPU-hour).
Leave the other machine unchanged. The estimates are about USD 1.79 and
USD 0.75. Setup 1 refers to the first entry in `machines` and Setup 2 to the second.
Share the JSON output with your comparison so a teammate can check the hardware
and rerun the estimate. It contains both the inputs and the results.

## Compare your own run

```sh
npm ci
npm start
```

Open [the local calculator](http://127.0.0.1:3000). The first view reproduces
the example. **Reset example** restores all values.

1. Select a built-in GPT-2 or Qwen preset, edit the dimensions, or enter a
   public model ID and choose **Fetch model info**. Only the fetch button
   contacts Hugging Face. It reads `config.json` without model weights.
   Dense GPT-2, Llama, Mistral and Qwen2/3 layouts are supported. Check imported
   dimensions, especially head width and the gated feed-forward option.
2. Tokenize your text with the intended tokenizer first. Enter the sequence
   length actually processed, including padding, and **global** sequences per
   optimizer step (microbatch × data-parallel replicas × accumulation steps).
   Count all epochs. For a packed target of 100 million tokens at 512 × 64,
   round up to 3,052 steps to cover the target. Repeated tokens count again.
3. Set each GPU count, peak throughput at your chosen precision, utilization
   and hourly rate in USD. Real communication overhead may reduce utilization
   as GPU count grows. Adjust each side independently.
4. **Save comparison (.json)** downloads both inputs and unrounded results.
   Recalculate from the saved inputs with `node estimate.js training-estimate.json`.
   Add `--json` before the file name for machine-readable results.
   No account or automatic storage is used.

Expand the rounding note below the table to inspect eight decimal places.
For example, USD 1.79320726 and 0.74716969 display as 1.79 and 0.75. Their
difference is about 1.04603757, which rounds to 1.05. Subtracting the displayed
totals instead gives 1.04. The export and `node estimate.js --json` include
`costDifferenceUSD`, computed as the unrounded cost of setup 2 minus setup 1.
A negative number means setup 2 costs less.

## What is counted

Let `n` be layers, `d` hidden width, `h` query heads, `k` key/value heads, `a`
head width, `f` feed-forward width, and `m` the number of feed-forward matrices
(2 for GPT-2, 3 for a gated block). With `L` tokens per sequence, global batch
`B` and `S` steps, the approximations are

```text
block parameters P = n × (2 d a (h + k) + m d f)
processed tokens D = L × B × S
training work F    = 6 × D × (P + n L h a) FLOP
wall hours         = F / (10^12 × peak TFLOP/s × GPUs × utilization/100) / 3600
GPU-hours          = wall hours × GPUs
cost in USD        = GPU-hours × USD per GPU-hour
```

The work estimate uses [Kaplan et al., Table 1](https://arxiv.org/pdf/2001.08361#page=7),
retaining the causal attention context term and counting backward work at twice
forward work. The projection count allows grouped key/value heads and gated
feed-forward blocks. It omits embeddings, the vocabulary projection, normalization,
biases and small operations. The default has 84,934,656 block parameters and about
1.763 × 10¹⁷ FLOP. FLOP measures work. TFLOP/s measures throughput.

The optional loss illustration uses
[Hoffmann et al., equation 10](https://arxiv.org/pdf/2203.15556#page=25)
with block count `P` as a model-size proxy and processed tokens at each step as
`D`. The historical fit is `1.69 + 406.4/P^0.34 + 410.7/D^0.28`.
It holds model size fixed and uses a logarithmic step axis. It cannot predict
a particular dataset, optimizer, validation curve or fine-tuning result.

Check memory fit separately. Sparse experts, adapters, sliding windows,
activation recomputation, evaluation, data loading, checkpoint time, idle time,
provider billing intervals, storage and taxes need separate accounting.

## Development

`npm test` runs calculator and config checks. `npm run build` produces a static
`build/` with relative asset URLs for a subdirectory or root. The existing
`npm run deploy` command publishes to GitHub Pages when explicitly invoked.

Preset inputs come from [GPT-2](https://huggingface.co/openai-community/gpt2/raw/main/config.json)
and [Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B/raw/main/config.json).
Further reading includes [transformer inference arithmetic](https://kipp.ly/blog/transformer-inference-arithmetic/),
[compute overhead](https://www.harmdevries.com/post/model-size-vs-compute-overhead/)
and [ETA4LLMs](https://github.com/jason9693/ETA4LLMs/tree/main).
