// Dense causal decoders only. See README for the approximation and exclusions.
export const models = {
  'openai-community/gpt2': {nh: 12, kv: 12, dh: 64, de: 768, dff: 3072, N: 12, gated: false},
  'Qwen/Qwen2.5-0.5B': {nh: 14, kv: 2, dh: 64, de: 896, dff: 4864, N: 24, gated: true},
}
export const run = {L: 512, B: 64, S: 10000}
export const device = {numGpus: 1, tflopsPerGpu: 100, efficiency: 50, gpuHourlyCost: 2.5}
export const descriptions = {
  de: 'Hidden width', N: 'Layers', nh: 'Query heads', kv: 'Key/value heads',
  dh: 'Width per head', dff: 'Feed-forward width', L: 'Tokens per sequence',
  B: 'Global sequences per step', S: 'Optimizer steps',
  numGpus: 'GPU count', tflopsPerGpu: 'Peak TFLOP/s per GPU',
  efficiency: 'Throughput used (%)', gpuHourlyCost: 'USD per GPU-hour',
}

export function number(key, value) {
  const label = descriptions[key]
  // Number() also accepts binary, octal and hexadecimal strings from JSON.
  if (typeof value === 'string' && !/^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$/.test(value.trim())) {
    throw new Error(`${label} needs a decimal number without units.`)
  }
  const n = Number(value)
  if (!['number', 'string'].includes(typeof value) || !String(value).trim() ||
      !Number.isFinite(n) || n < 0 || n > Number.MAX_SAFE_INTEGER) {
    throw new Error(`${label} needs a valid non-negative number.`)
  }
  if (key === 'gpuHourlyCost') return n
  if (key === 'efficiency' && n > 100) throw new Error('Throughput used cannot exceed 100%.')
  if (['efficiency', 'tflopsPerGpu'].includes(key)) {
    if (n <= 0) throw new Error(`${label} must be positive.`)
    return n
  }
  if (!Number.isSafeInteger(n) || !n) throw new Error(`${label} must be a positive whole number.`)
  return n
}

function read(keys, params) {
  return Object.fromEntries(keys.map(key => [key, number(key, params[key])]))
}

function architecture(params) {
  const dims = read(['nh', 'dh', 'de', 'dff', 'N', 'kv'], {...params, kv: params.kv ?? params.nh})
  if (dims.nh % dims.kv) throw new Error('Query heads must divide evenly into key/value groups.')
  if (params.gated != null && typeof params.gated !== 'boolean') {
    throw new Error('Choose a two-matrix or gated feed-forward block.')
  }
  return {...dims, gated: params.gated ?? false}
}

export function mapConfigToParams(config) {
  const type = config?.model_type
  if (!['gpt2', 'llama', 'mistral', 'qwen2', 'qwen3'].includes(type) ||
      config.is_encoder_decoder || config.num_local_experts || config.num_experts) {
    throw new Error('Unsupported architecture. Choose a dense GPT-2, Llama, Mistral or Qwen2/3 config.')
  }
  const nh = config.num_attention_heads ?? config.n_head
  const de = config.hidden_size ?? config.n_embd
  const dff = config.intermediate_size ?? config.n_inner ?? (type === 'gpt2' ? de * 4 : undefined)
  return architecture({
    nh, de, dff, kv: config.num_key_value_heads ?? nh, dh: config.head_dim ?? de / nh,
    N: config.num_hidden_layers ?? config.n_layer, gated: type !== 'gpt2',
  })
}

export function workload(params) {
  const {nh, dh, de, dff, N, kv, gated} = architecture(params)
  const {L, B, S} = read(Object.keys(run), params)
  const tokens = L * B * S
  const attention = 2 * de * dh * (nh + kv)
  const feedForward = (gated ? 3 : 2) * de * dff
  const parameters = N * (attention + feedForward)
  if (![tokens, parameters].every(Number.isSafeInteger)) {
    throw new Error('This run is too large for reliable token or parameter counts.')
  }
  // Kaplan et al. Table 1, retaining the causal context term and counting
  // backward at twice forward. The KV projections above allow grouped queries.
  const operations = 6 * tokens * (parameters + N * L * nh * dh)
  return {parameters, tokens, operations}
}

// Retain the original helpers' total teraFLOP and hour units.
export const calculateFlops = params => workload(params).operations / 1e12

export function calculateTrainingTime(teraFlop, params) {
  const {numGpus, tflopsPerGpu, efficiency} = read(
    ['numGpus', 'tflopsPerGpu', 'efficiency'], {efficiency: 100, ...params}
  )
  const hours = teraFlop / (numGpus * tflopsPerGpu * (efficiency / 100)) / 3600
  if (!Number.isFinite(hours) || hours <= 0) throw new Error('Check the work and GPU throughput.')
  return hours
}

export function calculateTrainingCost(hours, params) {
  const {numGpus, gpuHourlyCost} = read(['numGpus', 'gpuHourlyCost'], params)
  const cost = hours * numGpus * gpuHourlyCost
  if (!Number.isFinite(cost) || cost < 0) throw new Error('Check the duration and hourly rate.')
  return cost
}

export function compare(params, machines) {
  const work = workload(params)
  const results = machines.map((machine, i) => {
    try {
      const hours = calculateTrainingTime(work.operations / 1e12, machine)
      const cost = calculateTrainingCost(hours, machine)
      return {hours, gpuHours: hours * machine.numGpus, cost}
    } catch (error) {
      throw new Error(`Setup ${i + 1} — ${error.message}`)
    }
  })
  const comparison = {...work, results}
  if (results.length === 2) comparison.costDifferenceUSD = results[1].cost - results[0].cost
  return comparison
}

// Illustrative historical fit at fixed block size (Hoffmann et al., Eq. 10).
export function calculateLossData(params) {
  const {parameters, tokens} = workload(params)
  const steps = Number(params.S)
  const samples = Math.min(steps, 100)
  const S_values = [...new Set(Array.from({length: samples}, (_, i) =>
    samples === steps ? i + 1 : Math.round(steps ** (i / (samples - 1)))))]
  const losses = S_values.map(step =>
    1.69 + 406.4 / parameters ** 0.34 + 410.7 / (tokens / steps * step) ** 0.28)
  return {S_values, losses}
}

// Preserve significant digits for short runs and small throughput ratios.
export function formatEstimate(n) {
  if (n && (n < .0001 || n > 1e9)) return n.toExponential(3)
  if (n && n < 1) return n.toPrecision(4)
  return n.toFixed(3)
}
