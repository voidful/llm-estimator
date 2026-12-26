import test from 'node:test'
import assert from 'node:assert/strict'
import {
  calculateFlops, calculateLossData, compare, device, mapConfigToParams, models, run, workload,
} from './FlopsCalculator.js'

const example = {...models['openai-community/gpt2'], ...run}
const near = (a, b) => assert.ok(Math.abs(a - b) < 1e-9, `${a} vs ${b}`)
test('matches a hand-counted dense run with the causal context term', () => {
  assert.deepEqual(workload(example), {parameters: 84934656, tokens: 327680000, operations: 176265457827840000})
  assert.equal(calculateFlops(example), 176265.45782784)
})
test('two identical GPUs halve elapsed hours, keep device hours and total spend', () => {
  const {results: [a, b]} = compare(example, [device, {...device, numGpus: 2}])
  near(a.hours, 0.979252543488)
  near(a.cost, 2.44813135872)
  near(b.hours, a.hours / 2)
  near(a.cost, b.cost)
  near(a.gpuHours, b.gpuHours)
})
test('fractional price, free hardware, throughput and overhead', () => {
  const {results: [a, b, c]} = compare(example, [
    {...device, gpuHourlyCost: 0.75}, {...device, gpuHourlyCost: 0}, {...device, efficiency: 25},
  ])
  near(a.cost, a.hours * 0.75)
  assert.equal(b.cost, 0)
  near(c.hours, 2 * a.hours)
})
test('GPT-2 defaults and dense grouped-query gated config', () => {
  assert.deepEqual(mapConfigToParams({model_type: 'gpt2', n_embd: 768, n_layer: 12, n_head: 12, n_inner: null}),
    models['openai-community/gpt2'])
  const dims = mapConfigToParams({model_type: 'qwen2', num_attention_heads: 14, hidden_size: 896,
    num_key_value_heads: 2, num_hidden_layers: 24, intermediate_size: 4864})
  assert.deepEqual(dims, models['Qwen/Qwen2.5-0.5B'])
  assert.equal(workload({...dims, ...run}).parameters, 24 * (2 * 896 * 64 * 16 + 3 * 896 * 4864))
})
test('larger FFN changes both work and the loss illustration', () => {
  const wider = {...example, dff: 6144}
  assert.ok(calculateFlops(wider) > calculateFlops(example))
  assert.ok(calculateLossData(wider).losses.at(-1) < calculateLossData(example).losses.at(-1))
})
test('loss uses actual data and ends at the selected step, including one-step runs', () => {
  const {losses, S_values} = calculateLossData(example)
  near(losses.at(-1), 4.203700220112261)
  assert.equal(S_values.at(-1), 10000)
  assert.deepEqual(calculateLossData({...example, S: 1}).S_values, [1])
  assert.ok(losses.every((v, i) => !i || v < losses[i - 1]))
})
test('rejects missing, malformed, out-of-range and unsupported inputs', () => {
  for (const value of [0, -1, '', 0.5, NaN, Infinity, null, '1e20', false]) {
    assert.throws(() => compare(example, [{...device, numGpus: value}]))
  }
  for (const bad of [{efficiency: 101}, {efficiency: 0}, {gpuHourlyCost: ''}, {tflopsPerGpu: -1}]) {
    assert.throws(() => compare(example, [{...device, ...bad}]))
  }
  assert.throws(() => workload({...example, kv: 7}))
  assert.throws(() => workload({...example, S: 1e15}))
  assert.throws(() => mapConfigToParams({model_type: 'mixtral'}))
  assert.throws(() => mapConfigToParams({model_type: 'gpt2', n_embd: 768}))
})
