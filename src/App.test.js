import test from 'node:test'
import {execFileSync} from 'node:child_process'
import {mkdtempSync, rmSync, writeFileSync} from 'node:fs'
import {tmpdir} from 'node:os'
import {join} from 'node:path'
import {fileURLToPath} from 'node:url'
import assert from 'node:assert/strict'
import {
  calculateFlops, calculateLossData, compare, device, formatEstimate, mapConfigToParams, models, run, workload,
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

test('compares the original costs before rounding each display amount', () => {
  const settings = [{...device, efficiency: 25, gpuHourlyCost: 3}, {...device, numGpus: 2}]
  const params = {...example, S: 3052}
  const {results: [a, b], costDifferenceUSD: delta} = compare(params, settings)
  assert.equal(a.cost.toFixed(2), '1.79')
  assert.equal(b.cost.toFixed(2), '0.75')
  assert.equal(delta.toFixed(2), '-1.05')
  assert.equal(delta, b.cost - a.cost)
  assert.equal(compare(params, settings.reverse()).costDifferenceUSD, -delta)
  assert.equal(compare(params, [device, device]).costDifferenceUSD, 0)
  assert.equal(compare(params, [device]).costDifferenceUSD, undefined)
})

test('terminal example is editable and JSON estimates can be reused', t => {
  const dir = mkdtempSync(join(tmpdir(), 'estimator-'))
  t.after(() => rmSync(dir, {recursive: true, force: true}))
  const cli = fileURLToPath(new URL('../estimate.js', import.meta.url))
  const read = (...args) => JSON.parse(execFileSync(process.execPath, [cli, ...args], {cwd: dir}))
  const inputs = read('--example')
  const file = join(dir, 'my run.json')
  inputs.params.S = 3052
  inputs.machines[0].efficiency = 25
  inputs.machines[0].gpuHourlyCost = 3
  writeFileSync(file, JSON.stringify(inputs))
  const result = read('--json', file)
  assert.equal(result.tokens, 100007936)
  assert.equal(result.costDifferenceUSD.toFixed(8), '-1.04603757')
  writeFileSync(file, JSON.stringify(result))
  assert.deepEqual(read('--json', file), result)
})

test('displayed durations preserve throughput ratios even for short runs', () => {
  for (const hours of [0.0029848, 0.000029848, 0.001, 0.0001, 1.234, 10.902, 1.2e10]) {
    assert.ok(Math.abs(formatEstimate(hours) / formatEstimate(hours / 2) - 2) < .002)
  }
  assert.equal(formatEstimate(0), '0.000')
})

test('calculator accepts decimal strings without coercing non-decimal notation', () => {
  const [r] = compare(example, [{...device, numGpus: ' 2e0 ', efficiency: '5e1', gpuHourlyCost: '.25'}]).results
  near(r.cost, 0.979252543488 * 0.25)
  for (const value of ['0x10', '0o10', '0b10', '1,000', '10 GPUs']) {
    assert.throws(() => compare(example, [device, {...device, numGpus: value}]), /Setup 2 .*GPU count.*decimal/)
  }
})

test('CLI reads BOM files and pipes, and names the setup missing utilization', t => {
  const dir = mkdtempSync(join(tmpdir(), 'estimator-'))
  t.after(() => rmSync(dir, {recursive: true, force: true}))
  const cli = fileURLToPath(new URL('../estimate.js', import.meta.url))
  const args = [cli, '--json', '-']
  const run = input => execFileSync(process.execPath, args, {input, encoding: 'utf8', stdio: 'pipe'})
  const file = join(dir, '試 算.json')
  const template = execFileSync(process.execPath, [cli, '--example'], {encoding: 'utf8'})
  writeFileSync(file, '\uFEFF' + template)
  const result = execFileSync(process.execPath, [cli, '--json', file], {encoding: 'utf8'})
  assert.equal(run('\uFEFF' + template), result)
  assert.equal(run(result), result)
  const invalid = JSON.parse(template)
  delete invalid.machines[1].efficiency
  assert.throws(() => run(JSON.stringify(invalid)), err =>
    err.status === 1 && !err.stdout && /Setup 2 .*efficiency/.test(err.stderr))
  assert.throws(() => run('null'), /Provide params and two machines/)
})
