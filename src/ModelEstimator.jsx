import React from 'react'
import {calculateLossData, compare, formatEstimate as fmt} from './FlopsCalculator.js'

const count = n => n.toLocaleString('en-US')
const money = n => n > 0 && n < .01 ? '< $0.01' : n.toLocaleString('en-US', {style: 'currency', currency: 'USD'})

const precise = n => (n > 0 && n < 0.00000001) || n >= 1e12 ? n.toExponential(8) : n.toFixed(8)

function CostDetails({results, delta}) {
  return <details className="price-details">
    <summary>Cost differences use both estimates before rounding.</summary>
    <dl>
      <div><dt>Setup 1</dt><dd>${precise(results[0].cost)}</dd></div>
      <div><dt>Setup 2</dt><dd>${precise(results[1].cost)}</dd></div>
      <div><dt>Difference</dt><dd>${precise(Math.abs(delta))}</dd></div>
    </dl>
    <p>Each total and the difference round separately to cents. The saved file keeps the original values.</p>
  </details>
}

function Illustration({params}) {
  const {S_values, losses} = calculateLossData(params)
  const end = losses.at(-1)
  const range = losses[0] - end || 1
  const points = losses.map((loss, i) =>
    [4 + 312 * Math.log(S_values[i]) / (Math.log(S_values.at(-1)) || 1), 8 + 60 * (losses[0] - loss) / range].join(','))
  return <div className="curve">
    <div className="pair"><strong>Illustrative loss</strong>
      <span id="loss" data-value={end}>{end.toFixed(3)}</span></div>
    {points.length > 1 && <>
      <svg viewBox="0 0 320 78" role="img"
        aria-label={`Loss illustration from ${losses[0].toFixed(3)} to ${end.toFixed(3)} over ${S_values.at(-1)} steps`}>
        <path d="M4 8H316 M4 38H316 M4 68H316" stroke="#d8e0ed" strokeDasharray="4 4" />
        <polyline points={points.join(' ')} fill="none" stroke="#4653c6" strokeWidth="2" strokeLinejoin="round"/>
        <circle cx="316" cy={losses[0] === end ? 8 : 68} r="3.5" fill="#4653c6" />
      </svg>
      <div className="pair"><span>Step 1 · {losses[0].toFixed(3)}</span><span>Step {count(S_values.at(-1))}</span></div>
    </>}
    <p>Historical scaling fit with a log step axis. Actual training loss can differ substantially.</p>
  </div>
}

function save(source, params, machines, report) {
  const numbers = obj => Object.fromEntries(Object.entries(obj).map(([k, v]) =>
    [k, typeof v === 'boolean' ? v : Number(v)]))
  const record = {
    source, params: numbers(params), machines: machines.map(numbers),
    units: {operations: 'FLOP', hours: 'wall hours', gpuHours: 'GPU-hours', cost: 'USD'},
    assumptions: 'Dense causal block estimate. No embeddings, vocabulary projection, checkpoints or evaluation.',
    ...report,
  }
  const url = URL.createObjectURL(new Blob([JSON.stringify(record, null, 2)], {type: 'application/json'}))
  const a = document.createElement('a')
  a.href = url
  a.download = 'training-estimate.json'
  a.click()
  setTimeout(() => URL.revokeObjectURL(url), 1000)
}

export default function ModelEstimator({source, params, machines}) {
  let report
  try {
    report = compare(params, machines)
  } catch (error) {
    return <aside className="problem" id="estimate"><h3>Check your inputs</h3><p role="alert">{error.message}</p></aside>
  }
  const {parameters, tokens, operations, results} = report
  const delta = report.costDifferenceUSD
  const speed = results[0].hours / results[1].hours
  const sameCost = Math.abs(delta) <= Number.EPSILON * Math.max(results[0].cost, results[1].cost)
  const compareCost = sameCost ? 'both setups have the same cost'
    : `setup 2 costs ${money(Math.abs(delta))} ${delta > 0 ? 'more' : 'less'}`
  return <>
    <aside id="estimate">
      <section className="summary">
        <h3>Run estimate</h3>
        <p className="source">{source}</p>
        <div className="work">
          <div><span>Tokens processed</span><strong id="tokens" data-value={tokens}>{count(tokens)}</strong></div>
          <div><span>Block parameters</span><strong id="parameters" data-value={parameters}>{count(parameters)}</strong></div>
        </div>
        <div className="pair total"><span>Training work</span>
          <strong id="compute" data-value={operations}>{operations.toExponential(4)} FLOP</strong></div>
        <table>
          <caption>Estimated usage and spend</caption>
          <thead><tr><th scope="col">Metric</th><th scope="col">Setup 1</th><th scope="col">Setup 2</th></tr></thead>
          <tbody>
            {[['hours','Wall hours',fmt],['gpuHours','GPU-hours',fmt],['cost','Cost (USD)',money]].map(([key, name, format]) =>
              <tr key={key}>
                <th scope="row">{name}</th>
                {results.map((result, i) => <td key={i} id={(i ? 'b-' : 'a-') + key} data-value={result[key]}>
                  {format(result[key])}
                </td>)}
              </tr>)}
          </tbody>
        </table>
        <p role="status" className="difference">
          Setup 2 runs at {fmt(speed)}× the throughput of setup 1 and {compareCost}.
        </p>
        <CostDetails results={results} delta={delta} />
        <p>Wall hours × GPU count × hourly rate per GPU. Only compute time is included.</p>
        <button className="save" onClick={() => save(source, params, machines, report)}>Save comparison (.json)</button>
      </section>
    </aside>
    <section className="loss-panel"><Illustration params={params} /></section>
  </>
}
