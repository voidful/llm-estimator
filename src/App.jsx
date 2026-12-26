import React, {useEffect, useRef, useState} from 'react'
import {descriptions, device, mapConfigToParams, models, number, run} from './FlopsCalculator.js'
import ModelEstimator from './ModelEstimator.jsx'

const first = Object.keys(models)[0]
const initialMachines = [device, {...device, numGpus: 2}]

function Field({name, value, change, prefix = ''}) {
  const decimal = ['efficiency', 'tflopsPerGpu', 'gpuHourlyCost'].includes(name)
  const id = prefix + name
  let problem
  try {
    number(name, value)
  } catch (error) {
    problem = error.message
  }
  const field = useRef(null)
  useEffect(() => {
    if (problem && field.current?.contains(document.activeElement)) {
      field.current.scrollIntoView({block: 'nearest'})
    }
  }, [problem])
  return <label ref={field} htmlFor={id}><span>{descriptions[name]}</span>
    <input id={id} name={id} type="number" value={value}
      aria-invalid={problem ? 'true' : undefined}
      aria-describedby={problem ? id + '-error' : undefined}
      step={decimal ? 'any' : '1'} min={decimal ? 0 : 1} max={name === 'efficiency' ? 100 : undefined}
      inputMode={decimal ? 'decimal' : 'numeric'} required
      onChange={event => change(name, event.target.value)} />
    {problem && <span className="field-error" id={id + '-error'}>{problem}</span>}
  </label>
}

export default function App() {
  const [id, setId] = useState(first)
  const [source, setSource] = useState(first)
  const [model, setModel] = useState(models[first])
  const [training, setTraining] = useState(run)
  const [machines, setMachines] = useState(initialMachines)
  const [status, setStatus] = useState({})
  const request = useRef(null)
  useEffect(() => () => request.current?.abort(), [])

  function cancel() {
    request.current?.abort()
    request.current = null
    setStatus({})
  }
  function choose(name) {
    cancel()
    setSource(name)
    setId(name)
    setModel(models[name])
  }
  function reset() {
    choose(first)
    setTraining(run)
    setMachines(initialMachines)
  }
  function editModel(key, value) {
    cancel()
    setSource('Custom dimensions')
    setModel({...model, [key]: value})
  }
  async function fetchConfig(event) {
    event.preventDefault()
    cancel()
    const modelId = id.trim()
    if (!/^[\w-][\w.-]*(?:\/[\w-][\w.-]*)?$/.test(modelId)) {
      setStatus({state: 'error', message: 'Use a model ID such as openai-community/gpt2.'})
      return
    }
    const controller = new AbortController()
    request.current = controller
    const timeout = setTimeout(() => controller.abort(), 15000)
    setStatus({state: 'busy', message: 'Reading config.json…'})
    try {
      const result = await fetch(`https://huggingface.co/${modelId}/raw/main/config.json`,
        {signal: controller.signal, credentials: 'omit', referrerPolicy: 'no-referrer'})
      if (!result.ok) throw new Error(`Config unavailable (HTTP ${result.status}). Check the public ID.`)
      const dims = mapConfigToParams(await result.json())
      if (request.current !== controller) return
      setModel(dims)
      setSource(modelId)
      setStatus({state: 'ok', message: 'Loaded dimensions. Verify them before comparing.'})
    } catch (error) {
      if (request.current !== controller) return
      const reason = controller.signal.aborted ? 'Request timed out.'
        : error instanceof TypeError || error instanceof SyntaxError ? 'Could not read config.json.' : error.message
      setStatus({state: 'error', message: reason + ' Kept the previous dimensions.'})
    } finally {
      clearTimeout(timeout)
      if (request.current === controller) request.current = null
    }
  }

  return <main>
    <header>
      <h1><span aria-hidden="true">▥</span> LLM Estimator</h1>
      <button onClick={reset}>Reset example</button>
    </header>
    <h2>Compare training runs</h2>
    <p>One dense decoder, two GPU setups. Edit either setup to see what changes.</p>
    <nav aria-label="Jump to"><a href="#hardware">Edit hardware ↓</a><a href="#estimate">View estimate ↓</a></nav>
    <div className="layout">
      <div className="inputs">
        <section>
          <h3>Model dimensions</h3>
          <p>Use a built-in example or enter your own values.</p>
          <div className="presets">
            {Object.keys(models).map(name => <button key={name} aria-pressed={source === name}
              onClick={() => choose(name)}>{name.split('/')[1]}</button>)}
          </div>
          <div className="fields">
            {['N', 'de', 'dff', 'nh', 'kv', 'dh'].map(key =>
              <Field key={key} name={key} value={model[key]} change={editModel} />)}
          </div>
          <label className="toggle"><input type="checkbox" checked={model.gated}
            onChange={event => editModel('gated', event.target.checked)} /> Gated feed-forward block</label>
          <form onSubmit={fetchConfig}>
            <label htmlFor="model-id">Public Hugging Face model ID</label>
            <div className="fetch">
              <input id="model-id" type="text" value={id} spellCheck={false}
                onChange={event => {cancel(); setId(event.target.value)}} />
              <button disabled={status.state === 'busy'}>Fetch model info</button>
            </div>
            <p id="load-status" role="status" data-state={status.state}>
              {status.message || 'Optional. Only this button requests config.json from Hugging Face.'}
            </p>
          </form>
        </section>
        <section>
          <h3>Training data</h3>
          <p>Count tokens after tokenization. Include every device and accumulation step in the global batch.</p>
          <div className="fields">
            {Object.keys(run).map(key => <Field key={key} name={key} value={training[key]}
              change={(name, value) => setTraining({...training, [name]: value})} />)}
          </div>
        </section>
        <section>
          <h3 id="hardware">Hardware</h3>
          <p>Illustrative USD rates. Enter your own quotes and lower throughput for communication overhead.</p>
          <div className="machines">
            {machines.map((machine, index) => <fieldset key={index}>
              <legend>Setup {index + 1}</legend>
              {Object.keys(device).map(key =>
                <Field key={key} prefix={index ? 'alt-' : ''} name={key} value={machine[key]}
                  change={(name, value) => setMachines(machines.map((m, i) =>
                    i === index ? {...m, [name]: value} : m))} />)}
            </fieldset>)}
          </div>
          <div className="hardware-actions">
            <button onClick={() => setMachines([machines[0], {...machines[0]}])}>Copy setup 1 to 2</button>
            <a href="#estimate">Review estimate</a>
          </div>
        </section>
      </div>
      <ModelEstimator source={source} params={{...model, ...training}} machines={machines} />
      <footer>
        <h3>Where the numbers come from</h3>
        <p>Training work follows <a href="https://arxiv.org/pdf/2001.08361#page=7">Kaplan et al., Table 1</a>,
          retaining the attention context term. We count block weights, omitting embeddings, biases,
          normalization and the vocabulary projection. Loss uses the historical
          {' '}<a href="https://arxiv.org/pdf/2203.15556#page=25">Chinchilla fit, equation 10</a> with
          these weights as a proxy. Real data quality, architecture and optimization affect loss.</p>
        <p>Check memory capacity separately. Time excludes evaluation, checkpointing and downtime.
          Costs exclude storage, taxes and billing increments. <a href="https://github.com/voidful/llm-estimator#readme">See formulas and an offline example</a>.</p>
      </footer>
    </div>
  </main>
}
