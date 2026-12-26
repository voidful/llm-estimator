// The same calculation as the page, without the UI or any npm dependencies.
import {readFileSync} from 'node:fs'
import {compare, device, models, run} from './src/FlopsCalculator.js'

const [path, ...rest] = process.argv.slice(2)
if (rest.length || path?.startsWith('-')) {
  console.log('Usage: node estimate.js [training-estimate.json]\nWith no file, compares the built-in GPT-2 examples.')
  if (rest.length || !['--help', '-h'].includes(path)) process.exitCode = 2
} else {
  try {
    const {params, machines} = path ? JSON.parse(readFileSync(path, 'utf8')) : {
      params: {...models['openai-community/gpt2'], ...run},
      machines: [device, {...device, numGpus: 2}],
    }
    if (!params || !Array.isArray(machines) || machines.length !== 2 ||
        machines.some(machine => !machine || !Object.hasOwn(machine, 'efficiency'))) {
      throw new Error('Provide params and two machines with efficiency in percent. Try a saved comparison.')
    }
    const {tokens, parameters, operations, results} = compare(params, machines)
    console.log(`${parameters} block parameters | ${tokens} tokens | ${operations.toExponential(6)} FLOP`)
    results.forEach(({hours, gpuHours, cost}, index) => {
      console.log(`Setup ${index + 1} | ${hours.toPrecision(5)} wall hours | ${gpuHours.toPrecision(5)} GPU-hours | USD ${cost.toPrecision(5)}`)
    })
  } catch (error) {
    console.error(`Cannot estimate: ${error.message}`)
    process.exitCode = 1
  }
}
