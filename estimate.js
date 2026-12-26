// The same calculation as the page, without the UI or any npm dependencies.
import {readFileSync} from 'node:fs'
import {compare, device, models, run} from './src/FlopsCalculator.js'

const example = {
  params: {...models['openai-community/gpt2'], ...run},
  machines: [device, {...device, numGpus: 2}],
}
const args = process.argv.slice(2)
const jsonOutput = args[0] === '--json'
const [path, ...rest] = args.slice(jsonOutput ? 1 : 0)
if (args.length === 1 && path === '--example') {
  console.log(JSON.stringify(example, null, 2))
} else if (rest.length || path?.startsWith('-')) {
  console.log(`Usage: node estimate.js [--json] [training-estimate.json]
       node estimate.js --example > my-run.json
With no file, compare the built-in GPT-2 examples.
--example  Print editable inputs without running an estimate.
--json     Include inputs, results and the signed USD difference in JSON.`)
  if (rest.length || !['--help', '-h'].includes(path)) process.exitCode = 2
} else {
  try {
    const {params, machines} = path ? JSON.parse(readFileSync(path, 'utf8')) : example
    if (!params || !Array.isArray(machines) || machines.length !== 2 ||
        machines.some(machine => !machine || !Object.hasOwn(machine, 'efficiency'))) {
      throw new Error('Provide params and two machines with efficiency in percent. Try node estimate.js --example.')
    }
    const report = compare(params, machines)
    if (jsonOutput) {
      console.log(JSON.stringify({params, machines, ...report}, null, 2))
    } else {
      const {tokens, parameters, operations, results} = report
      console.log(`${parameters} block parameters | ${tokens} tokens | ${operations.toExponential(6)} FLOP`)
      results.forEach(({hours, gpuHours, cost}, index) => {
        console.log(`Setup ${index + 1} | ${hours.toPrecision(5)} wall hours | ${gpuHours.toPrecision(5)} GPU-hours | USD ${cost.toPrecision(5)}`)
      })
    }
  } catch (error) {
    console.error(`Cannot estimate: ${error.message}`)
    process.exitCode = 1
  }
}
