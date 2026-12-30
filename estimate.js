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
} else if (rest.length || (path !== '-' && path?.startsWith('-'))) {
  console.log(`Usage: node estimate.js [--json] [training-estimate.json | -]
       node estimate.js --example > my-run.json
With no file, compare the built-in GPT-2 examples.
Use - for UTF-8 JSON on standard input. UTF-8 BOM is optional.
Enter decimal numbers (including scientific notation) without units.
Example: node estimate.js --example | node estimate.js --json -
--example  Print editable inputs without running an estimate.
--json     Include inputs, results and the signed USD difference in JSON.`)
  if (rest.length || !['--help', '-h'].includes(path)) process.exitCode = 2
} else {
  try {
    const input = path ? JSON.parse(readFileSync(path === '-' ? 0 : path, 'utf8').replace(/^\uFEFF/, '')) : example
    const {params, machines} = input ?? {}
    if (!params || typeof params !== 'object' || Array.isArray(params) ||
        !Array.isArray(machines) || machines.length !== 2) {
      throw new Error('Provide params and two machines. Try node estimate.js --example.')
    }
    for (const [i, machine] of machines.entries()) {
      if (!machine || typeof machine !== 'object' || Array.isArray(machine)) {
        throw new Error(`Setup ${i + 1} — expected a machine object. Try node estimate.js --example.`)
      }
      if (!Object.hasOwn(machine, 'efficiency') || machine.efficiency == null) {
        throw new Error(`Setup ${i + 1} — provide efficiency in percent (greater than 0, at most 100).`)
      }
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
