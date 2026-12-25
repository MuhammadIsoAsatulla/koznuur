// Runs the KoʻzNur pipeline off the main thread: Python (Pyodide) for the image
// work, ONNX Runtime for the networks. build.py puts `const PACK = {...}` above.
import * as ort from './ort.js'
import { loadPyodide } from './pyodide-main.js'

const HERE = new URL('./', self.location.href).href
ort.env.wasm.wasmPaths = { mjs: HERE + 'ort-wasm-simd-threaded.js', wasm: HERE + 'ort-wasm-simd-threaded.wasm' }
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1
ort.env.logLevel = 'error'

const bytes = {}, small = {}
let py, begin, step

async function download(name, size, onBytes) {
  let store = null
  try { store = await caches.open(PACK.version) } catch { /* private window: no cache */ }
  const url = new URL(name, self.location.href).href
  const hit = await store?.match(url).catch(() => null)
  if (hit) {
    const b = new Uint8Array(await hit.arrayBuffer())
    if (b.length === size) { onBytes(size); return b }
  }
  for (let attempt = 0; ; attempt++) {
    let got = 0
    try {
      const res = await fetch(url)
      if (!res.ok) throw new Error(`${name}: HTTP ${res.status}`)
      const out = new Uint8Array(size), reader = res.body.getReader()
      for (;;) {
        const { done, value } = await reader.read()
        if (done) break
        if (got + value.length > size) throw new Error(`${name}: wrong size`)
        out.set(value, got); got += value.length; onBytes(value.length)
      }
      if (got !== size) throw new Error(`${name}: got ${got} of ${size} bytes`)
      store?.put(url, new Response(out)).catch(() => {})
      return out
    } catch (e) {
      onBytes(-got)
      if (attempt === 2) throw e
      await new Promise((r) => setTimeout(r, 1000 * (attempt + 1)))
    }
  }
}

async function start() {
  const total = Object.values(PACK.models).reduce((a, b) => a + b, 0)
  let have = 0
  const onBytes = (n) => { have += n; postMessage({ progress: have / total }) }
  const python = (async () => {
    py = await loadPyodide({ indexURL: HERE })
    await py.loadPackage(['numpy', 'pillow', 'opencv-python'])
    py.FS.mkdirTree('/k/app')
    for (const [name, text] of Object.entries(PACK.files)) py.FS.writeFile('/k/' + name, text)
    py.runPython(`
import sys, json
sys.path.insert(0, '/k')
import numpy as np, engine
from pyodide.ffi import to_js
_bundle, _gate = json.load(open('/k/bundle.json')), json.load(open('/k/gate.json'))
_gen = None
def begin(raw):
    global _gen
    _gen = engine.run(raw.to_bytes(), _bundle, _gate)
def step(reply):
    if reply is not None:
        reply = [np.asarray(d.to_py(), np.float32).reshape(list(s.to_py())) for d, s in reply]
    try:
        name, x = _gen.send(reply)
    except StopIteration as stop:
        r = {k: v for k, v in stop.value.items() if not k.startswith('_')}
        return to_js([None, json.dumps(r)])
    return to_js([name, list(x.shape), x.ravel()])
`)
    begin = py.globals.get('begin'); step = py.globals.get('step')
  })()
  const queue = Object.entries(PACK.models)
  const lane = async () => { for (let n; (n = queue.shift());) bytes[n[0]] = await download(n[0], n[1], onBytes) }
  await Promise.all([python, lane(), lane(), lane()])
  for (const n of ['gate', 'locator', 'segmenter', 'classifier']) small[n] = await open(n)
}

const open = (n) => ort.InferenceSession.create(bytes[n + '.onnx'], { executionProviders: ['wasm'] })

async function infer(name, shape, data) {
  // DR networks are opened one at a time: five at once would not fit on a phone.
  const net = small[name] || await open(name)
  const out = await net.run({ x: new ort.Tensor('float32', data, shape) })
  const reply = net.outputNames.map((o) => [out[o].data.slice(), out[o].dims])
  if (!small[name]) await net.release()
  return reply
}

async function predict(raw) {
  begin(raw)
  let reply            // undefined is None in Python; null is not
  for (let done = 0; ; done++) {
    const [name, a, b] = step(reply)
    if (name == null) return JSON.parse(a)
    postMessage({ working: name, done })
    reply = await infer(name, a, b)
  }
}

const ready = start().then(() => postMessage({ ready: true, threads: ort.env.wasm.numThreads }),
  (e) => { postMessage({ failed: String(e?.message || e) }); throw e })

let last = Promise.resolve()
self.onmessage = ({ data }) => {
  last = last.then(async () => {
    try {
      await ready
      postMessage({ id: data.id, result: await predict(data.raw) })
    } catch (e) {
      postMessage({ id: data.id, error: String(e?.message || e) })
    }
  })
}
