// Stands in for the server: the React page calls /health, /samples and /predict
// as usual, and this file answers from the worker.
(() => {
  const bar = document.getElementById('koznur-bar'), nativeFetch = window.fetch.bind(window)
  const worker = new Worker('worker.js', { type: 'module' }), waiting = new Map()
  let settle, isReady = false, failed = null, next = 0
  const ready = new Promise((r) => { settle = r })
  const say = (t) => { bar.textContent = t }
  const idle = 'Modellar shu brauzerda ishlaydi, surat qurilmangizdan chiqmaydi. Tadqiqot prototipi, tashxis emas.'
  const fail = (why) => { failed = why; settle(false); say('Modellar yuklanmadi: ' + why + '. Internetni tekshirib, sahifani yangilang.') }
  worker.onerror = (e) => { if (!isReady) fail(e.message || 'worker') }
  worker.onmessage = ({ data }) => {
    if ('progress' in data && !isReady) {
      const p = Math.round(100 * Math.max(0, Math.min(1, data.progress)))
      say(p < 100 ? `Modellar yuklanmoqda: ${p}% (birinchi marta PACK_MB MB)` : 'Modellar ishga tushirilmoqda…')
    }
    if (data.ready) { isReady = true; settle(true); say(idle); document.documentElement.dataset.threads = data.threads }
    if (data.failed) fail(data.failed)
    if (data.working) say(`Tahlil qilinmoqda: ${data.done + 1}-bosqich`)
    if (waiting.has(data.id)) { waiting.get(data.id)(data); waiting.delete(data.id); say(idle) }
  }
  const json = (b, s = 200) => new Response(JSON.stringify(b), { status: s, headers: { 'content-type': 'application/json' } })
  window.fetch = async (u, o) => {
    const path = String(u.url || u)
    if (path === '/health') return json({ model_loaded: await ready })
    if (path === '/samples') return json({ samples: [] })
    if (path !== '/predict') return nativeFetch(u, o)
    const file = o.body.get('file')
    if (file.size > 20 * 1024 * 1024) return json({ detail: 'Surat 20 MB dan katta.' }, 413)
    if (failed) return json({ detail: 'Modellar yuklanmadi. Sahifani yangilang.' }, 503)
    const raw = await file.arrayBuffer(), id = ++next
    const r = await new Promise((done) => { waiting.set(id, done); worker.postMessage({ id, raw }, [raw]) })
    if (r.result) return json(r.result)
    console.error(r.error)
    return json({ detail: /UnidentifiedImage|cannot identify/.test(r.error) ? 'Bu faylni surat sifatida ochib bo‘lmadi.' : 'Tahlil bajarilmadi. Sahifani yangilab, qayta urinib ko‘ring.' }, 500)
  }
})()
