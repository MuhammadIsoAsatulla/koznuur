import { gradcamSrc as toPngSrc } from '../lib/api.js'
import { glaucomaView } from '../lib/glaucoma.js'

const TONE = {
  suspect: { box: 'border-alert/30 bg-alert/[0.07]', spine: 'bg-alert', label: 'text-[#b0561f]', title: 'text-[#b0561f]' },
  no_signs: { box: 'border-exam-300 bg-exam-50', spine: 'bg-instrument', label: 'text-instrument-deep', title: 'text-ink' },
  ungradable: { box: 'border-exam-300 bg-exam-50', spine: 'bg-ink-55', label: 'text-ink-55', title: 'text-ink' },
}

// Second, independent result. It keeps its own banner and is never merged
// with the DR banner into one verdict about the eye.
export default function GlaucomaCard({ glaucoma }) {
  const view = glaucomaView(glaucoma)
  const tone = TONE[view.status]
  const overlay = toPngSrc(glaucoma?.overlay_png_base64)
  const measured = typeof glaucoma?.vcdr === 'number'

  return (
    <section
      aria-labelledby="glaucoma-heading"
      className="animate-settle-in rounded-lg border border-exam-200 bg-exam-0 shadow-readout"
    >
      <div className="flex items-center justify-between gap-3 border-b border-exam-200 px-4 py-2.5">
        <h2 id="glaucoma-heading" className="font-display font-600">Glaukoma skriningi</h2>
        <span className="micro-label text-ink-55">Ko‘ruv nervi diski</span>
      </div>

      <div className={'grid gap-5 p-4 sm:p-5 ' + (overlay ? 'md:grid-cols-[240px_minmax(0,1fr)]' : '')}>
        {overlay && (
          <figure className="mx-auto w-full max-w-[280px] md:max-w-none">
            <img
              src={overlay}
              alt="Ko‘ruv nervi diski va ekskavatsiya chegaralari chizilgan surat"
              className="aspect-square w-full rounded-md bg-black object-contain"
            />
            <figcaption className="mt-2.5 flex flex-wrap gap-x-4 gap-y-1 text-xs text-ink-70">
              <span className="flex items-center gap-1.5">
                <span aria-hidden="true" className="h-0.5 w-4 bg-instrument-bright" /> Disk
              </span>
              <span className="flex items-center gap-1.5">
                <span aria-hidden="true" className="h-0.5 w-4 bg-[#ffc43d]" /> Ekskavatsiya
              </span>
            </figcaption>
          </figure>
        )}

        <div className="flex min-w-0 flex-col gap-4">
          <div role="status" className={'relative overflow-hidden rounded-lg border py-3.5 pl-5 pr-4 ' + tone.box}>
            <span aria-hidden="true" className={'absolute inset-y-0 left-0 w-1 ' + tone.spine} />
            <p className={'micro-label ' + tone.label}>{view.label}</p>
            <p className={'mt-1 font-display text-base font-600 leading-snug ' + tone.title}>{view.title}</p>
            {view.reason && <p className="mt-1 text-sm text-ink">{view.reason}</p>}
            <p className="mt-1 text-sm leading-relaxed text-ink-70">{view.next}</p>
          </div>

          {measured && (
            <dl>
              <dt className="text-sm text-ink-70">Ekskavatsiya / disk nisbati, vertikal (vCDR)</dt>
              <dd className="num mt-1 text-3xl font-700 leading-none text-ink">{glaucoma.vcdr.toFixed(2)}</dd>
              <dd className="mt-2 max-w-prose text-xs leading-relaxed text-ink-55">
                Taxminiy o‘lchov: dastur nisbatni shifokor o‘lchovidan kattaroq ko‘rsatishi mumkin.
                Nisbat o‘zi yetarli emas: sog‘lom ko‘zda ham katta bo‘lishi mumkin.
                Holat nisbat va disk ko‘rinishi bo‘yicha birga aniqlanadi.
              </dd>
            </dl>
          )}
        </div>
      </div>

      <p className="border-t border-exam-200 px-4 py-2.5 text-[0.68rem] leading-relaxed text-ink-40">
        Triage tavsiyasi — tashxis emas. DR natijasidan mustaqil hisoblanadi.
      </p>
    </section>
  )
}
