import { qualityReasons } from '../lib/glaucoma.js'

// The photo failed the quality gate: neither model ran, so no result is shown.
export default function UngradableNotice({ quality, imageSrc }) {
  const reasons = qualityReasons(quality)
  return (
    <section
      aria-labelledby="ungradable-heading"
      className="animate-settle-in grid overflow-hidden rounded-lg border border-exam-300 bg-exam-0 shadow-readout sm:grid-cols-[220px_minmax(0,1fr)]"
    >
      <div className="flex max-h-64 items-center justify-center bg-black sm:max-h-none">
        {imageSrc && (
          <img src={imageSrc} alt="Yuklangan surat" className="h-full max-h-64 w-full object-contain" />
        )}
      </div>
      <div className="p-5 sm:p-6">
        <p className="micro-label text-ink-55">Baholanmadi</p>
        <h2 id="ungradable-heading" className="mt-2 font-display text-xl font-600 leading-tight">
          Suratni baholab bo‘lmadi. Qayta suratga oling
        </h2>
        {reasons.length > 0 && (
          <ul className="mt-3 list-disc space-y-1 pl-5 text-sm text-ink">
            {reasons.map((r) => <li key={r}>{r}</li>)}
          </ul>
        )}
        <p className="mt-4 text-sm leading-relaxed text-ink-70">
          Diabetik retinopatiya ham, glaukoma ham tekshirilmadi. Bu ko‘z
          haqida hech qanday xulosa chiqarmang.
        </p>
      </div>
    </section>
  )
}
