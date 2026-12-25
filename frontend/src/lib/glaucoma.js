// Copy for the glaucoma-suspect card and the photo-quality notice.
// Contract: ARCHITECTURE.md §10. The strongest claim allowed here is "suspect"
// ("shubha"). Never write that glaucoma was found or ruled out.

export const GLAUCOMA_COPY = {
  suspect: {
    label: 'Yo‘naltirish',
    title: 'Glaukoma shubhasi',
    next: 'Oftalmolog ko‘rigi kerak: ko‘z ichi bosimi, ko‘rish maydoni, OCT.',
  },
  no_signs: {
    label: 'Skrining natijasi',
    title: 'Suratda glaukoma belgilari aniqlanmadi',
    next: 'Bu glaukomani istisno qilmaydi. Ko‘z ichi bosimi yuqori yoki oilada glaukoma bo‘lsa, oftalmolog ko‘rigi baribir kerak.',
  },
  ungradable: {
    label: 'Baholanmadi',
    title: 'Glaukoma bo‘yicha baholab bo‘lmadi',
    next: 'Qayta suratga oling: ko‘ruv nervi diski kadrda to‘liq va aniq ko‘rinsin.',
  },
}

// Reasons a new photo cannot fix, so "retake" would be the wrong advice.
const SERVICE_REASONS = {
  model_unavailable: 'Glaukoma moduli serverda yuklanmagan. DR natijasiga ta’siri yo‘q.',
  model_error: 'Glaukoma modulida xatolik yuz berdi. DR natijasiga ta’siri yo‘q.',
}

const REASONS = {
  ...SERVICE_REASONS,
  disc_not_found: 'Ko‘ruv nervi diski topilmadi.',
  disc_unclear: 'Ko‘ruv nervi diski chegarasi aniq emas.',
  disc_too_small: 'Ko‘ruv nervi diski juda mayda. Surat o‘lchami kattaroq bo‘lishi kerak.',
}

export function glaucomaView(glaucoma) {
  const status = GLAUCOMA_COPY[glaucoma?.status] ? glaucoma.status : 'ungradable'
  const reason = glaucoma ? glaucoma.reasons?.[0] : 'model_unavailable'
  return {
    status,
    ...GLAUCOMA_COPY[status],
    next: SERVICE_REASONS[reason] ?? GLAUCOMA_COPY[status].next,
    reason: SERVICE_REASONS[reason] ? null : REASONS[reason] ?? null,
  }
}

const QUALITY_REASONS = {
  not_retina: 'Bu ko‘z tubi suratiga o‘xshamaydi.',
  no_colour: 'Surat rangsiz. Rangli surat kerak.',
  too_small: 'Surat o‘lchami juda kichik.',
  too_dark: 'Surat juda qorong‘i.',
  too_bright: 'Surat haddan tashqari yorug‘.',
  blurred: 'Surat xira, mayda tomirlar ko‘rinmayapti.',
  cropped: 'Ko‘z tubining faqat bir qismi kadrga tushgan.',
}

export function qualityReasons(quality) {
  return (quality?.reasons ?? []).map((r) => QUALITY_REASONS[r]).filter(Boolean)
}
