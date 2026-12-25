<div align="center">

<!-- Brendlar: display "Space Grotesk", data/raqamlar "JetBrains Mono", body "Inter" -->
<a href="https://fonts.google.com"><img src="https://img.shields.io/badge/-Space%20Grotesk%20%C2%B7%20JetBrains%20Mono%20%C2%B7%20Inter-0E1A24?style=flat-square&labelColor=0A1733" alt="fonts"></a>

# KoʻzNur

### Fundus rasmidan diabetik retinopatiyani sekundlarda baholaydigan AI triage konsoli

**Bir rasm → ICDR daraja (0–4) · referable belgisi · ishonch darajasi · Grad-CAM issiqlik xaritasi.**
Triage — _tashxis emas_. Yakuniy qarorni har doim oftalmolog qabul qiladi.

<br/>

![Python](https://img.shields.io/badge/Python-3.11+-1D4ED8?style=flat-square&labelColor=0A1733&logo=python&logoColor=3B82F6)
![React](https://img.shields.io/badge/React-18%20%C2%B7%20Vite-1D4ED8?style=flat-square&labelColor=0A1733&logo=react&logoColor=3B82F6)
![FastAPI](https://img.shields.io/badge/FastAPI-async-1D4ED8?style=flat-square&labelColor=0A1733&logo=fastapi&logoColor=3B82F6)
![PyTorch](https://img.shields.io/badge/PyTorch-MPS-1D4ED8?style=flat-square&labelColor=0A1733&logo=pytorch&logoColor=3B82F6)
![QWK](https://img.shields.io/badge/QWK-~0.92-1F9D74?style=flat-square&labelColor=0A1733)

<br/>

[Vercel deployment and API setup](DEPLOYMENT.md) · [Pitch deck (PDF)](pitch/KozNur-Pitch-Deck.pdf)

<br/>

<img src="docs/img/mvp-home.png" alt="KoʻzNur — Retinal Screening Console" width="860"/>

<sub><b>Team Zeno</b> · Tibbiyot yoʻnalishi · Umummilliy AI Hackathon — Guliston 2026</sub>

<br/><br/>

<a href="pitch/KozNur-Pitch-Deck.pdf"><img src="docs/img/pitch-cover.png" alt="KoʻzNur — Pitch Deck (13 slayd)" width="680"/></a>

<sub>📊 Toʻliq pitch taqdimoti — <a href="pitch/KozNur-Pitch-Deck.pdf">KozNur-Pitch-Deck.pdf</a></sub>

</div>

---

## Muammo

Diabetik retinopatiya (DR) — mehnatga layoqatli aholi orasida **oldini olish mumkin boʻlgan**
koʻrlikning yetakchi sabablaridan biri. U **sokin** kasallik: bemor koʻrishini yoʻqotgunga qadar
hech narsa sezmaydi. Har bir diabetik bemorga davriy retinal skrining kerak.

Asosiy toʻsiq — kamera emas, **mutaxassis baholash quvvati**. Har bir fundus rasmni
oftalmolog baholashi shart, mutaxassislar esa kam va shaharlarda toʻplangan. Quvur tor joyi —
_grading throughput_.

| Koʻrsatkich | Qiymat | Manba |
|---|---:|---|
| Oʻzbekistonda diabetli kattalar | `~1.5 mln` | IDF 2024 |
| 2050 prognozi | `~2.2 mln` | proyeksiya |
| Qandaydir DR bilan (~34.6%) | `~520 ming` | Yau 2012 |
| Koʻrishga xavf soluvchi DR (~10.2%) | `~150 ming` | hisob-kitob |

Haqiqiy raqobatchi — **boʻsh stul**: mutaxassis yetishmagani uchun umuman skrining qilinmaydigan
diabetik bemorlar. KoʻzNur mutaxassisni quvurning _boshidan_ olib tashlaydi — u faqat referable
boʻlgan `~20–30%` ni koʻradi.

> **Oftalmoskop eʼtirozi.** "Oftalmoskop DRni sekundlarda aniqlaydi" — bu faqat _oftalmolog_
> uchun toʻgʻri, ya'ni aynan o'sha kam resurs uchun. Dunyo DRni **fundus fotografiyasi** orqali
> skrining qiladi: hamshira/texnik rasm oladi, baholash boshqa joyda (yoki AI bilan) amalga
> oshiriladi. Mutaxassis boʻlmagan shaxs tomonidan toʻgʻridan-toʻgʻri oftalmoskopiya sezgirligi
> ~50% atrofida.

---

## Yechim

KoʻzNur — fundus rasmiga **AI triage**: ICDR `0–4` daraja, **referable** belgisi (daraja `≥ 2`),
**ishonch** va **Grad-CAM** issiqlik xaritasi. Bu _decision-support_, tashxis emas; u mavjud milliy
skrining tarmogʻini **modernizatsiya qiladi**, shifokorlarni almashtirmaydi.

| ICDR | Tavsif | Holat |
|:---:|---|:---:|
| `0` | No DR | yashil |
| `1` | Mild | yashil |
| `2` | Moderate | **referable** |
| `3` | Severe | **referable** |
| `4` | Proliferative | **referable** |

Rang shkalasi `[#1F9D74 → #7FB23A → #E0A82E → #DB7C26 → #C0392B]` ICDR jiddiyligini koʻrsatadi;
amber `#E8833A` faqat **referable** ogohlantirishi uchun ishlatiladi.

<div align="center">
<img src="docs/img/mvp-result-severe.png" alt="Natija kartasi — Severe / Proliferative, referable, Grad-CAM overlay" width="780"/>
<br/>
<sub>Natija kartasi: daraja, referable banneri, ishonch chizigʻi va modelning diqqat hududlari (Grad-CAM).</sub>
</div>

---

## Arxitektura

Uchta bosqich, bitta oqim. Brauzerdagi **konsol** rasmni yuboradi → **FastAPI** uni tayyorlaydi va
modelga uzatadi → **SE-ResNeXt50 5-fold ansambl** regressiya qiymatini chiqaradi → daraja, referable
va **Grad-CAM** xaritasi qaytadi. Hech qanday hisob-kitob brauzerda emas, hammasi serverda.

![Architecture](docs/img/architecture.svg)

```
[ React konsoli ]  --HTTP/multipart-->  [ FastAPI ]  --tensor-->  [ SE-ResNeXt50 · 5-fold ]
   fundus rasm                            preprocessing              regression ansambl
   natija kartasi  <-------- JSON --------  /predict   <-- ICDR + referable + Grad-CAM
```

- **Konsol (React · Vite · Tailwind)** — rasm yuklash/drag, namuna galereyasi, natija kartasi:
  daraja belgisi, referable banneri, ishonch chizigʻi, Grad-CAM toggle, oddiy tildagi yoʻnaltirish matni.
- **Xizmat (FastAPI · Python · uvicorn)** — rasmni qabul qiladi, preprocessingdan oʻtkazadi,
  modelni chaqiradi va qatʼiy JSON qaytaradi. Apple Silicon'da **MPS** tezlashtirishi bilan ishlaydi.
- **Engine (PyTorch)** — SE-ResNeXt50 backbone, regressiya boshi, 5 ta cross-validation foldining
  ansambli. Grad-CAM oxirgi konvolyutsion blokda hisoblanadi.

### `/predict` javobi

```jsonc
{
  "grade": 4,                          // ICDR 0–4
  "grade_label": "Proliferative",
  "referable": true,                   // grade >= 2
  "confidence": 0.91,
  "probabilities": [0.0, 0.0, 0.04, 0.21, 0.74],
  "gradcam_png_base64": "iVBORw0KGgo...",
  "recommendation": "Mutaxassis koʻrigiga yoʻnaltirilsin"
}
```

Qoʻshimcha endpoint'lar: `GET /health` (tayyorlik, qurilma, framing) va `GET /samples`
(demo uchun kuratsiya qilingan fundus galereyasi).

---

## Qanday ishlaydi

Texnik boʻlmagan mentor uchun, kod oʻqimasdan — toʻrt qadam:

1. **Retinani ajratish (Ben-Graham scale-radius crop, 288).** Fundus rasmida koʻzning aylana
   maydoni topiladi, qora chetlar kesiladi va retina diametri standart oʻlchamga keltiriladi.
   Shu bilan turli kameralar bir xil "koʻrinish"da modelga keladi.
2. **Tayyorlash.** Rasm `256×256` ga oʻlchamlanadi va ImageNet meʼyoriga koʻra normallashtiriladi
   — bu pretrained tarmoq kutgan format.
3. **Baholash (5-fold ansambl).** Beshta model rasmni alohida baholaydi va har biri **bitta uzluksiz
   son** (regressiya qiymati) chiqaradi. Ularning oʻrtachasi olinadi — ansambl yakka modeldan
   barqarorroq. Soʻng bu son `[0.5, 1.5, 2.5, 3.5]` chegaralarida butun ICDR darajaga
   yaxlitlanadi. Daraja `≥ 2` boʻlsa — **referable**.
4. **Tushuntirish (Grad-CAM).** Oxirgi konvolyutsion blokda model rasmning qaysi hududlariga
   "qaraganini" issiqlik xaritasi sifatida chiziladi (qon quyilishlari, ekssudatlar, neovaskulyarizatsiya)
   va asl rasm ustiga qoʻyiladi. Shifokor _nima uchun_ bunday baho berilganini koʻradi.

---

## Performance

| Koʻrsatkich | Qiymat | Izoh |
|---|---:|---|
| QWK (5-fold cross-validation) | `~0.92` | asosiy, himoyalanadigan raqam |
| Referable sezgirligi | `~0.92–0.95` | halol sarlavha raqami |
| No-DR recall | `~0.98` | sogʻlom holatni ishonchli oʻtkazadi |
| Ogʻir / proliferativ recall (per-grade) | `~0.48–0.59` | obyektiv qiyin, ammo **referable** deb belgilanadi |

> **Halol caveat.** APTOS held-out splitida QWK `0.93` va referable sezgirligi/spesifikligi
> `0.978 / 0.887` oʻlchangan, lekin u _in-distribution_ split boʻlgani uchun biz himoyalanadigan
> sarlavha sifatida `~0.92 QWK` va referable sezgirligi `~0.92–0.95` ni keltiramiz. Ogʻir va
> proliferativ darajalar haqiqatan qiyinroq, ammo muhimi — ular hech qachon "No DR" deb
> _past baholanmaydi_, balki **Severe/Proliferative · referable** deb toʻgʻri belgilanadi.

### Bu masalani soha qanday yechgan

- **Gulshan va boshq., _JAMA_ 2016** — chuqur CNN (Inception-v3), ~128 000 baholangan fundus
  rasm; referable-DR AUC `≈ 0.991`, sezgirlik/spesifiklik ~90% / ~98%. ARDA Tailand va Hindistonda
  klinik sharoitda prospektiv validatsiya qilingan.
- **Kaggle APTOS 2019 top yechimlari** — **regressiya** boshi + chegara yaxlitlash, `256–456px`
  kirish, Ben-Graham preprocessing, `2015 EyePACS` (~88k) ustida pretraining (eng katta ball
  richagi), pseudo-labeling va ansambllar → private leaderboard QWK `≈ 0.93`.
- **Datasetlar:** APTOS 2019 (3 662 rasm), EyePACS 2015 (~88k).

---

## Glaukoma shubhasi moduli (tadqiqot prototipi)

DR modelidan **alohida** ishlaydi: oʻz modeli, oʻz kartasi, oʻz xulosasi bor. U koʻruv nervi diskini topadi,
disk va ekskavatsiya chegarasini chizadi, vertikal nisbatni (vCDR) oʻlchaydi va eng koʻpi bilan
**"Glaukoma shubhasi"** deydi. Bu tashxis emas, "belgilar aniqlanmadi" esa glaukomani istisno qilmaydi.

Tashqi test: **PAPILA** (oʻqitishda ham, chegara tanlashda ham ishlatilmagan), glaukoma va sogʻlom koʻzlar.

| Koʻrsatkich | Qiymat (95% oraliq) | Reja talabi |
|---|---:|---|
| AUC | `0.815` (0.732–0.879) | ≥ 0.80, zoʻrgʻa bajarildi |
| AUC, faqat vCDR | `0.766` (0.667–0.853) | model bundan yaxshi boʻlishi kerak |
| Sezgirlik | `0.640` (0.505–0.756) | har 3 glaukomali koʻzdan taxminan 1 tasi oʻtkazib yuboriladi |
| Spetsifiklik | `0.870` (0.827–0.909) | |
| Disk toʻgʻri topildi | `100%` | ≥ 98%, bajarildi |
| vCDR oʻrtacha xatosi | `0.144` | ≤ 0.08, **bajarilmadi** |

- vCDR — taxminiy oʻlchov: dastur PAPILA shifokorlariga qaraganda kattaroq nisbat koʻrsatadi.
- Oʻzbekistonlik bemorlarda **tekshirilmagan**. Yangi kamerada shubha belgisi juda koʻp chiqishi mumkin,
  shuning uchun mahalliy, oftalmolog baholagan suratlarsiz klinik ishlatib boʻlmaydi.
- Barcha raqamlar: `backend/models/glaucoma_metrics.json` (uni faqat `evaluate.py` yozadi).

---

## Cheklovlar va xavfsizlik

- **Triage, tashxis emas.** Har bir natija yoʻnaltirish tavsiyasi bilan tugaydi; yakuniy qarorni
  oftalmolog qabul qiladi.
- **Rasm sifatiga bogʻliq.** Xira, fokusda boʻlmagan yoki yomon yoritilgan rasmlar natijani
  pasaytiradi.
- **Ogʻir darajalar qiyinroq** — ular referable deb belgilanadi, lekin aniq daraja ajratish qiyin.
- **Prospektiv klinik validatsiya kerak.** Held-out raqamlar in-distribution; mahalliy klinik
  validatsiya navbatda.
- **Maʼlumotlar maxfiyligi.** Fundus rasmlari tibbiy maʼlumot; ishlov berish maxfiylik talablariga
  rioya qilishi shart. Regulyativ ruxsat yoʻq — tadqiqot/taʼlim maqsadida.

---

## Texnologiyalar

| Qatlam | Stack |
|---|---|
| Konsol | React 18 · Vite · TailwindCSS |
| Xizmat | FastAPI · uvicorn · python-multipart |
| Engine | PyTorch · torchvision · SE-ResNeXt50 (regression, 5-fold) |
| Preprocessing | OpenCV · Pillow · NumPy (Ben-Graham scale-radius crop) |
| Explainability | Grad-CAM (oxirgi konvolyutsion blok) |
| Akseleratsiya | Apple Silicon MPS |

---

## Lokalda ishga tushirish

Backend `:8000` portda **ham API, ham qurilgan frontend**ni bitta origin'dan beradi — bitta URL
butun ilovani xizmat qiladi.

```bash
# 1) Frontend'ni qurish (dist/ ni hosil qiladi)
cd frontend
npm install
npm run build

# 2) Backend'ni ishga tushirish (UI + API, :8000)
cd ../backend
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
bash ../scripts/fetch_reference_model.sh
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Soʻng brauzerda `http://127.0.0.1:8000` ni oching. API hujjatlari `http://127.0.0.1:8000/docs`.

> Frontend'ni alohida dev rejimida ishlatish uchun: `cd frontend && npm run dev`.

---

### Serversiz versiya (brauzerda)

`browser/` papkasi modellarni foydalanuvchi brauzerida ishlatadigan statik sayt quradi: server kerak emas, surat qurilmadan chiqmaydi. Qurish tartibi `browser/build.py` boshida yozilgan. DR modeli siqilgani uchun natija serverdagidan ozgina farq qilishi mumkin (ARCHITECTURE.md §11).

## Repo tuzilishi

| Yoʻl | Mazmun |
|---|---|
| `backend/app/` | FastAPI xizmati, model runner, preprocessing, Grad-CAM |
| `backend/train/` | APTOS fine-tune pipeline va metrikalar; `glaucoma/` va `quality/` modullarini oʻqitish |
| `frontend/` | React · Vite · Tailwind konsoli (oʻzbekcha) |
| `presentations/` | Pitch deck (HTML) |
| `docs/img/` | Skrinshotlar va arxitektura diagrammasi |
| `ARCHITECTURE.md` | Dizayn shartnomasi (yagona manba) |

---

## Roadmap

- **APTOS + EyePACS** ustida toʻliq fine-tune.
- **Mahalliy klinik (prospektiv) validatsiya** — 500–1 000 anonim, oftalmolog baholagan rasm.
- **Pilot** — 1 region / 3–6 sayt, yiliga 30k–60k skrining.
- **Mavjud milliy skrining tarmogʻiga integratsiya.**
- **Glaukoma moduli** — mahalliy suratlarda tekshirish va chegarani sozlash.
- **Yangi modullar** — AMD, gipertenziv retinopatiya; Markaziy Osiyoga kengayish.

<div align="center">
<br/>
<sub><b>KoʻzNur</b> — koʻz nuri · Team Zeno · Umummilliy AI Hackathon, Guliston 2026</sub>
<br/>
<sub><code>TRIAGE · NOT DIAGNOSIS</code></sub>
</div>
