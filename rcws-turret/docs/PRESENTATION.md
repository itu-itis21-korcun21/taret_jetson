# PRESENTATION — Paydaş / SSB Sunumu Notları

Albatron Dynamics RCWS Counter-UAS ML Pipeline v2 için sunum içeriği.
Hedef kitle: SSB denetim, yönetim kurulu, teknik partner firmalar.

---

## Slide 1 — Problem tanımı

**Başlık:** "Mevcut model savunma ortamına uygun değil"

- RCWS görev: **ground-to-air** drone tespiti, birds/airplane/helicopter ayrımı, <2s tepki süresi
- v3 modelinin raporlanan metriği: **mAP 0.877**
- Raporlanan metrik **yanıltıcı** — 3 kritik sorun:

| Sorun | Etki |
|-------|------|
| 98K training'de sadece **89 kuş etiketi** (%0.1) | Modele "gökyüzündeki her hareketli şey drone'dur" öğretti |
| **0 helikopter etiketi** | Helikopter = drone olarak sınıflandırılıyor veya kaçırılıyor |
| Training data çoğunluğu **top-down** (Maciullo %57), deployment **ground-to-air** | Her gerçek saha karesi model için OOD |

**Mesaj:** Metrik 0.877 değil — saha performansı tahmini **0.60-0.70** birlikte FP patlaması.

---

## Slide 2 — Çözüm: v2 Disiplinli Pipeline

Tek cümle: **"Her kare kaynaktan dağıtıma kadar denetlenebilir."**

5 yapı taşı:

1. **Provenance audit** — `rcws audit` → her batch'in lisansı dosyada, SSB'ye hazır
2. **Dedup + honest split** — video çerçevelerinden kaynaklı sızıntı yok, metrikler dürüst
3. **4-gate promotion** — hiçbir model test edilmeden turret'e çıkmaz
4. **Active learning** — saha kayıtlarından otomatik retrain tetikleyici
5. **Tek komut (rcws CLI)** — 10 script değil tek entry-point, CI-friendly

---

## Slide 3 — Provenance: SSB Audit-Ready

```
data/raw/<kaynak>/source_manifest.json
├─ batch_id           ← unique identifier
├─ source_tier        ← T1_owned | T3_cc_licensed | T5_academic_eval_only | ...
├─ license_type       ← CC-BY-4.0, commercial_license, ... 
├─ license_url        ← link to license page
├─ license_verified_by ← Emre imzası
├─ download_date
├─ content_hash_sha256 ← audit-friendly
├─ approved_for       ← training | eval_only | deploy
└─ notes              ← her türlü özel durum
```

Audit komutu = **tek komut, tüm uyumluluk durumu**:
```
$ rcws audit
=== Provenance audit ===
  Manifests checked: 12
  Batches missing manifest: 0
  Errors: 0                ← HEDEF
```

---

## Slide 4 — 4-Gate Model Promotion

Hiçbir model tüm gate'leri geçmeden production'a çıkmaz:

| Gate | Kontrol | Ne olduğu |
|------|---------|-----------|
| **1. Aggregate** | mAP ≥ önceki, Precision ≥ 0.90, Recall ≥ 0.70 | Genel performans regresyon yok |
| **2. Per-class** | Drone korunur, bird iyileşir, helicopter ≥ 0.40 | Sınıf-bazlı sessiz regresyon yok |
| **3. Slice tests** | Ground-to-air mAP, bird FP rate, small-object recall | Deployment domain'inde sağlam |
| **4. Operational** | 30 dk turret testi, ≥30 FPS, ONNX export doğrulaması | Gerçek sistem testi |

**Kazanım:** Model regresyonu saha'ya ulaşmadan yakalanır. "Yanlış alarm veren model" riski yapısal olarak ortadan kalkar.

---

## Slide 5 — Active-Learning Döngüsü

```
Turret kamerası
    ↓ kayıt
Frame extraction + dedup
    ↓
v5 modeli üzerinde inference
    ↓ priority scoring
Uncertainty + FP suspects + bird candidates → Roboflow kuyruğu
    ↓ human etiketleme (5 dk/kare, ekip paralel)
Training pool
    ↓ 500 etiket biriktiğinde
Event-triggered retrain (Colab)
    ↓ 4-gate check
Production turret ← ONNX
    ↓
[döngü tekrar]
```

**Neden bu değerli:**
- Modeli **sahada** test ettikçe otomatik gelişiyor
- Sentetik veri yerine **gerçek deployment footage** ile eğitim
- Retrain kararı **veri-tetikli**, takvim değil → boşuna eğitim yapmıyoruz

---

## Slide 6 — Yol Haritası (3 ay)

**v4 → v5 geçişi:**

| Hafta | Ne oluyor | Sonuç |
|-------|-----------|-------|
| **1** | Provenance audit + dedup baseline | Gerçek v3 mAP'i biliyoruz |
| **2** | Turret'te 1 saat footage + 10 CC bird video | Ground-to-air + kuş verisi var |
| **3-4** | Label cycle 1 (2K bird + 200 turret) | v4 için yeterli veri |
| **5** | v4 training (Colab A100, 1280px) | İlk temiz model |
| **6** | Field test + hard neg mining | Saha'da gerçek rakamlar |
| **7-8** | Label cycle 2 + helikopter bootstrap | Helicopter class açılıyor |
| **9** | v5 training | Production adayı |
| **10-12** | 4-gate promotion + Jetson deployment | **Turret'te v5** |

**Teslim edilebilir metrikler (v5 hedefi):**
- Aggregate mAP@0.5: **≥ 0.85** (dürüst metrik)
- Bird AP@0.5: **≥ 0.60** (v3'te ~0.15)
- Helicopter AP@0.5: **≥ 0.40** (v3'te 0.00)
- Ground-to-air slice: aggregate'in 5 AP içinde
- Bird FP rate: <%10
- Jetson Orin Nano: **≥ 60 FPS**

---

## Slide 7 — Teknik Mimari Özet

```
┌─────────────────────────────────────────────┐
│ rcws CLI (tek entry-point)                  │
├─────────────────────────────────────────────┤
│ scripts/                                     │
│   audit | stats | ingest | extract | dedup  │
│   priority | mine-hn | split | gates        │
│   manifest | download-cc | active_loop      │
├─────────────────────────────────────────────┤
│ configs/                                     │
│   data.yaml | ontology | approved_sources   │
│   split_policy | promotion_gates | training │
├─────────────────────────────────────────────┤
│ data/                                        │
│   raw/ (immutable) → extracted → dedup       │
│   → labeled → splits                         │
├─────────────────────────────────────────────┤
│ models/                                      │
│   experiments/ → production/current (link)  │
│   promotion_log.jsonl                       │
└─────────────────────────────────────────────┘
       ↓ ONNX export            ↓ training
  Jetson Orin Nano         Colab T4 / A100
```

---

## Slide 8 — Risk tablosu + mitigasyon

| Risk | Şiddet | Mitigasyon (bu pipeline'da yapılan) |
|------|--------|-------------------------------------|
| Bird yanlış-pozitif (weapon system'de kritik) | **KRİTİK** | `mine-hn --pool bird_confusers` + slice_bird gate |
| Lisans ihlali → SSB bloklaması | **KRİTİK** | `rcws audit` + per-batch manifest |
| Inflated metrics (deduplike sızıntı) | **YÜKSEK** | `rcws dedup` + video_id-aware split |
| Domain gap (top-down vs ground-to-air) | **YÜKSEK** | `slice_ground_to_air` gate + turret_captures tier T1 |
| Model regresyonu | **YÜKSEK** | `rcws gates` — 4 gate zorunlu |
| Tek-kişi ML bağımlılığı | **ORTA** | Pipeline dokümante, CLI reproducible, manifest audit-trail |
| Colab session instability | **ORTA** | `save_period=5` checkpoint + Drive backup |

---

## Slide 9 — Yapmadığımız şeyler (bilinçli karar)

"Niye bunları yapmıyoruz?" soruları için hazırlık:

- **Twitter/X + Telegram scraping:** ToS ihlali + SSB blocker → yapılmıyor
- **Gemma-4 tehdit analizi gerçek-zaman:** 3-4s latency, 5.8GB mem → turret hedefi <2s; Gemma ayrı offline analiz kanalına
- **Retrain her hafta otomatik:** veri olmayınca retrain = israf → event-triggered (bkz. §11)
- **DVC / MLflow / Weights&Biases:** mevcut ölçekte overkill; JSON manifest + Drive backup yeterli (ölçek 500K+ olunca yeniden değerlendir)
- **400+ bird species class'ları:** RCWS kararı "target mi/değil mi" — fine-grained tanıma gereksiz

---

## Slide 10 — Çağrı (Close)

3 somut destek isteği:

1. **SSB veri paylaşım programı erişimi** → partner firma kayıt talebi
2. **Haftada 5 saat Emre harici annotator kapasitesi** (Roboflow crowdsource veya freelance) — etiketleme bottleneck
3. **Colab Pro+ veya 1 haftalık A100 kiralama** (production model için 1280px training)

**Bütçe etkisi:** Aylık ~$200-500 (çoğu annotator), 12 haftada v5 production'a.

---

## Appendix: SSB audit için hazır bulundurulacak dosyalar

- `configs/approved_sources.yaml` — tüm izinli kaynaklar
- `data/raw/*/source_manifest.json` — per-batch provenance
- `models/production/promotion_log.jsonl` — her promosyonun izi
- `active_learning/cycle_log.jsonl` — her retrain event'i
- `docs/SSB_COMPLIANCE.md` — uyumluluk argümantasyon belgesi
- `docs/pipeline_changelog.md` — versiyon farkları
