# SSB_COMPLIANCE — Savunma Sanayii Başkanlığı Uyumluluk Belgesi

Bu doküman Albatron Dynamics RCWS Counter-UAS ML pipeline'ının SSB denetimine (ve partner firma tedarik süreçlerine) nasıl hazır olduğunu açıklar. Amaç: Bir denetçi kapıdan girdiğinde, **hangi veriyi, nereden, hangi lisansla, ne zaman aldığımızı ve bunun hangi modele aktığını** tek bir komutla gösterebilmek.

---

## 1. Neden bu doküman var

Savunma ürününde ML modeli eğitimi, klasik yazılım geliştirmeden farklı bir uyumluluk boyutu taşır:

- **Model = türetilmiş çalışma.** Eğitim verisi kaynağının lisansı modele miras kalır.
- **Veri seti ≠ koddan daha az hassas.** Türkiye mevzuatı (KVKK, 5651, ihracat kontrol) eğitim verisi için de geçerli.
- **SSB kabul süreçleri** ürün değil, **tüm tedarik zincirini** denetler — eğitim verisi tedarik zincirinin parçasıdır.

Bu pipeline'ın tasarım ilkesi: **Her eğitim artefaktı provenance zincirinin bir kaydıyla sabitlenir.** Sürece sonradan uyumluluk yapıştırmak imkansız, baştan parçası olarak inşa edilir.

---

## 2. Provenance zinciri (uçtan uca)

```
Kaynak (dış dünya)
   │  lisans okundu, verified_by imzalandı
   ▼
data/raw/<batch>/source_manifest.json      ← TEK GERÇEK NOKTA
   │  rcws audit → PASS
   ▼
data/extracted/<session>/                  ← keyframes
   │  dedup_report.json (pHash)
   ▼
data/dedup/<run>/kept_images.txt
   │  import-labels (Roboflow export)
   ▼
data/labeled/manifest.jsonl                ← her kare için: source, video_id, license
   │  rcws split → split_vNNN.json
   ▼
data/labeled/splits/split_vNNN.json        ← train/val/test + slice etiketleri
   │  Colab training
   ▼
models/experiments/<exp>/                  ← weights + metrics + slice_report
   │  rcws gates → 4/4 PASS
   ▼
models/production/yolo26s_drone_vX.pt      ← imzalı promosyon
   │  promotion_log.jsonl append
   ▼
ONNX → TensorRT engine → Jetson            ← model hash check at boot
```

**Herhangi bir çıktıdan kaynağa geri izleme:**
```
production model
  → promotion_log.jsonl (hangi split_vNNN + experiment)
  → split_vNNN.json (hangi manifest.jsonl commit)
  → manifest.jsonl (hangi source_dataset)
  → data/raw/<batch>/source_manifest.json (lisans + verified_by)
```

---

## 3. Artefakt izlenebilirliği (audit trail dosyaları)

Bir denetçinin isteyeceği tüm dosyalar tek yerde:

| Dosya | İçerik | Doğrulama komutu |
|-------|--------|------------------|
| `configs/approved_sources.yaml` | Tier'lara göre izinli kaynaklar listesi (T1-T5) | manual review |
| `data/raw/<batch>/source_manifest.json` | Her batch için: lisans, URL, hash, approved_for | `./rcws audit` |
| `data/labeled/manifest.jsonl` | Her kare: path, source_dataset, video_id, classes | `./rcws stats` |
| `data/labeled/splits/split_vNNN.json` | Train/val/test + slice tags + commit hash | git log |
| `models/experiments/<exp>/metrics.json` | Full eval metrics per class + per slice | review |
| `models/production/promotion_log.jsonl` | Her production promotion: model hash, split_v, gates sonucu | append-only |
| `active_learning/cycle_log.jsonl` | Her retrain event'i: tetikleyen, yeni label sayısı, tarih | append-only |
| `docs/pipeline_changelog.md` | v1 → v2 yapısal değişiklikler | git log |
| `data/labeled/qa_reports/` | Dedup reports, split audit, label consistency | review |

Bunların **tümü git altında**. `git log --follow <dosya>` ile her satırın ne zaman, kim tarafından, hangi commit'te değiştiği görülebilir.

---

## 4. Per-dataset uyumluluk durumu (mevcut)

`./rcws audit` baseline çıktısına göre:

| Batch | Tier | Lisans | Approved for | Durum |
|-------|------|--------|--------------|-------|
| maciullo | **TODO_verify** | — | — | ⚠ license verification gerekiyor |
| mendeley | **TODO_verify** | — | — | ⚠ license verification gerekiyor |
| kaggle_birds_drone | **TODO_verify** | — | — | ⚠ license verification gerekiyor |
| nabirds | **TODO_verify** | academic research only | — | ⚠ may be eval_only |
| dut_anti_uav | **TODO_verify** | — | — | ⚠ v4'te kullanıldı, retrospective verify |
| ga_fly | **TODO_verify** | — | — | ⚠ v4'te kullanıldı, retrospective verify |
| halmstad | **TODO_verify** | — | — | ⚠ v4'te kullanıldı, retrospective verify |
| tarlanahad | **TODO_verify** | — | — | ⚠ license verification gerekiyor |
| zenodo_7477569 | T3_cc_licensed | CC-BY-4.0 | training | ✅ |
| coco_outdoors | T3_cc_licensed | CC-BY-4.0 | training | ✅ |
| visdrone | T5_academic_eval_only | academic | **eval_only** | ✅ (eval'de kullanım) |
| turret_captures | T1_owned | full_ownership_albatron | training | ✅ (template, ilk sessionla doldurulacak) |

**Aksiyon:** 7 batch için Emre'nin lisans orijinal sayfasını okuyup `verified_by: emre` imzası ile `source_manifest.json`'ı tamamlaması gerekiyor. `./rcws audit` errors = 0 olana kadar v5 training başlamaz (yapısal blocker).

---

## 5. Promosyon log format (append-only)

`models/production/promotion_log.jsonl` her satır bir promotion event:

```json
{
  "event_id": "promo_2026_04_20_001",
  "timestamp_utc": "2026-04-20T14:30:00Z",
  "model_version": "yolo26s_drone_v5",
  "model_path": "models/production/yolo26s_drone_v5_BEST.pt",
  "model_sha256": "a3f2...",
  "onnx_sha256": "7c91...",
  "trt_engine_sha256": "b843...",
  "experiment_id": "exp_v5_clean",
  "split_version": "split_v007.json",
  "split_sha256": "2e4a...",
  "manifest_sha256": "8f11...",
  "gates_result": {
    "gate_1_aggregate": "PASS",
    "gate_2_per_class": "PASS",
    "gate_3_slice": "PASS",
    "gate_4_operational": "PASS"
  },
  "prev_model_version": "yolo26s_drone_v4",
  "promoted_by": "emre",
  "approver_signature": "gpg:...",
  "rollback_to": "yolo26s_drone_v4_BEST.pt",
  "notes": "First clean-split model. Bird AP 0.15 → 0.62."
}
```

**Neden append-only:** Güvenilir denetim sadece log'un **değiştirilememesi** üzerine kurulabilir. Promosyonun geri alınması bile yeni bir event satırıdır, eski satır silinmez.

---

## 6. Active-learning cycle log

`active_learning/cycle_log.jsonl` — her retrain tetikleyicisi:

```json
{
  "cycle_id": "cycle_2026_04_20",
  "timestamp_utc": "2026-04-20T02:00:00Z",
  "trigger_type": "label_count | slice_regression | field_incident | scheduled",
  "trigger_details": {
    "new_labels_since_last": 520,
    "threshold": 500
  },
  "new_sources_added": ["turret_captures/session_20260418"],
  "manifest_delta_sha256": "...",
  "scheduled_experiment": "exp_v5_cycle_01"
}
```

Bu, "neden şu anda retrain ediyoruz" sorusuna verilen **programatik cevap**tır. Takvime göre değil, veri-tetikliyle.

---

## 7. Saklama politikası (retention)

| Veri sınıfı | Saklama süresi | Gerekçe |
|-------------|----------------|---------|
| `data/raw/*` source files + manifest | **Süresiz** (ürün ömrü + 10 yıl) | SSB audit retrospektif istek hakkı |
| `data/labeled/manifest.jsonl` tüm versiyonları (git) | Süresiz | model reproducibility |
| `models/experiments/*` training runs | En az 2 production generation | regression analizi |
| `models/production/*` tüm versiyonlar | **Süresiz** | incident investigation + rollback |
| `promotion_log.jsonl`, `cycle_log.jsonl` | Süresiz (append-only) | audit trail |
| Turret session recordings (ham video) | 90 gün local + 2 yıl archive | KVKK + incident replay |
| Deployment telemetry (per-frame detections) | 30 gün rolling | FP analizi |

KVKK not: Turret kayıtlarında insan görüntüsü bulunabilir (operatör, sivil). İnsan yüzleri içeren frame'ler **model eğitimine girmeden önce** ya blur'lanır ya da o frame atılır. Ground-to-air drone footage'ında pratikte bu sorun minimal ama politika hazır.

---

## 8. SSB denetçisinin muhtemel soruları + hazırlıklı cevaplar

**S1:** "v3 modeli 89 kuş etiketiyle nasıl eğitildi? Bu neden sorun değil?"
**C:** v3 modeli sorun. Bu yüzden v2 pipeline'ı yazıldı. Yeni modelin (v5) bird AP hedefi ≥0.60, gate_2 bunu zorunlu kılıyor. Bakınız: `docs/RCWS_ML_Pipeline_v2.md` §1, `configs/promotion_gates.yaml`.

**S2:** "Modelin eğitim verisi hangi ülkelerden geliyor? İhracat kontrol (EAR/ITAR) sorunu var mı?"
**C:** `configs/approved_sources.yaml` her kaynağın coğrafi ve lisans bilgisini tutar. Ticari olmayan akademik dataset'ler (T5_academic_eval_only) eğitime girmiyor — sadece eval'de. Commercial license'lı (T2) veya CC-BY (T3) kaynaklar eğitimde.

**S3:** "Bir insan yanlışlıkla drone olarak sınıflandırılırsa ne olur?"
**C:** (a) Ontology v002'de `person` explicit background class. (b) Slice test `slice_hard_neg` bu durumu ölçer. (c) Deployment'ta class=person tespit edilirse turret kontrol katmanı **lock yapmaz** (bkz. `docs/INTEGRATION.md` §3.2). Bu üç kat savunma.

**S4:** "Modelin belirli bir ülkenin İHA'sını tanıma garanti ediliyor mu?"
**C:** Hayır, model class = "drone" (form-factor bazlı). Ülke-bazlı ayrım fine-grained sınıflandırma ve bu ürünün scope'unda değil. RCWS operatör kararı manuel.

**S5:** "Ekipte bir kişi ayrılırsa model eğitim süreci durur mu?"
**C:** Hayır. `rcws` CLI tek entry-point, pipeline tamamen dokümante (`docs/USAGE.md`), tüm komutlar reproducible. Yeni bir ML mühendisi 1 günde pipeline'ı çalıştırabilir durumda.

**S6:** "Eğitim verisi içinde başka bir savunma şirketinin ticari sırrı olabilir mi?"
**C:** Hayır. Akademik dataset'lerin içinde askeri konvansiyonel ekipman görüntüsü yok. T1_owned turret_captures = Albatron'un kendi test alanından. Her batch'in `approved_for` alanı bu soruyu açıkça yanıtlar.

**S7:** "Modelin bozulduğunu (drift) nasıl anlarsınız?"
**C:** (a) Production telemetry: günlük slice metric alarm. (b) Active-learning cycle: FP patlaması = otomatik retrain tetikleyici. (c) `rcws gates` önceki metricleri karşılaştırır, regresyon yapısal blocker.

**S8:** "Kırmızı takım (red team) testi yapıldı mı?"
**C:** Roadmap Gate 4'te 30 dakikalık saha testi zorunlu. Ek olarak: bird_confuser + sky_confuser hard-negative pool'ları sistemin kendi kendine red-team yapması için var. Formal adversarial evaluation v5'ten sonra planlı.

---

## 9. İmzalar ve sorumluluk matrisi

| Karar noktası | İmza sahibi | Dosya |
|---------------|-------------|-------|
| Dataset lisans doğrulama | Emre (ML lead) | `source_manifest.json::license_verified_by` |
| Ontology değişikliği | Emre + ürün yönetimi | `configs/ontology_vNNN.yaml` + changelog |
| Promotion gate eşiklerini değiştirme | Emre + kalite yönetim | `configs/promotion_gates.yaml` git commit |
| Production promotion | Emre + saha test görevlisi | `promotion_log.jsonl::promoted_by` |
| Rollback onayı | Saha operasyon lideri | `promotion_log.jsonl` (yeni event) |
| SSB'ye audit paketi teslimi | CEO + Emre | `audit_package_YYYY-MM-DD/` |

---

## 10. Audit paketini üretme (tek komut hedefi)

v5 sonrası planlanan `./rcws export-audit` komutu şunları bir ZIP'e toplar:

```
audit_package_2026-MM-DD/
├── configs/                        # tüm YAML'ler
├── source_manifests/               # tüm data/raw/*/source_manifest.json
├── audit_output.txt                # `rcws audit` çıktısı
├── stats_report.json               # `rcws stats` çıktısı
├── promotion_log.jsonl
├── cycle_log.jsonl
├── split_versions/                 # son N split
├── production_models_metadata.json # hash'ler + path'ler (weights değil)
├── pipeline_changelog.md
├── SSB_COMPLIANCE.md               # bu doküman
└── signatures/
    ├── package_sha256.txt
    └── package.sig                 # GPG imza
```

Bu paket → SSB denetçisi için self-contained evidence.

---

## 11. Eksik olanlar (transparent gap log)

Dürüst olmak lazım. Şu an tamamlanmamış olanlar:

- [ ] 7 legacy dataset için license verification (Emre'nin yapacak iş)
- [ ] `rcws export-audit` CLI komutu (kod yazılmadı, tasarım var)
- [ ] GPG signing infrastructure (promotion_log.sig dosyaları)
- [ ] KVKK face-blur preprocess step (turret kayıtları gelmeden önce kurulacak)
- [ ] Formal adversarial robustness suite (v5 sonrası)
- [ ] Ekip çoklama: Şu an tek ML mühendisi. Pipeline bu single-point'i yapısal olarak yumuşatıyor ama kültürel olarak ikinci kişi lazım.

**Bu listeyi bilinçli olarak dokümana koyuyoruz.** SSB denetçisi boşluğu kendi bulursa güven kaybı; biz söylersek olgunluk göstergesi.

---

## 12. Referanslar

- `docs/RCWS_ML_Pipeline_v2.md` — mühendislik brief
- `docs/USAGE.md` — günlük kullanım
- `docs/PRESENTATION.md` — yönetim/paydaş pitch
- `docs/INTEGRATION.md` — Jetson + turret entegrasyon
- `configs/approved_sources.yaml` — onaylı kaynaklar
- `configs/promotion_gates.yaml` — 4-gate rules
- KVKK 6698 Sayılı Kanun — kişisel verilerin korunması
- 5651 Sayılı Kanun — internet içerik/veri yayını
- SSB Ar-Ge Yönergesi — savunma Ar-Ge süreç yönetimi
