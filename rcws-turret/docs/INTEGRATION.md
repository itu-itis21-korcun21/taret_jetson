# INTEGRATION — Turret + Jetson + ML pipeline entegrasyonu

Bu doküman ML pipeline çıktısının **fiziksel RCWS sistemine** nasıl bağlandığını anlatır.

---

## 1. Sistem mimarisi (genel)

```
┌──────────────────┐     ┌──────────────────┐
│  Turret camera   │────▶│  Jetson Orin     │
│  (USB/GMSL/IP)   │     │  Nano Super      │
└──────────────────┘     │  (inference)     │
                         └────────┬─────────┘
                                  │ detections + tracks
                                  ▼
                         ┌──────────────────┐
                         │  Turret control  │
                         │  (microcontroller│
                         │   + servos)      │
                         └────────┬─────────┘
                                  │ pan/tilt commands
                                  ▼
                         ┌──────────────────┐
                         │  RCWS mechanics  │
                         │  (az/el drive +  │
                         │   weapon trigger)│
                         └──────────────────┘

         ┌──────────────────┐
         │  Recording       │  ← tüm session'lar kaydedilir
         │  storage (SSD)   │     (active-learning loop besler)
         └──────────────────┘
```

---

## 2. Model deployment zinciri

### 2.1 Training → ONNX export (Colab)
```python
from ultralytics import YOLO
model = YOLO('best.pt')
model.export(format='onnx', imgsz=640, opset=12, simplify=True, half=False)
# Çıktı: best.onnx
```

### 2.2 ONNX → TensorRT engine (Jetson üzerinde)
```bash
# Jetson'da
/usr/src/tensorrt/bin/trtexec \
    --onnx=yolo26s_drone_v5.onnx \
    --saveEngine=yolo26s_drone_v5.engine \
    --fp16 \
    --workspace=4096 \
    --verbose
```

**Neden FP16:** Jetson Orin Nano Super'da tensor core'lar FP16 için optimize. INT8 daha hızlı ama calibration set gerektirir + accuracy düşüşü **RCWS için kabul edilemez**. FP16 sweet spot.

**Beklenen hız (640px, FP16, Orin Nano Super):** 70-100 FPS.

### 2.3 Engine → runtime inference
Jetson deployment servisi `rcws-turret-runtime/` (ayrı repo) — bu pipeline onun bir sonraki model dosyasını sağlar. Model atomik değişim:

```bash
# Jetson'daki deployment servisi symlink'i okur
/opt/albatron/rcws/models/current.engine  →  /opt/albatron/rcws/models/yolo26s_drone_v5.engine

# Yeni model test edildikten sonra:
systemctl stop rcws-turret
ln -sfn yolo26s_drone_v5.engine /opt/albatron/rcws/models/current.engine
systemctl start rcws-turret

# Rollback gerekirse:
ln -sfn yolo26s_drone_v4.engine /opt/albatron/rcws/models/current.engine
```

---

## 3. Inference → turret kontrolü protokolü

### 3.1 Output format
Inference servisi her frame için şunu yayınlar (JSON, UDP veya ROS2 topic):

```json
{
  "frame_id": 1824,
  "timestamp_ns": 1729348473123456789,
  "camera_frame_size": [1920, 1080],
  "detections": [
    {
      "class_id": 0,
      "class_name": "drone",
      "confidence": 0.87,
      "bbox_xyxy_px": [850, 420, 1020, 560],
      "bbox_cxcy_norm": [0.4876, 0.4537],
      "track_id": 42,
      "track_age_frames": 156,
      "track_velocity_px_per_s": [45.2, -12.1]
    }
  ]
}
```

### 3.2 Turret kontrol kararı (Gate 4 işletme kuralları)
Turret controller'ın uyacağı kural seti:

| Durum | Eylem |
|-------|-------|
| `class=drone` + `confidence ≥ 0.70` + `track_age_frames ≥ 30` | Pan/tilt lock + operator'a görsel uyarı |
| `class=drone` + `confidence < 0.70` | Track yap ama lock yapma |
| `class=bird` (any confidence) | **Hiçbir şey yapma** — Emre'nin kuralı: bird lock = yasak |
| `class=helicopter` (any confidence) | **Lock yasak** — manuel onay gerektirir (Cenevre + IFF) |
| `class=airplane` | Tanımla, log'la, hiçbir şey yapma |
| No detection for 30 frames | Son track'i unut |

**Bu kurallar neden bu kadar sıkı:** RCWS = weapon system. False lock = diplomatik olay, potansiyel insan kaybı. Pipeline'ın `promotion_gates.yaml` → `slice_bird` + `slice_hard_neg` gate'leri tam bu riski ölçüyor.

---

## 4. Kayıt + active-learning besleme

### 4.1 Her turret session'ı kaydediliyor
```
/var/lib/albatron/rcws/sessions/
  2026-04-20_14-30-00/
    camera_raw.mp4           # full session recording
    detections.jsonl         # her frame için model çıktısı
    events.jsonl             # operator actions, system events
    session_manifest.json    # metadata
```

### 4.2 Günlük rsync → ML pipeline
```bash
# crontab -e (her gece 02:00)
0 2 * * *  rsync -av --remove-source-files \
           turret-01:/var/lib/albatron/rcws/sessions/ \
           /Users/huseyinkorcun/tarer_learning/rcws-turret/data/raw/turret_captures/
```

### 4.3 Otomatik ingest
```bash
# Mac'te (her sabah Emre):
./rcws ingest data/raw/turret_captures/session_$(date -v-1d +%Y-%m-%d)* \
    --session-id $(date -v-1d +%Y%m%d)_turret_auto \
    --category drone --tier T1_owned
```

---

## 5. Sistem entegrasyon checklist'i

### Donanım tarafı (turret ekibi)
- [ ] USB3 / GMSL2 kamera → Jetson bağlantısı (latency <50ms)
- [ ] Kamera exposure auto-mode (sky için tuned) veya manual
- [ ] Jetson CPU/GPU termal monitoring (fan/heatsink)
- [ ] Bağlantı kaybı fallback (last-good-detection for 2s)
- [ ] Emergency manual override switch (ML devre dışı)

### Yazılım tarafı (runtime)
- [ ] Model hash check at boot — `current.engine` beklenenle eşleşiyor mu?
- [ ] Inference latency SLO alarm (>50ms için uyarı)
- [ ] Detection log rotation (7 günlük rolling)
- [ ] Session recording always-on (bir şey kaçırsak bile kayıtta)
- [ ] Systemd service + watchdog

### ML pipeline tarafı (bu repo)
- [ ] Rsync cron kurulu ve çalışıyor
- [ ] `./rcws status` otomatik mail/slack'e (haftalık)
- [ ] `./rcws audit` CI'da her PR'de çalışıyor (GitHub Actions veya local pre-commit)
- [ ] Production model promosyon log'u imzalı ve versiyonlu

---

## 6. Veri akış-kesme noktaları (kimin ne görebileceği)

SSB güvenlik sınıflandırmasına göre veri segmentasyonu:

| Veri sınıfı | Nerede | Kim erişebilir |
|-------------|--------|----------------|
| Session kayıtları (turret footage) | Jetson local SSD | Turret operatörü + Emre |
| Ingest edilmiş frames | Mac + Drive (`data/raw/`) | ML ekibi |
| Etiketli frames | `data/labeled/` | ML ekibi + annotator team |
| Training manifest + metrics | `data/labeled/manifest.jsonl`, `models/experiments/` | ML ekibi + yönetim |
| Production model weights | `models/production/` | ML ekibi + deployment ekibi |
| Provenance audit çıktısı | `data/labeled/qa_reports/` | **SSB audit'ine açılabilir** |

**Production modeli içinde eğitim verisinin izleri:** YOLOv8/26 backbone'ları training verisinden membership inference ile hassas veri sızdırmaz. Yine de, savunma ürünü için eğitim verisi SSB seviye-2 güvenlik sınıfında kalmalı.

---

## 7. Geri dönüş yolu (rollback) — her seviyede

| Sorun | Rollback yolu | Süre |
|-------|---------------|------|
| v5 modeli sahada FP patlattı | `ln -sfn v4_BEST.engine current.engine; systemctl restart rcws-turret` | <30 s |
| Yeni training run metricleri bozdu | `models/production/current` → önceki `.pt`'ye symlink | <10 s |
| Provenance audit fail ettikten sonra release oldu | `git revert <commit>` + eski production engine re-deploy | <5 dk |
| Dataset karışımı yanlış oldu | `split_vNNN.json`'ı eski version'a çevir, re-eval | 20-30 dk |
| Active-learning yanlış label'ları pool'a attı | `data/labeled/manifest.jsonl`'i commit-before-the-issue'ya rewind | <5 dk |

**Bu pipeline'ın garantisi:** Her değişiklik reversible, her model versiyonlu, her karar audit trail'de.
