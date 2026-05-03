# RUNTIME_INTEGRATION — v5 enson → pipeline-integrated runtime

**Dosya:** `runtime/rcws_drone_lock_v5_integrated.py`
**Kaynak:** `rcws_drone_lock_v5_enson.py` (Apple Notes'tan alindi)
**Amac:** Orijinal demo scripti; ML pipeline + SSB compliance + saha guvenligi katmanlariyla entegre etmek. Silahlar temsili, servo takip demo'su olarak kalir; hicbir offensive komut eklenmedi.

---

## 1. Ne degisti — tek sayfada

| # | Degisiklik | Nedeni | Hangi dokumanin karsiligi |
|---|-----------|--------|--------------------------|
| 1 | `ModelResolver` + SHA256 boot log | Saha'ya hangi model gittigi ispatlanabilmeli | SSB_COMPLIANCE §3, INTEGRATION §2.3 |
| 2 | `production/current` symlink'ten cozumleme (+ fallback) | Pipeline'dan uretilen modeli runtime otomatik alir; rollback <30 s | INTEGRATION §2.3 |
| 3 | `CLASS_RULES` hard-coded (drone=lock, bird=asla, heli=manuel) | Yanlis-lock diplomatik/fiziksel risk; config degil kod seviyesi | INTEGRATION §3.2, PRESENTATION §8 |
| 4 | `LockGate` — conf >= 0.70 + track_age >= 30 | Anlik false-positive'in lock'a gitmesi engellenmis olur | INTEGRATION §3.2 |
| 5 | `TrackAgeRegistry` — YOLO persistent ID + frame sayaci | Gate 4 icin "kac frame'dir goruyorum" olcumu | — |
| 6 | `SessionRecorder` — video + detections.jsonl + events.jsonl | Active-learning loop'un tek veri kaynagi | INTEGRATION §4.1, USAGE haftalik dongu |
| 7 | Track_id bazli LOCK eslestirme (once ID, sonra en yakin) | Kalabalik sahnede hedef karismasi engellenir | — |
| 8 | `Watchdog` — operator input yoksa MANUAL+center | Dead-operator durumunda sistem "donmus lock"ta kalmasin | INTEGRATION §5 yazilim checklist |
| 9 | `ServoSerial` no-ACK pause | STM32 suskunsa kor kor komut gondermek yerine dur | INTEGRATION §5 (bagimlilik kaybi fallback) |
| 10 | `RemoteCommander` UDP (allowlist: center/manual/lock_disable/emergency_stop) | "Uzaktan komuta" gereksinimi; offensive komut yok | Kullanici istegi + safety default |
| 11 | `--headless` + `--dry-run` CI smoke | Testte tek komutla dogrulama | — |
| 12 | CLI/ENV override (--model, --cam, --serial, RCWS_MODEL) | Jetson/Mac/CI farkli konfigurasyon tek binary | — |
| 13 | Model warmup (dummy frame) | Ilk gercek frame'de 1-2 saniyelik latency spike onlenir | — |
| 14 | `TensorRT .engine` reddi (explicit hata) | .engine = Jetson, .pt = dev; yanlis yukleme erken yakalanir | — |
| 15 | Graceful import (pygame/pyserial yoksa no-op) | Minimum dependency set; CI/headless surumunde kirilmaz | — |

Orijinalin fonksiyonel davranisi (manuel kontrol, Kalman-lite, HUD, occlusion prediction, trackbar tune panel) **bire bir korundu**. Sadece HUD'a 3 ek satir (`SES`, gate_reason banner, TID) ve 1 ek durum ("LOCK DISABLED (remote)") eklendi.

---

## 2. Neden bu degisiklikler "cok iyi ongorular"

### Degisiklik 1–2: Model hash + symlink cozumleme

**Ongorulen sorun:** Sahada bir FP insidenti oldugunda "hangi modeldi?" sorusunun cevabi olmazsa soruşturma durur. Orijinal script `~/Downloads/yolo26s_drone_v3_BEST.pt` hardcoded — bilgisayardan bilgisayara degisken, audit impossible.

**Cozum:** Boot'ta SHA256 yazdirir + events.jsonl'a dusurur + symlink'ten cozer. Bir yil sonra "olay X oldugunda model Y muydu?" sorusu 10 saniyede cevaplanir.

### Degisiklik 3–4: CLASS_RULES + LockGate

**Ongorulen sorun:** Demo'da "confidence 0.28 olan bir drone"un anlik spike'i LOCK komutunu tetikleyebilir. Saha'da bir kus 0.35 conf ile drone olarak etiketlenip lock'a gidebilir. Mevcut model bird AP'si 0.15 — yapısal zayıflık.

**Cozum:** Kilitlemek icin **iki** sart birden saglanmali: conf ≥ 0.70 **VE** track_age ≥ 30 frame (~1 saniye sureli stabil tespit). Operator [A]'ya bassa bile gate PASS etmezse kilit yok; HUD'da "LOCK BLOCKED BY GATE: conf_low:0.42<0.70" goster. Operator neden kilitlenmedigini **anlik** gorur.

Ayrica `CLASS_RULES` dict'i kodda sabit — "bird ile lock" elde etmek icin kod review + git commit gerekir, config dosyasi degistirerek olmaz. Bu, yazılım seviyesinde compliance guarantee.

### Degisiklik 5: TrackAgeRegistry

**Ongorulen sorun:** YOLO `model.track(persist=True)` ID atar ama yasini tutmaz. Gate 4 icin yas lazim.

**Cozum:** Basit dict (tid → frame count). 60 frame gorulmeyen ID atilir (TTL). 5 satirlik ek kod, hizli, allocation yok.

### Degisiklik 6: SessionRecorder

**Ongorulen sorun:** Active-learning pipeline her turret session'indan `camera_raw.mp4 + detections.jsonl + events.jsonl + session_manifest.json` bekler (INTEGRATION §4.1). Orijinal script **hicbirini uretmiyordu** — saha testi yapilsa bile pipeline'a donemezdi.

**Cozum:** `./sessions/<timestamp>/` altina 4 dosya yazar. MJPG codec fallback (avc1 yoksa), append-only jsonl, lock/unlock/gate_blocked/watchdog_trip event'leri log'lanir. Ertesi sabah `./rcws ingest sessions/...` → training pool direkt beslenir.

### Degisiklik 7: Track_id bazli LOCK matching

**Ongorulen sorun:** Iki drone yakin ucusuyor, frame'de sirasi degisiyor; orijinal kod "en yakin pozisyon" ile eslesiyor → birden lock baska drone'a atliyor.

**Cozum:** Once `lock.track_id == det.track_id` kontrol; yoksa fallback "en yakin + <200px". Sahada kalabalik senaryoda lock kararliligi kazanir.

### Degisiklik 8: Watchdog

**Ongorulen sorun:** Operator sistemden uzaklasir, pad'i bırakır; mevcut LOCK durumunda servo PID ile hareket etmeye devam eder — "unattended tracking" durumu olusur. Savunma uygulamasinda kabul edilemez.

**Cozum:** Pad'den 2.5 s input yoksa LOCK'u bırak, MANUAL'e dus. Heartbeat = stick hareketi veya buton. Olagan operator davranisiyla cakismaz (bas basa tutabilir), sadece gerçekten uzun passive durumda devreye girer.

### Degisiklik 9: Serial no-ACK pause

**Ongorulen sorun:** USB kablosu gevsedi, STM32 reset oldu, ACK gelmiyor — orijinal kod 50 Hz'te komut gondermeye devam eder. Fiziksel olarak servo hareket etmedigi halde yazilim "LOCK devam" goruntusu verir.

**Cozum:** 30 ardisik send'de ACK yoksa `paused=True`, HUD'da "(stale — paused)". Operator fark eder, mudahale eder. ACK gelince otomatik resume.

### Degisiklik 10: RemoteCommander (allowlist)

**Ongorulen sorun:** "Uzaktan komuta edilecek" gereksinimi var ama remote komut surface'i TANIMLI DEGILSE, turret firmware'ine rastgele byte yazabilecek her yoldan saldiri vektoru acar.

**Cozum:** UDP port (opt-in, `--remote-port 0` default = kapali). Allowlist: sadece **guvenlige-dogru** 5 komut. `fire`/`shoot`/`engage` komutu **yok** — kod review gerektirir eklemek icin. Unknown komut → `REJECT` log'a dusulur.

### Degisiklik 11–12: Headless + CLI

**Ongorulen sorun:** CI'da "kod bozuk mu" sorusunun cevabi yoktu. Orijinal script cv2 pencere acmadan hicbir sey calismazdi.

**Cozum:** `--headless --dry-run` → tek frame isler, dosyalari yazar, cikar. Pre-commit hook veya GitHub Actions'a ekleyebilirsin. CLI flag'leri: model yolu, kamera indexi, session root — tum isletim parametreleri compile-zamani degil run-zamani.

### Degisiklik 13: Warmup

**Ongorulen sorun:** YOLO ilk inference'ta MPS kernel compile + CUDA kernel cache warmup yapar. Ilk gercek frame'de 1-2 s latency spike → operator "sistem dondu mu?" sanir.

**Cozum:** Boot'ta dummy siyah frame ile model forward — gercek kamera frame'i geldiginde hazir.

### Degisiklik 14: .engine reddi

**Ongorulen sorun:** Biri `models/production/current` symlink'ini Jetson'da olusturulan `.engine` dosyasina yonlendirse, YOLO() yüklerken obscure hata verir (tracker etc.).

**Cozum:** `.engine` suffix'i gorulunce **explicit** hata: "Bu runtime .pt bekler." Anlamli hata mesaji = 30 dk debug yerine 30 saniyelik fix.

### Degisiklik 15: Graceful import

**Ongorulen sorun:** CI Docker image'da pygame olmayabilir. Orijinal `pygame.init()` top-level, import zamaninda patlar.

**Cozum:** `try/except`, pad devre disi kalir, klavye ile devam. Ayni sekilde `pyserial` lazy.

---

## 3. Riskler + eksikler (durust liste)

- [ ] **PID tuning** saha sartlariyla henuz kalibre degil — mevcut `KP=0.04, deadband=20` demo icin uygun; agir lens + rüzgar yukunde yetersiz kalabilir. Tune trackbar'i acik.
- [ ] **UDP remote'ta authentication yok** — lokal subnet'e sınırlı cihaz icin kabul edilebilir, internet-accessible olursa HMAC ekle.
- [ ] **Session disk dolma riski** — log rotation yok; 7 gunluk rolling cleanup cron'a eklenmeli.
- [ ] **Watchdog 2.5 s** hedefe kilitli anda "operator ellerinden cekti" diye yanlisca tetiklenebilir — saha testinde tune edilecek.
- [ ] **Track_age** YOLO tracker'inin stabiligi yeniden-identification olmadiginda gurultuludur (occlusion sonrasi yeni ID). Long-term tracking icin DeepSORT + embedding düşünülebilir (v6).
- [ ] **Model hash check boot'ta** ama runtime'da model degismiyor varsayimi — birisi calistigi sirada symlink'i degistirirse fark etmez. Runtime hot-reload v6.
- [ ] **Helicopter manuel-onay UI** henuz yok — mevcut sürümde `helicopter` tespiti sadece log'lanir, UI onay dialog'u yok.

---

## 4. Test calistirma (tek komut)

```bash
# Syntax
python3 -c "import ast; ast.parse(open('runtime/rcws_drone_lock_v5_integrated.py').read())"

# Import + args check (dependency'ler kurulu degilse bu kisim atlanir)
./runtime/rcws_drone_lock_v5_integrated.py --help

# Headless dry-run — kamera gerekli ama pencere acmaz, 1 frame yazar
./runtime/rcws_drone_lock_v5_integrated.py --headless --dry-run --no-serial

# Production-like run (Mac dev, joystick, servo, record ON)
./runtime/rcws_drone_lock_v5_integrated.py

# Remote komut testi (ayri terminal)
echo -n "center"         | nc -u -w1 localhost 7654
echo -n "emergency_stop" | nc -u -w1 localhost 7654
echo -n "fire"           | nc -u -w1 localhost 7654   # → REJECT log'a dusuler
```

---

## 5. Jetson deployment icin adim

Mac'te `.pt` ile calisir. Jetson'da:

1. `./rcws` ile bir model promote et → `models/production/current` `.pt`'ye isaret eder
2. `trtexec --onnx=... --saveEngine=...engine --fp16` (INTEGRATION §2.2)
3. **Jetson runtime ayri repo** (`rcws-turret-runtime/`) — bu script'in `.engine` destekli varyanti orada olacak
4. Bu script Jetson'da da **degismeden** calisabilir ama YOLO `.pt` üzerinden inference yapar (yavas). Üretim Jetson'da TensorRT engine isteyen ayri bir `ModelResolver` subclass yazilacak.

Kısaca: Bu dosya **Mac/lab dev + kontrollu saha demo** için üretilmistir. Full Jetson deployment bir sonraki aşamadir, ama provenance/gate/recording katmanlarinin hepsi Jetson'a da degistirilmeden tasinir.

---

## 6. Ozet (toplantiya hazir cumle)

> "Demo script'i bozmadan, 15 hedefli bir patch'le ML pipeline ile birlestirdik. Artik saha'ya giden her lock karari (a) model hash'i kaydedilmis, (b) conf + track-age gate'inden gecmiş, (c) session'a video+JSON olarak yazılmış, (d) operator timeout'unda otomatik bırakilan, (e) uzaktan sadece guvenlige-dogru komutlarla mudahale edilebilen bir sistem. Orijinal sürümün manuel kontrol + HUD davranisini kaybetmeden, SSB audit trail'inin tum uclari kod seviyesinde kapali."
