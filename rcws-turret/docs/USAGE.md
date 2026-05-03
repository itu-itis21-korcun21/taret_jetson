# USAGE — Günlük kullanım rehberi

Her komut tek entry-point üzerinden: `./rcws <subcommand> ...`. Tek binary, tüm pipeline.

## Kurulum (bir kere)

```bash
cd /Users/huseyinkorcun/tarer_learning
python3 -m venv .venv
.venv/bin/pip install -r rcws-turret/requirements.txt
export PYTORCH_ENABLE_MPS_FALLBACK=1   # Mac MPS için
```

Shell'ine alias ekle (opsiyonel, ama hayatı kolaylaştırır):
```bash
echo 'alias rcws="$HOME/tarer_learning/rcws-turret/rcws"' >> ~/.zshrc
echo 'export PYTORCH_ENABLE_MPS_FALLBACK=1' >> ~/.zshrc
```

## Komut haritası

| İstediğin | Komut |
|-----------|-------|
| Yardım | `./rcws help` |
| Provenance audit (her yeni veri batch'inden sonra) | `./rcws audit` |
| Dataset istatistikleri | `./rcws stats --manifest data/labeled/manifest.jsonl` |
| Active-learning durumu (retrain tetiklendi mi?) | `./rcws status` |
| Yeni veri kaynağını pipeline'a sok | `./rcws ingest <dir> --session-id SID --category drone` |
| Etiketlenmiş veriyi training pool'a çek | `./rcws import-labels <dir> --source-dataset turret_captures` |
| Retrain cycle'ını logla | `./rcws record-cycle --metrics m.json --experiment exp_v5 --model-path w.pt` |
| Video → keyframes | `./rcws extract input_dir output_dir --category bird` |
| pHash dedup | `./rcws dedup images_root --out-dir data/dedup/run01` |
| Priority scoring (AL) | `./rcws priority frames_dir weights.pt --top-k 500` |
| Hard negative madenciliği | `./rcws mine-hn frames weights.pt --pool bird_confusers` |
| Train/val/test split | `./rcws split --manifest data/labeled/manifest.jsonl` |
| Model promotion gate check | `./rcws gates --metrics m.json --slices s.json` |
| Yeni batch için manifest oluştur | `./rcws manifest --dir data/raw/foo --batch-id X --tier T3_cc_licensed --license-type CC-BY-4.0 --verified-by emre` |
| YouTube CC video indir | `./rcws download-cc --query "bird flight" --out data/raw/youtube_cc_birds/s1 --category bird --max 10` |

## Tipik haftalık döngü

```bash
# Pazartesi — turret'ten yeni kayıt geldi
./rcws manifest --dir data/raw/turret_captures/session_$(date +%Y%m%d) \
    --batch-id TURRET-$(date +%Y%m%d) --tier T1_owned \
    --license-type full_ownership_albatron --verified-by emre

./rcws ingest data/raw/turret_captures/session_$(date +%Y%m%d) \
    --session-id turret_$(date +%Y%m%d) --category drone --tier T1_owned

# Roboflow'a yükle, ekibe dağıt, 3-5 gün sonra geri al
# ...

# Cuma — etiketleri merge et
./rcws import-labels ~/Downloads/roboflow_export \
    --source-dataset turret_captures --tags ground_to_air

./rcws status
# → "≥500 new labels → STANDARD RETRAIN" çıkarsa Colab'ı aç
```

## Yeni bir akademik dataset geldiğinde

```bash
# 1. İndirdiğin dizinin altına koy + manifest yaz
./rcws manifest --dir data/raw/det_fly \
    --batch-id DETFLY-2026-001 \
    --tier T3_cc_licensed \
    --license-type CC-BY-4.0 \
    --license-url https://... \
    --source-url https://github.com/... \
    --verified-by emre \
    --approved-for training \
    --notes "Drone-to-drone detection, hava-hava görüş"

# 2. Audit — tier tanımlı, license dolu mu?
./rcws audit

# 3. AL pipeline'a sok
./rcws ingest data/raw/det_fly \
    --session-id detfly_2026_001 \
    --category drone --tier T3_cc_licensed

# 4. Top 500 frame'i unlabeled_pool/ altında gör
ls active_learning/unlabeled_pool/detfly_2026_001/ | wc -l

# 5. Roboflow'a yükle → etiketle → import-labels
```

## Model promotion (v5 eğitimi tamamlandığında)

```bash
# Colab'dan eval çıktısını indir (metrics.json + slice_report.json)
./rcws gates \
    --metrics models/experiments/exp_v5_clean/metrics.json \
    --slices  models/experiments/exp_v5_clean/slice_report.json \
    --gates   configs/promotion_gates.yaml \
    --prev-metrics models/production/yolo26s_drone_v3_metrics.json

# Eğer tüm gate'ler PASS → production'a al
cp models/experiments/exp_v5_clean/weights/best.pt \
   models/production/yolo26s_drone_v5_BEST.pt
ln -sfn yolo26s_drone_v5_BEST.pt models/production/current

# Cycle'ı logla
./rcws record-cycle \
    --metrics models/experiments/exp_v5_clean/metrics.json \
    --experiment exp_v5_clean \
    --model-path models/production/yolo26s_drone_v5_BEST.pt \
    --note "First clean-split model. Bird AP 0.15 → 0.62."
```

## Colab workflow

Two notebooks:
- [`notebooks/colab_dedup_baseline.ipynb`](../notebooks/colab_dedup_baseline.ipynb) — v3 honest baseline (çalıştır, sonucu paylaş)
- [`notebooks/rcws_yolo26_v5_pipeline.ipynb`](../notebooks/rcws_yolo26_v5_pipeline.ipynb) — v5 training pipeline

Her ikisi de Drive'dan `RCWS_YOLO26/rcws-turret/` klasörünü okur. Repo'yu Drive'a push etmek için:
```bash
# Mac'ten Drive'a sync (rclone veya manuel kopya)
rclone sync rcws-turret/ drive:RCWS_YOLO26/rcws-turret/ --exclude ".venv/**"
```
