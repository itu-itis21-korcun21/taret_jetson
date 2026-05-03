# Detection Output JSON Schema

`scripts/detect_inference.py` is the **stable output boundary** of the
detection pipeline. It emits one JSON object per frame as a JSONL file.
Downstream perception/monitoring/review systems consume this contract.

## Versioning

The schema is versioned via the `schema_version` field. v0.1 is the current
contract. **Adding new optional fields is a minor (backward-compatible) change.
Removing or renaming fields is a major (breaking) change** and bumps the
major version. Consumers SHOULD reject records whose major version they do
not recognize.

## Per-frame record (one line of the JSONL)

| Field           | Type            | Required | Notes                                                 |
|-----------------|-----------------|----------|-------------------------------------------------------|
| `schema_version`| string          | yes      | `"0.1"` for this contract                             |
| `frame_path`    | string          | yes      | Absolute or repo-relative path to the source frame    |
| `frame_index`   | integer ≥ 0     | yes      | 0 for image inputs; per-frame index for videos        |
| `frame_shape`   | `[height,width]`| yes      | Source pixel dimensions before any resize             |
| `model`         | string          | yes      | Path to the model file used                           |
| `model_sha256`  | string (64 hex) | yes      | sha256 of the model file at inference time            |
| `imgsz`         | integer         | yes      | Inference input size                                  |
| `conf_thres`    | number ∈ [0,1]  | yes      | Score threshold applied                               |
| `iou_thres`     | number ∈ [0,1]  | yes      | NMS IoU threshold applied                             |
| `ts_ms`         | integer         | yes      | Wall-clock time of inference, ms since epoch          |
| `detections`    | array           | yes      | See "Detection object" below; may be empty            |

### Detection object

| Field      | Type                      | Required | Notes                                            |
|------------|---------------------------|----------|--------------------------------------------------|
| `xyxy`     | `[x1, y1, x2, y2]` floats | yes      | Pixel coords in source frame; `x2 ≥ x1`, `y2 ≥ y1` |
| `score`    | number ∈ [0, 1]           | yes      | Confidence                                        |
| `cls`      | integer ≥ 0               | yes      | Class index per `configs/data.yaml`               |
| `cls_name` | string                    | yes      | Human-readable class name                         |

## Stability guarantees (v0.1)

- `frame_path`, `frame_index`, `frame_shape`, `model_sha256`, `ts_ms` are
  **always** present. Consumers can use `(frame_path, frame_index)` as a
  uniqueness key.
- Pixel coordinates are in source-frame space, not resized space. Consumers
  do not need to reverse the inference resize.
- `detections` is an **unordered** array. Consumers MUST NOT assume a sort
  order. To sort by confidence: `sorted(d, key=lambda x: -x['score'])`.
- Empty detections (no objects) are encoded as `"detections": []`. The frame
  record is **still emitted** so consumers can count frames processed.
- Dropped/failed frames are NOT silently omitted. If a frame cannot be
  decoded, the record contains `"detections": []` and an `"error"` field
  (string). Consumers SHOULD treat such frames as "no decision".

## Out-of-scope (NOT in this schema)

The following are deliberately absent. They belong to downstream consumer
systems, not this detection contract:

- Track / lock identifiers
- Inter-frame association ("this is the same drone as 12 frames ago")
- Selection / target priority
- Any decision or recommendation
- Any actuation, signalling, or control output

## Example

```json
{
  "schema_version": "0.1",
  "frame_path": "/data/raw/.../session_20260429/0001.jpg",
  "frame_index": 0,
  "frame_shape": [1080, 1920],
  "model": "models/production/current",
  "model_sha256": "7c96c31f75ac22704712d3100fc405202431c4f8d184c075a8c5fd96d0a04d35",
  "imgsz": 640,
  "conf_thres": 0.25,
  "iou_thres": 0.45,
  "ts_ms": 1714423814123,
  "detections": [
    {"xyxy": [812.3, 244.7, 901.5, 312.1], "score": 0.86, "cls": 0, "cls_name": "drone"}
  ]
}
```

## Reference JSON Schema (draft-2020-12)

A machine-readable schema lives at `docs/detection.schema.json`. Validate a
JSONL with:

```bash
python -c "
import json, jsonschema
schema = json.load(open('docs/detection.schema.json'))
for line in open('detections.jsonl'):
    jsonschema.validate(json.loads(line), schema)
print('OK')
"
```
