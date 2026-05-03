# Consumer API — reading detection output

This document is the contract for any **external (non-perception)** system
that consumes the output of `scripts/detect_inference.py`. It is read-only;
consumers do not call back into this repository.

> **Scope.** Consumers documented here cover monitoring, logging, search,
> review UIs, and analytics — i.e. systems that read detections and surface
> them to humans. Tracking, lock-on, target prioritization, or any actuation
> consumer is **out of scope** for this document and this repository. Such
> consumers, if they exist, live in a separate codebase under their own
> review.

## What you read

- A JSONL file (one JSON object per line).
- Schema: `docs/JSON_SCHEMA.md`, machine-readable in `docs/detection.schema.json`.
- The producer is `scripts/detect_inference.py`. Treat the file as
  append-only-by-frame-order; do not re-order records.

## Stable identifiers

| Identifier                          | Use                                    |
|-------------------------------------|----------------------------------------|
| `(frame_path, frame_index)`         | Per-frame uniqueness                   |
| `model_sha256`                      | Which model produced the record        |
| `schema_version`                    | Major-version compatibility check      |

## Recommended consumer pattern

```python
import json, jsonschema, pathlib

schema = json.loads(pathlib.Path("docs/detection.schema.json").read_text())
SUPPORTED_MAJOR = "0"

with open("detections.jsonl") as f:
    for line in f:
        if not line.strip():
            continue
        rec = json.loads(line)
        # Major-version gate — fail loudly on a breaking change
        major = rec["schema_version"].split(".")[0]
        if major != SUPPORTED_MAJOR:
            raise SystemExit(f"unsupported schema {rec['schema_version']}")
        jsonschema.validate(rec, schema)
        # Your read-only processing here
```

## Backpressure / streaming

For streaming consumers (live feeds), `detect_inference.py` flushes one record
per frame. Tail with:

```bash
tail -F detections.jsonl | jq -c .
```

The producer does NOT reorder, deduplicate, or batch. Consumers MAY do their
own deduplication on `(frame_path, frame_index)` if they replay logs.

## What consumers MUST NOT do

1. **Mutate the JSONL.** It is the audit trail.
2. **Infer identity across frames.** Records are independent. There is no
   `track_id`, `lock_id`, or any inter-frame field. Adding one is a consumer
   responsibility under its own review process — not a feature of this
   schema.
3. **Drop empty-detection frames silently.** They are present so consumers
   can count frames processed and detect outages (a long gap in `ts_ms`
   means inference stopped).
4. **Call back into the perception repo.** This repo does not expose any
   service surface beyond emitting the file.

## Operational notes for monitoring consumers

- `model_sha256` change between frames means the production model was
  swapped mid-stream. Treat as a checkpoint event in your timeline.
- A flat-line of `"detections": []` for a long period combined with low
  `ts_ms` deltas means inference is healthy but nothing is being seen.
- A flat-line of `"detections": []` combined with growing `ts_ms` gaps
  suggests inference is stalling. Surface to a human operator.
- Any record with an `"error"` field set is a frame the producer could not
  decode. Surface the count, not the contents.

## Example queries (read-side)

```bash
# Frames with at least one drone detection above 0.5
jq 'select(.detections[]? | .cls_name == "drone" and .score >= 0.5)' detections.jsonl

# Per-frame max score
jq -c '{frame: .frame_path, idx: .frame_index, max_score: ([.detections[]?.score] | max // 0)}' detections.jsonl

# Frames the model called drone but the consumer wants to flag for human review
jq 'select((.detections | length) > 0 and (.detections | map(.score) | max) < 0.6)' detections.jsonl
```

## Versioning

| Change                                     | Bump          |
|--------------------------------------------|---------------|
| Add a new optional field                   | minor (0.1 → 0.2) |
| Tighten a constraint (e.g. clamp range)    | minor             |
| Remove or rename a field                   | major (0.x → 1.0) |
| Reinterpret a field's units                | major             |

Consumers SHOULD pin to the major version they support and reject anything
else with a clear error rather than silently degrading.
