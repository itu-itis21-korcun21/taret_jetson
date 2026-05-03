# RCWS Labeling Guide (ontology v002)

Annotators read this before labeling. Emre owns the final QA pass.

## Classes

| ID | Name | Quick rule |
|----|------|------------|
| 0 | drone | Any rotary- or fixed-wing UAV. Quadcopter, hexa, fixed-wing UAV. NOT airplanes/helicopters. |
| 1 | bird | Any bird in flight. **CRITICAL class — label aggressively.** |
| 2 | airplane | Manned fixed-wing aircraft (commercial or general aviation). |
| 3 | helicopter | Manned rotary-wing aircraft. |
| 4 | background_confuser | *v3+ only* — kite, balloon, cloud edge, antenna, lens flare. |

## Bounding-box rules

1. **Tight boxes.** No more than 2-3 px of padding around the object.
2. **Separate boxes per object.** Swarm of drones → one box each.
3. **Skip objects <8 px on longest side.** Don't guess.
4. **Partial occlusion:** label only if >30% visible AND class is identifiable.
5. **Multiple overlapping, same class, IoU >0.80:** merge into one box. Different class → keep separate.
6. **Ground-level objects: SKIP.** RCWS monitors airspace only.

## Edge cases — the ones that burn us

### Bird vs drone confusion (most important)
- Bird carrying something can look like a drone. **Always zoom in.**
- Drone with motion-blurred props looks like a bird. Check the silhouette; drones have straight edges, birds have curves.
- When in doubt: flag for Emre review. Do NOT guess.

### Small targets
- 8-16 px objects: label if identifiable class/shape. If a blob, skip.
- Distance drones at >100m can look like dots. If no clear shape, skip.

### Airplane vs drone
- Commercial airliners are huge, leave contrails, high altitude → airplane.
- Small fixed-wing UAVs (<3m wingspan) → drone.
- General aviation (Cessna-like) → airplane.

### Helicopter edge cases
- Multi-rotor drones are NOT helicopters. Helicopter has a visible main rotor + tail rotor + fuselage big enough for a person.

## QA gates your batch must pass

| Check | Auto-action |
|-------|-------------|
| Bbox area <4 px² OR >80% of image | reject |
| Aspect ratio >15:1 | reject (accidental drag) |
| One class >90% of the whole batch | flag (lazy labeling?) |
| Same-class IoU >0.80 | auto-merge |
| Model at conf>0.7 detects an object, batch has 0 labels there | reroute to re-annotation |

## Format

YOLO txt, one row per object:
```
<class_id> <cx_norm> <cy_norm> <w_norm> <h_norm>
```
All normalized to [0, 1]. Class IDs match the table above.

## When to stop labeling and ping Emre

- Any image where bird/drone distinction is genuinely ambiguous.
- Any image with >10 objects (probably a flock or swarm — special handling).
- Any image that looks like military/restricted content (legal review needed).
- Any image where you can't tell if the object is airborne or ground-based.
