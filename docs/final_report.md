# Final Report - Multi-Player Tracking for Basketball Video

**Project:** detect and track every player in broadcast basketball video, maintain a
consistent identity for each through occlusion and fast motion, and (as extensions)
track the ball and classify short segments into basic actions. Built on the
**SportsMOT** basketball subset.

This report consolidates Check-ins 1–3 and any follow-on improvements into one
narrative. The per-stage write-ups it draws from:

- Check-in 1 & 2 (framing, data, detector, tracker baselines): [`../README.md`](../README.md)
- Check-in 3 (Re-ID extension): [`../README.md`](../README.md) and [`checkin3_writeup.md`](checkin3_writeup.md)
- Detector training detail: [`training_procedure.md`](training_procedure.md)
- Tracker baselines: [`tracking.md`](tracking.md)
- Action-classifier stretch: [`classifier_writeup.md`](classifier_writeup.md)
- How to reproduce: [`../REPRODUCING.md`](../REPRODUCING.md)

---

## 1. Problem and motivation

Broadcast basketball is a hard multi-object tracking (MOT) problem: ten players move
fast, cross and occlude each other constantly, and the camera pans and zooms. The task
has two stages: **detect** every player in each frame, then **associate** detections
across frames so each player keeps one stable identity. On top of the core tracker I
planned two extensions: a **ball-trajectory** signal and an **action classifier** that
labels short segments (dribble / pass / shot / other) from player/ball trajectories.

**Motivation.** I wanted a deep-learning project in a domain I was interested in (basketball)
and a chance to explore computer vision topics, which I didn't get to in
undergrad. Using an existing annotated benchmark (SportsMOT) instead of
collecting data kept the neural-fundamentals baseline achievable while leaving time for any 
extensions I wanted to add on to the basic tracker.

**Success criterion (set in CI1):** a well-evaluated pipeline with clear failure analysis. I should
be able to explain the limits and behaviors of this system.

## 2. Data and evaluation

**Dataset.** SportsMOT basketball subset (MCG-NJU/SportsMOT, ICCV 2023; CC BY-NC 4.0),
720p/25fps broadcast footage in MOT-challenge format. Of the 80 basketball clips, only
30 have official train+val labels. The 50-clip official test split
withholds labels, so all work uses the 30 labeled clips.

**EDA (`notebooks/01_eda.ipynb`).** 24,941 frames, 227,673 player boxes, single
`player` class, **no ball annotations anywhere**, **67.7% of frames have a player–player box IoU > 0.3**
(pervasive occlusion), and 55.3% of tracks disappear and reappear under the same ID at least once

**Split discipline.** The first detector run leaked and used the official val split for *both*
early stopping *and* final metrics. I re-split **by source video** so clips
from one broadcast can't appear in more than one split, holding out the smallest-box
video for validation (closest to the test distribution) and reserving all 15
official-val clips as a test set:

| Split | Role | Videos | Clips | Frames (stride 3) |
|------|------|-------:|------:|------:|
| train | fit weights | 2 | 11 | 3,371 |
| val | early stopping | 1 | 4 | 761 |
| test | held-out metrics only | 4 | 15 | 4,191 |

**Metrics.**
- *Detection:* mAP50 / mAP50-95, precision & recall.
- *Tracking:* **HOTA** (primary, balances detection accuracy DetA and association
  accuracy AssA), with MOTA and IDF1 as secondary, plus ID switches (IDSW). Scored with
  **TrackEval**. Every tracker is run on **identical cached detections and the identical
  protocol**, so tracker-vs-tracker differences are purely the association logic.
- *Action classifier:* **macro-F1** under **clip-grouped 5-fold CV** (no clip appears
  in both train and val of a fold). Accuracy would be misleading given class imbalance.

## 3. Models

### 3.1 Check-in 2 baseline - fine-tuned detector + classical trackers

- **Detector:** YOLOv8n fine-tuned from COCO weights into a single `player` class
  (640px, AdamW, early-stopped ~epoch 14, ~11 min on an RTX 4060 Ti). Detail in
  [`training_procedure.md`](training_procedure.md).
- **Trackers:** (a) a **pure-IoU** tracker (SORT without the Kalman filter, my own) and
  (b) **ByteTrack** (Kalman motion + two-stage association), compared head-to-head on
  identical detections.
- **Naive baseline:** off-the-shelf COCO YOLOv8n as a generic "person" detector, to
  measure what fine-tuning buys.

### 3.2 Check-in 3 extension - learned appearance Re-ID

The advanced extension attacks the CI2 bottleneck directly: a trained player
**re-identification embedding** added to association.

- **Embedding:** **OSNet**, a Re-ID-specific CNN, initialized from **Market-1501
  person-ReID** weights and **fine-tuned on basketball** with ID cross-entropy + batch-hard triplet loss. 
  Trained on the 15 official-train clips only (110 train / 40 held-out identities), test clips strictly
  excluded.
- **Association:** cost = `α·(1 − IoU) + (1 − α)·cosine_distance(embedding, track_EMA)`,
  Hungarian assignment. **α = 1 reduces exactly to the CI2 IoU baseline** (verified bit-
  for-bit: HOTA 0.3308, IDSW 3433), so the appearance effect is cleanly isolated.
- **Motion:** an optional BoT-SORT-style constant-velocity prediction before the IoU
  term.

Full method in [`checkin3_writeup.md`](checkin3_writeup.md).

### 3.3 Stretch - ball detector + action classifier

- **Ball detector:** a from-scratch YOLO at imgsz 1280 (no ball GT exists in SportsMOT,
  so I hand-labeled ball boxes).
- **Action classifier:** a bidirectional **LSTM** (seed-ensembled) on player+ball
  trajectory features, compared against a **rule-based** classifier on the same features,
  over 600 hand-labeled segments. Detail in [`classifier_writeup.md`](classifier_writeup.md).

## 4. Results, comparisons, and failure analysis

### 4.1 Detector

| Detector (held-out test) | mAP50 | mAP50-95 | precision@0.25 | recall@0.25 |
|---|---|---|---|---|
| COCO zero-shot (person) | 0.698 | - | 0.532 | 0.823 |
| **Fine-tuned YOLOv8n** | **0.954** | 0.669 | **0.944** | 0.890 |
| Fine-tuned YOLOv8s | **0.961** | **0.691** | - | - |

Fine-tuning adds ~25 mAP50 points, almost entirely through **precision** (0.53 → 0.94):
the generic detector fires on referees, bench/coaches and crowd; the single-class fine-tune
learns to ignore them. Detection is *not* the problem.

### 4.2 Tracking - the core progression

All on the held-out 15 clips, identical detections, TrackEval:

| Tracker | HOTA | DetA | AssA | MOTA | IDF1 | IDSW |
|---|---|---|---|---|---|---|
| IoU baseline (CI2) | 0.331 | 0.700 | 0.157 | 0.808 | 0.287 | 3,433 |
| ByteTrack (CI2) | 0.382 | 0.661 | 0.222 | 0.825 | 0.394 | 1,815 |
| + learned Re-ID (CI3) | 0.459 | 0.690 | 0.305 | 0.800 | 0.504 | 2,328 |
| + motion | 0.484 | 0.690 | 0.340 | 0.803 | 0.535 | 2,013 |
| + tuned threshold (YOLOv8n) | 0.526 | - | 0.395 | - | 0.601 | 1,115 |
| + YOLOv8s + tuned threshold | **0.536** | - | **0.402** | - | **0.606** | **1,131** |

→ **HOTA 0.331 → 0.536 (+62%)**, with DetA essentially fixed (~0.69): the entire gain
is **association**, exactly the CI2 bottleneck. The appearance-only Re-ID step alone is
+39% over IoU / +20% over ByteTrack.

**Controlled comparisons**

- *Appearance weight α* (α = 1 is the appearance-off control = IoU baseline): HOTA and
  AssA rise **monotonically** as appearance is weighted more. α = 0.1 is best-balanced
  (lowest IDSW *and* high HOTA). At **α = 0 (pure appearance)**, HOTA keeps climbing to
  0.508 but **IDSW spikes to 3,976**. Appearance with no spatial prior over-merges
  identical-jersey teammates (the failure in 4.3).
- *Embedding init:* none (IoU) 0.331 → off-the-shelf Market-1501 **0.410** →
  basketball-fine-tuned **0.459**. Person-ReID pretraining delivers most of the gain
  and domain fine-tuning adds a further +0.049. **Both** the large-corpus backbone and
  domain adaptation matter, validating the strategy chosen to offset few source games.
- *Detector/threshold:* raising the operating threshold from 0.25 is the single biggest
  post-hoc lever (**+0.04 HOTA**). A larger detector like YOLOv8s only helps **best-vs-best**
  - at a *fixed* threshold it looked *worse* (HOTA 0.465) because its confidence
  calibration differs. 

### 4.3 Tracking failure analysis - same-team confusions are the residual

Assigning each GT player to a team by jersey-color clustering and labeling each
tracker's identity creates same vs cross-team confusions (`src/analyze_switches.py`):

| Tracker | cross-team share | cross:same ratio |
|---|---|---|
| IoU | 74.9% | ~3.0 : 1 |
| Re-ID | 63.4% | ~1.7 : 1 |

Appearance **preferentially removes cross-team confusions** (teams wear different
colors), shifting the residual error toward **same-team** cases. Teammates in identical
uniforms are near-indistinguishable by appearance, which matches the Re-ID sanity check
(Rank-1 ≈ 0.60 but mAP plateaus at ≈ 0.18) and the α = 0 IDSW spike. It is a
**structural limit, not a training shortfall.** I considered using jersey
numbers to differentiate same-team players, but clip quality was not consistent or good enough
for this to be viable (Section 5).

Other quantified modes (`src/analyze_failure_modes.py`): smallest-box-quartile detection
recall 0.927 vs ~0.96; per-clip HOTA correlates only weakly with box area (r = −0.19)
and not at all with occlusion rate (r = +0.00). Clip difficulty is driven by *which game*
(the women's-game clips are consistently hardest), a within-clip effect invisible at clip granularity.

### 4.4 Action classifier (stretch)

Macro-F1, clip-grouped 5-fold CV:

| method | macro-F1 |
|---|---|
| majority floor | 0.147 |
| rule-based | 0.401 |
| LSTM, player-only | 0.459 |
| LSTM, player + ball | 0.516 ± 0.015 |
| + bidirectional + ensemble | 0.555 ± 0.014 |
| **+ feature engineering** | **0.563 ± 0.009** |

The ball signal **fixes shots** (shot F1 0.45 → 0.75: it can see the ball go up) but
**not pass vs dribble**: that boundary needs the ball tracked *through* fast,
motion-blurred flight, which the detector can't keep up with. Two targeted fixes
(possession-transfer features; ball-trajectory smoothing) both failed for that root
cause, and scaling 600 → 800 labels left macro-F1 flat (0.563 → 0.554) - the classifier
is **feature-limited, not data-limited**. Honesty check: the ball detector scores mAP50
**0.889 on a same-video split but only 0.496 (recall 0.48) on a video-disjoint holdout**,
so the ball-dependent gains are a *within-venue* result.

## 5. Limitations and future work

- **Same-team identity (identical jerseys)** is the residual tracking failure - an
  appearance+motion ceiling. Temporal/transformer association or team-aware constraints
  could help; jersey-number OCR would target it directly but is not viable here (below).
- **Pass vs dribble** is bounded by ball-tracking reliability through fast motion, not
  by model capacity or label count. It's also easy for a model to conflate the two, since
  the action for certain types of passes can be very similar as the action for dribbling.
- **Small/distant players**: smallest-quartile recall 0.927 caps DetA (~0.69) and
  fragments tracks.
- **Domain diversity**: both the ball detector (0.889 within-venue → 0.496 cross-venue)
  and Re-ID are limited by few source games; more games would improve generalization -
  the single highest-leverage next step.
- **MOTA gap**: the appearance+motion tracker still trails ByteTrack slightly on MOTA
  (FP-dominated); a full Kalman filter would likely close the rest.

**Investigated and ruled out with evidence:**
- *Play-type classification (pick-and-roll etc.):* a 45-window labeling pilot found
  footage is transition-dominated (53%) with half-court types each only ~9%; collecting
  enough would need ~450 windows, more than the ~15 clips contain.
- *Jersey-number recognition:* an OCR legibility check over 300 crops found a
  confident-read rate of only **~12%** (17% even on the largest players) at 720p. The
  numbers are illegible exactly when needed. A higher-resolution source would change this.

## 6. Overall

| Stage | Metric | Result |
|---|---|---|
| Detector: COCO → fine-tuned | test mAP50 | 0.698 → **0.954** |
| Tracking: IoU (CI2) → best (CI3+) | HOTA | **0.331 → 0.536 (+62%)** |
| Tracking | ID switches | 3,433 → **1,131** |
| Action classifier: majority → LSTM | macro-F1 | 0.147 → **0.563** |

The project meets its CI1 success criterion: an honest, end-to-end pipeline where the
central claim (association, not detection, is the bottleneck) is identified in CI2,
**fixed with a learned Re-ID extension** in CI3 with controlled ablations, and the
residual limits - same-team jerseys, pass/dribble, domain diversity - are quantified
rather than hidden.

## 7. Reproducing & artifacts

Full environment, data access, pipeline, and a small demo path in
[`../REPRODUCING.md`](../REPRODUCING.md). Key evidence: `outputs/detector/*`,
`outputs/tracking/metrics.csv`, `outputs/tracking/ablation_{alpha,init}.csv`,
`outputs/tracking/viz/*` (per-tracker frames + side-by-side GIF), `data/actions/*`.
Environment: ultralytics 8.4.162, torch 2.5.1+cu121, torchreid, TrackEval, RTX 4060 Ti.
