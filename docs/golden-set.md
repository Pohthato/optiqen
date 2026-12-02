# Golden set: hand-labelled singles clips

Every capability gate in `docs/evaluation-protocol.md` is measured against these
clips. Build the set before trusting any model change. Target: **about 20
singles rallies**, 10–60 s each, **≥ 60 fps**, covering:

- tripod and **handheld** footage, portrait and landscape;
- behind-baseline elevated, low, side-on and corner placements;
- at least three phones, two venues, different lighting and floor colours;
- beginner, club and strong players; rallies of different lengths.

## Files

```
golden/<clipId>.labels.json    hand labels (this schema), tagged blind
golden/<clipId>.checked.json   the same labels after checking them against the analysis
results/<clipId>.json          the worker's job output for the same clip
```

Keep the source videos outside git (they are large and private); the labels and
results are small and belong in the repo or the team drive. `evaluation.evaluate`
reads only the blind files; `evaluation.hand_labels` scores the checked ones.

## The labeller

`tools/labeller/index.html` is a zero-install browser tool that writes this schema
directly — open the file in Chrome or Edge (no server needed; the Body step loads
its pose model from the internet the first time). Open the clip and check the
detected FPS against the phone's setting (keep the tab in front while it detects;
press **Detect** to retry, or type the value). Then work through the four steps
across the top; each shows what to do next and how far you are.

1. **Court** — pause on a clear frame and click the four corners of the singles
   court (the name to click is pre-selected; `back0` is the baseline nearest the
   camera, `sl`/`sr` the left/right singles sidelines as you look at the court —
   the labeller refuses corners that are mirrored or have the ends swapped). **Propose the rest** draws every
   other line where the geometry says it must be; drag any point that is off and
   **Accept**. A magnifier follows the cursor for precise clicks. Then **Save
   labels** and run the analysis from `worker/`; the Court panel shows the command
   with the clip's name filled in, and it can run while you tag the hits:
   `python analyse_rally.py "Clips/Clip 11.mp4" --golden "Clips/Clip 11.labels.json" --out "Clips/Clip 11.analysis.json"`.
   The analysis reads only the court points from the file.
2. **Hits** — **Find hits from audio** lists every racket "thwack". `N` jumps just
   before the next one (sound reaches the phone ~30 ms after the hit); step with
   `,` `.` to the frame where racket meets shuttle and click the shot (or press
   `1`–`9`, `0`). `X` skips a sound that isn't a hit (squeaks, a neighbouring
   court), `C` marks a hit the audio missed. Audio suggestions are a starting
   point, not the answer: watch each rally once at 0.5× and add any quiet hit
   they missed. For each hit:
   - **who hit it**: say who serves once, and each later hit is the other side's.
     Click a hitter to flip it; the hits after it that you have not flipped follow.
   - **its name**: a shot button or number key gives the plain name, or type your
     own ("backhand cross lift"). The list shows which scored name it counts as,
     or "not scored" (a "cut" may be a drop or a smash).
   - **cross, backhand, jump**: each not said, yes or no; click to cycle. A typed
     name with the word in it sets it to yes.
   - **where it came from**: a sound hint accepted, or added by hand.
3. **Rallies** — **Suggest rallies** groups hits by the pauses between them. For
   each, say the hit it ended on (choosing how it ended picks the last hit if you
   have not chosen one), how (in, out, into the net, or not seen), why (winner or
   let in when in; forced or unforced when out or in the net; or not sure), the hit
   where it turned if it did, and notes. The winner follows from the end and who
   hit it. `R` starts or ends a rally by hand.
4. **Body** — choose your player once. `B` goes to the next hit frame and fills in
   that player's skeleton; drag any joint that is off, right-click a joint you
   can't see (hidden), `Enter` to confirm. If nobody is detected, **Place joints
   by hand** asks for each joint in turn (`H` skips one).
5. **Shuttle** — click the shuttle on a few frames around each hit (see below).
6. **Check** — only once the hits and the rally are done. **Freeze blind labels**
   saves `<clipId>.labels.json` and locks it; it needs exactly one rally, since the
   analysis takes one rally per clip. From then on every edit is logged against
   the blind labels, and **Save labels** gives back the blind file unchanged.
   Court points, poses and shuttle clicks added after freezing go only into the
   checked file, so do the Body and Shuttle steps first.
   **Load analysis** takes the clip's `.analysis.json` (one of another video is
   refused) and lists where it disagrees with your blind labels: a hit only one
   side has, a different hitter, a name whose scored names leave out the
   analysis's call ("drop or lift" agrees with either), a cross, backhand or jump
   you said yes or no to where the analysis called the other, a different end
   (the hit it ended on, or how it ended or who won where you both said), and a
   different reason or turn (with the turn by the chances of winning beside it).
   An answer of "too close to call", or a question you left open, is not listed.
   Click an item to see its moment, then **Keep mine**, **Can't tell**, or
   **Change mine**, which opens the Hits or Rallies step on it until you press
   **Done**. Keep mine and Done both record the item as changed if your labels
   now differ from the blind ones there, and as kept if not. Adding or deleting
   a hit re-alternates the hitters after it, so check them. **Save checked
   labels** downloads `<clipId>.checked.json` once every item has an answer.
   **Start over** clears the clip in the labeller; saved files stay as they are.

**Save labels** downloads `<clipId>.labels.json`; work also autosaves in the
browser, the check included, and **Load labels** resumes a saved file. Shuttle
landing points are left `null` in this version.

## Labelling a clip

1. **Court keypoints** — on one clear frame, click as many named court
   intersections as are visible (`back0_sl` = near baseline × left singles
   sideline; rows `back0 long0 short0 short1 long1 back1`, columns
   `dl sl c sr dr`; net: `post_left_base post_left_top post_right_base
   post_right_top net_centre_top`). Pixel coordinates in the original video
   resolution. More points give a tighter calibration check. Each point
   records `timeMs`, the frame it was clicked on (the labeller fills it in);
   for handheld clips click all points on the same frame, since the camera
   moves between frames and the evaluation solves one frame at a time.
2. **Contacts** — the millisecond timestamp of every racket–shuttle contact,
   stepped frame by frame.
3. **Shots** — for each contact: the `hitter` (`near` or `far`), the `name` as
   written (empty when not named; it is scored as the first of `serve smash drop
   clear block drive lift push net` it contains, as either push or lift when it
   has both, and not at all when it says "cut"), the `marks` `cross`, `backhand`
   and `jump` (each `true`, `false` or `null` for not said), the `source` (`sound`,
   `added` or `hittimes`) and, when visible, where the shuttle landed in court
   metres (`x` across from the left singles line, `y` from the near baseline) or
   `null`.
4. **Rallies** — start/end time; the `end` (the hit it ended on and `how`: `in`,
   `out`, `net` or `null` when not seen), or `null` when not said; the `reason`
   (`winner` or `let in` when in, `forced` or `unforced` when out or in the net,
   or `null`); the `turn` (`null` when not said, `"none"`, or the time of the hit
   it turned on); `notes`; and the `winner` as seen from the camera (`near`,
   `far`, or `unknown`), which must follow from the end: the hitter of the last
   shot won if it came down in, the other player if it went out or into the net.
5. **Body poses** — `selectedPlayer` (`near` or `far`) and, for each hit, that
   player's 17 COCO joints (nose, eyes, ears, shoulders, elbows, wrists, hips,
   knees, ankles) as `[x, y, visibility]` in pixels: visibility `2` visible, `1`
   hidden but placed, `0` not labelled. Stored as
   `"poses": [{ "timeMs": 1200, "player": "near", "keypoints": [[x, y, v], …17] }]`.
6. **Shuttle** — on a few frames around each hit (130 ms before it, then 70,
   200 and 400 ms after), where the shuttle's head is, or that it cannot be seen
   on that frame. The labeller does not show the detector's guesses here, because
   they are what is being measured. Clicks land on screen pixels, so a bigger
   window gives more precise points. Stored as `"shuttlePoints": [{ "timeMs":
   1267, "x": 980.5, "y": 412.0 }, { "timeMs": 1300, "visible": false }]`.

## Format

```json
{
  "schemaVersion": 2,
  "clipId": "clip-001",
  "sourceFps": 60,
  "imageSize": [1920, 1080],
  "courtKeypoints": [
    { "name": "back1_sl", "x": 612.0, "y": 301.5, "timeMs": 0 },
    { "name": "back1_sr", "x": 1310.0, "y": 298.0, "timeMs": 0 }
  ],
  "contacts": [{ "timeMs": 1200 }, { "timeMs": 2100 }],
  "shots": [
    { "timeMs": 1200, "hitter": "far", "name": "serve", "marks": { "cross": null, "backhand": null, "jump": null }, "source": "sound", "landing": { "x": 2.4, "y": 9.8 } },
    { "timeMs": 2100, "hitter": "near", "name": "backhand cross lift", "marks": { "cross": true, "backhand": true, "jump": false }, "source": "added", "landing": null }
  ],
  "rallies": [
    { "startMs": 800, "endMs": 4300, "winner": "far", "end": { "timeMs": 2100, "how": "out" }, "reason": "unforced", "turn": "none", "notes": "" }
  ],
  "shuttlePoints": [
    { "timeMs": 1267, "x": 980.5, "y": 412.0 },
    { "timeMs": 1300, "visible": false }
  ]
}
```

`worker/test_golden.py` validates this example, so it cannot drift from the schema.
Version 1 files, with one `label` per shot and only a winner per rally, still load
in the labeller and in `evaluation.evaluate`.

A checked file is the same schema plus a `checked` object: `analysis` (the analysis
file's name and the SHA-256 of its bytes), `listed` (each disagreement resolved:
`field`, `timeMs` or `null` for the rally, `mine`, `theirs`, and `outcome` `kept`,
`changed` or `cantTell`) and `changes` (every edit after freezing: `timeMs`,
`field`, `before`, `after`, and `analysisSaid`, the analysis's answer when the edit
was made from the list, else `null`). The fields are `hit`, `hitter`, `name`,
`marks.cross`, `marks.backhand`, `marks.jump`, `end`, `reason` and `turn`.

## Scoring hand labels

From `worker/`, one `labels=analysis` pair per clip:

```bash
python -m evaluation.hand_labels "Clips/Clip 11.labels.json=Clips/Clip 11.analysis.json"
```

It scores the analysis against the blind labels and, when `Clip 11.checked.json`
sits beside them, against the checked ones too, then prints "changed after seeing
the analysis: n of m listed, k to the analysis's answer", where k counts the
changed items on which the checked labels now say what the analysis said. What you
could not tell is left out of the checked score. Read the two lines as bounds: the blind one
counts your own misses against the analysis, the checked one may count a doubtful
change in its favour, and the true accuracy lies between them.

## Running the baseline

1. Run each clip through the current worker (local `python worker/handler.py`
   test job or RunPod) and save the job output as `results/<clipId>.json`.
2. From `worker/`:

```bash
python -m evaluation.evaluate --golden ../golden --results ../results --out ../baseline-report.json
```

The report gives, per clip and in aggregate: contact precision/recall/F1 at ±33
and ±100 ms, and shot macro-F1. Missed and unverified predictions count as wrong,
and a verified shot with no labelled shot near it counts as a false claim. The
aggregate numbers pool the counts over all clips rather than averaging per-clip
scores. Each clip also shows the camera solved from your labelled points
(`calibration`: tier, pixel RMS, leave-one-out floor error) next to the worker's
own camera summary (`workerCamera`). Commit the baseline report before changing
any model so every later phase can show lift.

## Scoring the shuttle detector

From `worker/`, with the TrackNetV3 weights in `worker/weights/`:

```bash
python detect_shuttle.py ../clips/clip-001.mp4 --out ../results/clip-001.shuttle.json
python -m evaluation.shuttle --golden ../golden/clip-001.json --detections ../results/clip-001.shuttle.json
```

A clicked shuttle counts as found when a detection is within the TrackNet tolerance (4 px at the
network's 512 px width: 15 px on a 1920 px video). The report gives recall over the frames you
saw the shuttle on, precision over all detections on labelled frames, the median and 90th
percentile pixel error, false alarms on frames marked "can't see it", and how many finds came
from filled gaps.
