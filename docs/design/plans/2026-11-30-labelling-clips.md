# Labelling Clips Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make `tools/labeller` the one place to label a rally clip: tagged blind, frozen, then checked against the rally analysis, with both label files scored by `evaluation/hand_labels.py`.

**Architecture:** The golden schema gains version 2 (hitter, written name, marks and source per hit; end, reason, turn and notes per rally; a `checked` block in checked files). Python reads and scores label files instead of `hittimes.txt`. The labeller's pure logic grows in `labeller-core.js` (hit and rally fields, change log) and a new `labeller-check.js` (matching, disagreements, checked export); `index.html` gets the new fields and a Check step.

**Tech Stack:** Python 3 (unittest) in `worker/`; plain JavaScript UMD scripts and one HTML page in `tools/labeller/`, tested with vitest, cross-checked against Python through the existing `runPython` helper.

**Spec:** `docs/design/specs/2026-11-30-labelling-clips-design.md`

## Global Constraints

- The labeller stays a zero-install page opened from disk; logic lives in DOM-free UMD scripts loaded as classic scripts and tested under vitest.
- Nothing from an analysis reaches the page before `freeze`: only `labeller-check.js` reads an analysis, and only the Check step calls it.
- Rules that exist in both languages are cross-checked by vitest calling Python: `labels_for`/`labelsFor`, `match_events`/`matchTimes`, `validate_golden`/`validateGolden`.
- Matching: `TOLERANCE_MS = 250` (labelled to found hit, inclusive, closest pairs first), `SHOT_WITHIN_MS = 100` (found hit to its shot).
- Label files: `worker/Clips/<clip>.labels.json` (blind) and `worker/Clips/<clip>.checked.json`, git-ignored, never committed. `hittimes.txt` and `reasons.txt` are the user's files: stop reading them, do not delete them.
- Version 1 golden files stay valid.
- Every task is one commit: stage only its files (the tree always has unrelated uncommitted work), no AI attribution, verify the commit in a clean `git worktree` (junction `node_modules` and `worker/weights` in), check `git log` for other sessions' commits, then `git fetch . feature/shuttle-3d:main` and `git push origin main feature/shuttle-3d`.
- Verify only what a task touches. TS: `npx vitest run tools/labeller` and `npx tsc --noEmit`. Python, from `worker/`: the modules the task names. `test_shot_names` is slow under load; run it with `OMP_NUM_THREADS=4` and one retry. No benchmark during verification.
- Prose in docs and UI: plain words, no em dashes.

## Schema version 2

Every task uses this shape; Task 1 makes it valid in Python, Task 3 writes it from the page.

```json
{
  "schemaVersion": 2, "clipId": "Clip 11", "sourceFps": 30, "imageSize": [1920, 1080],
  "courtKeypoints": [],
  "contacts": [{ "timeMs": 1170 }, { "timeMs": 1820 }],
  "shots": [
    { "timeMs": 1170, "hitter": "far", "name": "serve", "marks": { "cross": null, "backhand": null, "jump": null }, "source": "sound", "landing": null },
    { "timeMs": 1820, "hitter": "near", "name": "half dive block", "marks": { "cross": true, "backhand": false, "jump": null }, "source": "added", "landing": null }
  ],
  "rallies": [{ "startMs": 570, "endMs": 3320, "winner": "near", "end": { "timeMs": 1820, "how": "in" }, "reason": "winner", "turn": null, "notes": "" }],
  "checked": {
    "analysis": { "file": "Clip 11.analysis.json", "sha256": "<64 hex digits>" },
    "listed": [{ "field": "name", "timeMs": 1820, "mine": "half dive block", "theirs": "net", "outcome": "kept" }],
    "changes": [{ "timeMs": 1820, "field": "marks.cross", "before": null, "after": true, "analysisSaid": "cross" }]
  }
}
```

- v2 `shots` have no `label`; contacts and shots hold the same times.
- `source`: `sound` | `added` | `hittimes`. `end.how`: `in` | `out` | `net` | `null` (not seen). `reason`: `winner` | `let in` (only with `in`) | `forced` | `unforced` (only with `out` or `net`) | `null`. `turn`: `null` (not said) | `"none"` | a shot's `timeMs`.
- `winner`: the end hit's hitter when `in`, the other player when `out` or `net`, `unknown` when there is no end or `how` is null.
- `field`: `hit` | `hitter` | `name` | `marks.cross` | `marks.backhand` | `marks.jump` | `end` | `reason` | `turn`. `outcome`: `kept` | `changed` | `cantTell`. `checked` appears only in checked files.

## Review Focus

- An autosave from the old labeller (contacts with `label`, no hitter) restored into the new page: it must upgrade, not crash or lose hits. Test in Task 3.
- An analysis file for another video loaded in Check: the page must refuse it by name, not list every hit as missed. Test in Task 4.
- An analysis that found no shots (`shots: []`, `summary.end` null): Check says so and the checked file is a copy of the blind one. Test in Task 4.
- Adding or deleting a hit after freezing: the change log must record it, and the blind snapshot must not move. Test in Task 4.
- Reloading the page mid-check: the frozen state, blind snapshot and list survive the autosave. Test in Task 4.

---

### Task 1: Golden schema version 2 in Python

**Files:**
- Modify: `worker/evaluation/golden.py`, `worker/evaluation/evaluate.py:62-89`, `worker/evaluation/hand_labels.py` (import `labels_for` from golden; `NAME_WORDS` moves)
- Test: `worker/test_golden.py`, `worker/test_evaluate.py`, `worker/test_track_camera.py`, `worker/test_hand_labels.py` (the `labels_for` test moves to `test_golden.py`)

**Interfaces:**
- Produces, in `evaluation.golden`: `SCHEMA_VERSIONS = (1, 2)`, `SOURCES`, `HOWS`, `REASONS`, `MARKS = ("cross", "backhand", "jump")`, `FIELDS`, `OUTCOMES` (values as in Schema version 2); `labels_for(name: str) -> tuple[str, ...]` (moved unchanged with `NAME_WORDS`); `shot_label(shot: dict) -> str`; `winner_of(hitter: str, how: str | None) -> str`; `validate_golden(doc) -> list[str]` for both versions.

- [ ] **Step 1: Write the failing tests**

In `test_golden.py`: `test_a_version_2_document_is_valid` (the Schema version 2 example with a 64-hex sha256 gives `[]`); `test_version_2_errors` with one broken copy per case, asserting an error containing the quoted text: name `3` ("name"), hitter missing ("hitter"), marks `{"cross": 1, ...}` ("marks"), marks missing `jump` ("marks"), source `"guess"` ("source"), a shot time that is no contact ("contact"), `end.timeMs` that is no shot ("end"), how `"long"` ("how"), reason `"forced"` with how `"in"` ("reason"), winner `"far"` when the near hitter's shot ended `in` ("winner"), turn `999` ("turn"), sha256 `"abc"` ("sha256"), outcome `"maybe"` ("outcome"), field `"colour"` ("field"); `test_shot_label` (`{"label": "drop"}` gives `"drop"`; v2 names `"cross push/lift"` gives `"push"`, `"backhand cut off cross"` gives `"other"`); `test_winner_of` (`("near", "in")` near, `("near", "net")` far, `("far", None)` unknown); the moved `labels_for` cases unchanged.

In `test_evaluate.py`: `test_version_2_truth_labels_come_from_the_names`: `_shot_labels` on a v2 golden whose names are `"lift"` and `"jump smash"` gives `y_true` starting `["lift", "smash"]`.

In `test_track_camera.py`: `test_hits_in_a_label_file_leave_the_court_points_alone`: `keypoint_frame(doc)` equals `keypoint_frame` of the same doc with `contacts`, `shots` and `rallies` emptied.

- [ ] **Step 2: Run them and see them fail**

Run (from `worker/`): `python -m unittest test_golden test_evaluate test_track_camera test_hand_labels`
Expected: FAIL (unknown schemaVersion 2; no `shot_label`, `winner_of`; `labels_for` not in golden).

- [ ] **Step 3: Implement in `golden.py`**

Version 1 checks stay as they are. Version 2 adds the per-shot and per-rally checks listed in Schema version 2, the contact/shot time agreement, and the `checked` block (`analysis.file` non-empty string, `sha256` 64 lowercase hex digits, each listed item's `field`, `outcome` and numeric or null `timeMs`, each change's `field` and `timeMs`). `shot_label` returns `shot["label"]` when present, else the first of `labels_for(shot["name"])` or `"other"`. `evaluate._shot_labels` builds `y_true` with `shot_label`.

- [ ] **Step 4: Run them and see them pass**

Run: `python -m unittest test_golden test_evaluate test_track_camera test_hand_labels`
Expected: OK.

- [ ] **Step 5: Commit, verify and push**

`git add worker/evaluation/golden.py worker/evaluation/evaluate.py worker/evaluation/hand_labels.py worker/test_golden.py worker/test_evaluate.py worker/test_track_camera.py worker/test_hand_labels.py`
Message: `feat(labels): golden files say each hit's hitter, name and marks, and how and why the rally ended`

---

### Task 2: Scoring from label files, Clips 6-10 converted

**Files:**
- Modify: `worker/evaluation/hand_labels.py`, `worker/evaluation/shot_names_benchmark.py:178-189, 270-310`
- Test: `worker/test_hand_labels.py`, `worker/test_shot_names.py`
- Scratch (not committed): `convert_hittimes.py` in the session scratchpad; writes `worker/Clips/Clip {6..10}.labels.json`

**Interfaces:**
- Consumes: `golden.validate_golden`, `labels_for`, `winner_of`, `MARKS`.
- Produces, in `evaluation.hand_labels`:
  - `LabelledHit(time_ms: float, hitter: str | None, name: str, labels: tuple[str, ...], end: str | None = None, marks: dict[str, bool | None] = {})` (frozen; `marks` by `default_factory`)
  - `ClipLabels(clip: str, hits: list[LabelledHit], reason: str | None, turn: float | str | None, ignored_ms: tuple[float, ...] = (), listed: tuple[dict, ...] = (), changes: tuple[dict, ...] = ())`
  - `read_label_file(path: Path) -> ClipLabels`: raises `ValueError` listing `validate_golden` errors; a `cantTell` outcome in `checked.listed` unscores its item (`hit`: time goes to `ignored_ms`; `hitter`: None; `name`: labels `()`; `marks.*`: None; `end`: end None on every hit; `reason`, `turn`: None).
  - `checked_beside(path: Path) -> Path | None`: `Clip 9.labels.json` gives `Clip 9.checked.json` when that file exists.
  - `match_clip(labels: ClipLabels, analysis: dict, tolerance_ms: float = TOLERANCE_MS) -> tuple[list[dict], list[dict]]`: found hits within `tolerance_ms` of an `ignored_ms` time are neither matched nor extras.
  - `score_rally(labels: ClipLabels, analysis: dict) -> dict`: `{"reason": {"label", "said", "p"}, "turn": {"label", "said", "value"}}`; the analysis's `"forced error"`/`"unforced error"` read as `forced`/`unforced`; a turn's shot number becomes its matched labelled hit time.
  - `summarise(rows, extras, rallies: list[dict] = [])` adds `"reasons"` and `"turns"`, each `{"labelled", "called", "right"}` (called: the analysis gave an answer, not too close to call); `"details"` reports per mark `yes`, `no` (labelled, found as shots, the analysis's calls) and `notSaid` (shots, said, known).
  - CLI: `python -m evaluation.hand_labels "<labels.json>=<analysis.json>" ... [--tolerance-ms] [--out]`.
  - In `shot_names_benchmark`: `real_set(labelled: dict[str, ClipLabels], analyses)`, `adapt(prior, labelled: dict[str, ClipLabels], analyses, context)`; the `adapt` command takes `"<labels.json>=<analysis.json>"` items and reads the checked file beside each when there is one.

- [ ] **Step 1: Record today's report**

Run (from `worker/`): `python -m evaluation.hand_labels Clips/hittimes.txt "Clip 6=../course/data/clip6.analysis.json" "Clip 7=../course/data/clip7.analysis.json" "Clip 8=../course/data/clip8.analysis.json" "Clip 9=../course/data/clip9.analysis.json" "Clip 10=../course/data/clip10.analysis.json" --out <scratchpad>/before.json`
Expected: a report for five clips and the pooled line.

- [ ] **Step 2: Convert Clips 6-10 with the old reader**

`convert_hittimes.py` imports today's `read_labels`, `_end`, `DETAIL_WORDS` and writes one v2 file per clip: `imageSize [1920, 1080]`, `sourceFps 30`, no court points, `source "hittimes"`, name as `read_labels` cleans it, a mark `true` where the name holds its word and `null` otherwise, `end` from the hit whose `end` is set, rally from first hit minus 600 ms (not below 0) to last hit plus 1500 ms, `winner` from `winner_of`, `reason` from `reasons.txt` (Clip 9 winner, 8 let in, 10 unforced, 7 forced, 6 unforced), `turn` 15280 on Clip 7 and null elsewhere, `notes` the clip's free-text lines. Each file passes `validate_golden`.

- [ ] **Step 3: Write the failing tests**

Rewrite `test_hand_labels.py` around a helper `label_file(directory, clip, shots, rally, checked=None) -> Path` that writes a v2 document. Keep every existing scoring test (hits, hitters, names, tolerance, ends, no names, the command) on files instead of text, and add:
- `test_reads_hitters_names_marks_and_the_end`: four shots and an end `{timeMs: 4000, how: "out"}` on a near hit read back with `end == "out"` on that hit only and the marks as written.
- `test_cant_tell_leaves_items_out`: a checked file listing `cantTell` for `name` at 2600 and `hit` at 4000 gives labels `()` at 2600, no hit at 4000, and a found contact at 4050 counts as neither matched nor extra.
- `test_marks_yes_no_and_not_said`: rows with cross `true`, `false`, `null` and analysis calls `cross`, `straight`, `too close to call` give `yes.calls == {"cross": 1}`, `no.calls == {"straight": 1}`, `notSaid.known == 0`.
- `test_reason_and_turn_against_the_analysis`: label `forced`, turn at shot 3's time; analysis `summary.reasons = {"call": "forced error", "turn": {"call": 3}}` gives both right; `"too close to call"` gives `called == 0`.
- `test_the_command_prints_blind_and_checked`: a blind file and a checked file beside it, two listed (one `kept`, one `changed` with `after == analysisSaid`); stdout contains `blind`, `checked` and `changed after seeing the analysis: 1 of 2 listed, 1 to the analysis's answer`.

In `test_shot_names.py`, the tests that build `real_set` or call `adapt` take `ClipLabels`.

- [ ] **Step 4: Run them and see them fail**

Run: `python -m unittest test_hand_labels test_shot_names`
Expected: FAIL (no `read_label_file`, `ClipLabels`, `score_rally`).

- [ ] **Step 5: Implement**

Delete `read_labels`, `_clean`, `_end`, `END_NOTE`, `END_WORDS`, `DETAIL_WORDS` and the `labels` positional argument; `_details` reads marks; the analysis's mark call counts as yes when it equals the mark's name and as no for any other call except `too close to call`. Each clip prints a `blind` line, and a `checked` line plus the changes line when a checked file is beside it; the pooled lines use checked files where present and say how many clips were checked.

- [ ] **Step 6: Run the tests and see them pass**

Run: `python -m unittest test_hand_labels test_shot_names`
Expected: OK.

- [ ] **Step 7: Check the conversion lost nothing**

Run: `python -m evaluation.hand_labels "Clips/Clip 6.labels.json=../course/data/clip6.analysis.json" ... "Clips/Clip 10.labels.json=../course/data/clip10.analysis.json" --out <scratchpad>/after.json`
Expected: per clip and pooled, `labelled`, `found`, `matched`, `recall`, `precision`, `timingMs`, `hitterRight`, `hitterKnown`, `names` and `ends` equal `before.json`; each mark's `yes.labelled` equals the old `marked.labelled`. Reasons and turns now print; note them in the commit message.

- [ ] **Step 8: Commit, verify and push**

`git add worker/evaluation/hand_labels.py worker/evaluation/shot_names_benchmark.py worker/test_hand_labels.py worker/test_shot_names.py`
Message: `feat(labels): hand labels are read from label files, the checked copy scored beside the blind one`

---

### Task 3: Hits and Rally steps carry the new fields

**Files:**
- Modify: `tools/labeller/labeller-core.js`, `tools/labeller/index.html` (Hits panel `renderHits`, `labelShot`, `nextHit`; Rallies panel `renderRallies`, `toggleRally`; toolbar; Court panel), `docs/golden-set.md`
- Test: `tools/labeller/labeller-core.test.ts`

**Interfaces:**
- Consumes: Schema version 2; Python `validate_golden`, `labels_for` through `runPython`.
- Produces, on `LabellerCore`:
  - contact: `{ timeMs, hitter, hitterSet, name, marks: { cross, backhand, jump }, source }`; rally adds `end`, `reason`, `turn`, `notes`; state adds `server: "near" | "far"` (default `"near"`).
  - `addContact(state, timeMs, name = "", source = "added") -> number`: the new hit's hitter is the other side from the hit before it (the server for the first); later hits not set by hand re-alternate.
  - `setServer(state, hitter)`, `setHitter(state, index, hitter)` (sets `hitterSet`, re-alternates later hits not set by hand).
  - `labelsFor(name: string) -> string[]`: the scored names a written name counts as, as Python's `labels_for`.
  - `setName(state, index, name)`: sets a mark to `true` when the name matches `/\bcros/i`, `/\bbackhand/i` or `/\bjump/i`; never clears one.
  - `cycleMark(state, index, mark)`: `null` to `true` to `false` to `null`.
  - `setRallyEnd(state, index, timeMs, how)` (confirms a suggested rally), `setReason(state, index, reason)` (throws when it does not fit `how`), `setTurn(state, index, turn)`, `setNotes(state, index, text)`; `winner` follows the end.
  - `acceptSuggestion(state, index, contactTimeMs, name)` sets `source: "sound"`.
  - `buildGolden(state)` writes version 2; `stateFromGolden(doc)` reads versions 1 and 2; `validateGolden(doc)` gives errors where Python does.
  - Removed: `importWorkerResult`, `setLabel`, `setWinner`, `setRallyWinner`.

- [ ] **Step 1: Write the failing tests**

- `labelsFor agrees with Python`: over `["serve", "cross push/lift", "lift/push", "backhand cut off cross", "jump out stop drop", "cross flat slice/drop", "net from low", "long net", "backhand save clear", "half dive block", "punch clear", "waved at the crowd", ""]`, equal to `labels_for` via `runPython`.
- `alternates hitters from the server and re-alternates after a hand-set one`: `setServer("far")`, hits at 1000, 2000, 3000 give far, near, far; `setHitter(1, "far")` gives far, far, near; adding 2500 gives it near and 3000 far.
- `sets marks from the typed name but not from words inside other words`: `"jump out smash from left foot"` sets jump; `"across the net"` leaves cross null; `"cros net"` sets cross; `cycleMark` runs null, true, false, null.
- `refuses a reason that does not fit how the rally ended, and derives the winner`: end on a far hit with `how "out"` gives winner near; `setReason("winner")` throws; `"forced"` is kept.
- `exports version 2 that the Python validator accepts`: a state with court points, three hits, an end, reason and turn: `validate_golden` via `runPython` returns `[]`; shots carry hitter, name, marks, source and no label.
- `round-trips version 2 and reads version 1`: `stateFromGolden(buildGolden(state).doc)` equals the state's contacts and rallies; a v1 doc with label `"drop"` loads as name `"drop"`, `source "added"`.
- `upgrades an old autosave`: `normalizeState` on `{contacts: [{timeMs: 1000, label: "other"}, {timeMs: 2000, label: "clear"}], rallies: [{startMs: 0, endMs: 3000, winner: "near"}]}` gives names `""` and `"clear"`, hitters near and far, null marks, the rally with `end: null`.
- `validates like Python`: for the valid doc and each broken case from Task 1, `validateGolden(doc).length === 0` exactly when Python's list is empty.
- Delete the `importWorkerResult` test.

- [ ] **Step 2: Run them and see them fail**

Run: `npx vitest run tools/labeller/labeller-core.test.ts`
Expected: FAIL.

- [ ] **Step 3: Implement the core**

`normalizeState` maps an old `label` to `name` (`"other"` to `""`) and fills the new fields.

- [ ] **Step 4: Run them and see them pass**

Run: `npx vitest run tools/labeller/labeller-core.test.ts`
Expected: PASS.

- [ ] **Step 5: Update the page**

Hits panel: buttons for who serves; each hit shows time, hitter (click to flip), name field, the three marks and its source; a number key gives the plain name as now; as the name is typed, the panel shows what `labelsFor` says it counts as, or "not scored". Keys are the builder's choice; `C`, `X`, `N`, `R`, `,`, `.` and the number keys already mean something here. Rallies panel: end hit (default the last), how (in, out, net, not seen), reason (only those that fit), turn (not said, no turn, a hit), notes. Remove the "Load worker result" control and its handler. After the court is saved, the Court panel shows the analysis command from the spec with the clip's name filled in.

- [ ] **Step 6: Drive it once**

Open `tools/labeller/index.html` in Chromium with Playwright (as the webapp-testing skill does), load `worker/Clips/Clip 9.mp4`, tag three hits with names and marks, set an end and reason, Save labels. Run `python -c "import json,sys; from evaluation.golden import validate_golden; print(validate_golden(json.load(open(sys.argv[1]))))" <saved file>` from `worker/`.
Expected: `[]`.

- [ ] **Step 7: Update `docs/golden-set.md`**

The Hits and Rallies steps, the format example (version 2) and the analysis command; drop the "Load worker result" sentence.

- [ ] **Step 8: Commit, verify and push**

`git add tools/labeller/labeller-core.js tools/labeller/labeller-core.test.ts tools/labeller/index.html docs/golden-set.md`
Message: `feat(labeller): each hit carries its hitter, name and marks, and the rally how and why it ended`

---

### Task 4: Check logic

**Files:**
- Create: `tools/labeller/labeller-check.js` (UMD, global `LabellerCheck`), `tools/labeller/labeller-check.test.ts`
- Modify: `tools/labeller/labeller-core.js` (edit functions log changes when frozen; `normalizeState` keeps `frozen`)

**Interfaces:**
- Consumes: `LabellerCore.buildGolden`, `LabellerCore.labelsFor`, contact and rally shapes from Task 3; Python `match_events`, `validate_golden`, `read_label_file` through `runPython`.
- Produces, on `LabellerCheck`:
  - `matchTimes(found: number[], labelled: number[], toleranceMs: number) -> Array<[number, number]>` (found index, labelled index)
  - `analysisProblem(analysis, videoName: string) -> { message: string, blocking: boolean } | null`: blocking when the base name of `analysis.video` differs from `videoName`; not blocking when `analysis.shots` is empty.
  - `disagreements(doc, analysis, toleranceMs = 250, shotWithinMs = 100) -> Array<{ field, timeMs, mine, theirs, p?, value? }>`, one item per difference listed in the spec: the hit items in time order, then `end`, `reason` and `turn`. A name disagrees when its `labelsFor` is not empty and the found shot has a name whose `call`, split on `" or "`, shares nothing with it. A mark disagrees when it is true or false and the analysis's call for it is the other way (any call but the mark's name and `too close to call` means no). End, reason and turn compare with `summary.end`, `summary.reasons` and `summary.reasons.turn`; an answer of `too close to call` is no disagreement. A turn item carries `value: summary.valueTurn`.
  - `freeze(state, blindDoc)`: throws unless exactly one rally; sets `state.frozen = { blind, analysis: null, listed: [], changes: [], active: null }`.
  - `startChecking(state, file, sha256, list)`; `setActive(state, index | null)`; `resolve(state, index, outcome)`.
  - `buildChecked(state) -> { doc, warnings }`: `buildGolden` plus the `checked` block; unresolved items are left out with a warning.
- Produces, on `LabellerCore`: `logChange(state, timeMs, field, before, after)`, a no-op unless frozen; `analysisSaid` is the active item's `theirs`, else null. `addContact`, `removeContact`, `setHitter`, `setName`, `cycleMark`, `setRallyEnd`, `setReason` and `setTurn` call it.

- [ ] **Step 1: Write the failing tests**

- `matchTimes agrees with Python`: 50 seeded random cases (up to 12 times each, tolerance 250, ties included) equal `match_events(...).pairs`.
- `lists every kind of disagreement`: label hits 1000 far serve, 2000 near "lift" cross true, 3000 far "clear", 4000 near "smash"; end 4000 `in`, reason `winner`, turn 3000. Analysis contacts 1010, 2050, 3500, 4020; shots 1 (far, serve), 2 (near, call `"clear"`, cross `"straight"`), 3 at 3500 (far), 4 at 4020 (far, `"smash"`); `summary.end` shot 4 `out`, `summary.reasons` `"unforced error"` with turn `"no turn"`. Expected fields in order: `name`@2000, `marks.cross`@2000, `hit`@3000 (missed), `hit`@3500 (extra), `hitter`@4000, `end`, `reason`, `turn`.
- `refuses an analysis of another video and passes an empty one`: `analysisProblem({video: "Clip 8.mp4", shots: [{}]}, "Clip 9.mp4").blocking` is true; `{video: "Clip 9.mp4", shots: []}` gives `blocking: false`; and `disagreements` on it is `[]`.
- `logs edits after freezing and keeps the blind copy`: freeze, `setActive` on the name item, `setName(1, "clear")`, then `removeContact` of the hit at 3000 and `addContact` at 3500: changes are name (`analysisSaid "clear"`), hit `true` to `false`, hit `false` to `true`; `state.frozen.blind` still holds four shots and `"lift"`.
- `freezing needs exactly one rally`: two rallies throw.
- `survives a reload mid-check`: `normalizeState(JSON.parse(JSON.stringify(state)))` keeps `frozen` with its blind copy, list and changes.
- `writes a checked file Python reads`: resolve the items (one `cantTell` on `name`@2000), `buildChecked`; Python `validate_golden` gives `[]` and `read_label_file` on it gives labels `()` at 2000.

- [ ] **Step 2: Run them and see them fail**

Run: `npx vitest run tools/labeller`
Expected: FAIL (no `labeller-check.js`).

- [ ] **Step 3: Implement `labeller-check.js` and the logging in the core**

- [ ] **Step 4: Run them and see them pass**

Run: `npx vitest run tools/labeller` and `npx tsc --noEmit`
Expected: PASS, no type errors.

- [ ] **Step 5: Commit, verify and push**

`git add tools/labeller/labeller-check.js tools/labeller/labeller-check.test.ts tools/labeller/labeller-core.js tools/labeller/labeller-core.test.ts`
Message: `feat(labeller): the disagreements between a clip's blind labels and its analysis, and a log of every change after`

---

### Task 5: The Check step

**Files:**
- Modify: `tools/labeller/index.html` (step bar, a `check` panel, `persist`, the Save labels handler), `docs/golden-set.md`

**Interfaces:**
- Consumes: everything `LabellerCheck` produces; `LabellerCore.logChange` through the edit functions.

- [ ] **Step 1: Build the panel**

A sixth step, Check. Its first button freezes: refused with the reason when there is not exactly one rally; otherwise it downloads `<clip>.labels.json` and calls `freeze`. A banner then says the blind labels are saved and locked and that edits are logged. After freezing, Save labels downloads `state.frozen.blind` unchanged. "Load analysis" reads the file, hashes it with `crypto.subtle.digest("SHA-256")`, shows `analysisProblem` (stopping when blocking), and calls `startChecking` with `disagreements`. Each listed item seeks to three frames before its time and shows both answers (with the analysis's chances, and the value turn beside a turn); Keep mine, Change mine and Can't tell resolve it, Change mine sets it active and opens the Hits or Rallies panel on it until the person marks it done. "Save checked labels" downloads `<clip>.checked.json` from `buildChecked` and shows its warnings. "Start over" clears everything after a confirm.

- [ ] **Step 2: Drive it on a real clip**

With Playwright: load `worker/Clips/Clip 9.mp4`, Load labels `worker/Clips/Clip 9.labels.json` (from Task 2), add the rally's end if missing, freeze, load `course/data/clip9.analysis.json`, resolve every item, save the checked file into `worker/Clips/`. Then from `worker/`: `python -m evaluation.hand_labels "Clips/Clip 9.labels.json=../course/data/clip9.analysis.json"`.
Expected: the number of listed items equals missed plus extra plus differing hitters, names, marks, end, reason and turn in the blind report; the command prints a blind line, a checked line and the changes line. Load `course/data/clip8.analysis.json` once as well: refused by name.

- [ ] **Step 3: Update `docs/golden-set.md`**

The Check step and the checked file, and how to read the two scores.

- [ ] **Step 4: Commit, verify and push**

`git add tools/labeller/index.html docs/golden-set.md`
Message: `feat(labeller): a Check step lists where the analysis disagrees with the frozen blind labels`
