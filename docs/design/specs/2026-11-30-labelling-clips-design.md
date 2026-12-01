# Labelling clips: tagged blind, then checked against the analysis

## Why

Every claim about real play rests on five labelled clips (Clips 6-10), and those are spent: rules, the shot-name adaptation (5e) and the name context (5g) were all tuned on them, so they no longer test anything. Phase 6's reasons, Phase 7's value and every "is it better on real footage" question need fresh labelled clips.

Today the labels are typed by hand into `worker/Clips/hittimes.txt` and `reasons.txt`. That is slow, has no frame stepping, and the format is easy to get wrong. The labeller in `tools/labeller` already steps frames, suggests hits from racket sounds and places court corners, but it knows only ten shot names, cannot say how a rally ended or why, and is not used for hits.

This design makes the labeller the one place to label a clip, and keeps its labels an honest test: the clip is tagged blind, then the person checks the places where they and the analysis disagree. Both versions are kept.

## Goals

1. Label one rally clip end to end in the labeller: court corners (which the analysis needs), every hit with its hitter, its name in the labeller's own words and the cross, backhand and jump marks, which hit ended the rally and how, why it was won, where it turned, and notes.
2. Nothing from the analysis is shown until the blind labels are saved and frozen. After that, a Check step lists every disagreement; the person keeps their answer, changes it, or says they cannot tell. Every change made after seeing the analysis is logged.
3. One blind label file and one checked label file per clip. `evaluation/hand_labels.py` scores an analysis against both and prints both, with how many answers moved after the analysis was seen. `shot_names_benchmark adapt` learns from the checked labels.
4. Clips 6-10 come across from `hittimes.txt` and `reasons.txt` with nothing lost, and the text parser goes.

## Non-goals

- Tagging by players in the app. That is a later design; this one is for us.
- Doubles, landing spots, coach labels for 8e.
- Running the analysis from the page. The page shows the command to run.
- Changing the Body and Shuttle steps. They stay as they are and are not part of this flow.

## Anti-goals

- Any route by which the analysis's answers reach the person before the blind labels are frozen. The "Load worker result" button pre-fills hits from the old worker output, which is exactly this, so it is deleted along with `importWorkerResult`.
- A score against checked labels quoted as a test result on its own.
- Losing the labeller's own words for a shot ("half dive block", "jump out smash from left foot").

## Constraints

- The labeller stays a zero-install page opened from disk in Chrome or Edge, with no server.
- Its logic stays in `labeller-core.js`, written test-first in `labeller-core.test.ts`. Where the page and Python apply the same rule (which scored names a written name counts as; how labelled hits are matched to found hits), both are tested against one shared case file, so the two cannot drift.
- The analysis reads only the court points from a label file (`analyse_rally.py --golden`, through `track_camera.py`). A test keeps it that way, because the same file will hold the hits.
- Label files live next to the videos in `worker/Clips/`, which git ignores, as `hittimes.txt` does now.

## Approaches

1. **Extend the labeller (chosen).** The Hits and Rallies steps gain the new fields and a Check step is added. The labeller already has frame stepping, sound hints, autosave, validation in JavaScript and Python, and the court step each new clip needs for its analysis. One page and one pair of files per clip.
2. A new, smaller page for hits, end and check only, borrowing the labeller's code. The screen would be simpler, but each new clip would still need the labeller for its corners: two tools and more files per clip.
3. A local page in the React app, reusing the 3D court in the Check step. Players could get it later, but labelling would need the app running with its database and sign-in, which the user has put off.

The first was chosen because it adds the least: the parts a clip needs already exist and are tested.

## How it works

### Flow for a new clip

1. **Court.** Unchanged. Save the labels, then run the analysis (the page shows the command, from `worker/`): `python analyse_rally.py "Clips/Clip 11.mp4" --golden "Clips/Clip 11.labels.json" --out "Clips/Clip 11.analysis.json"`. It can run while the person tags.
2. **Hits.** As now (sound hints, `N` to the next, frame stepping, add a hit the sound missed), plus for each hit:
   - the hitter: the person sets who served once; each later hit defaults to the other side; flipping one re-alternates the hits after it that were not set by hand;
   - the name: a number key gives a plain name as now, and the person can type their own; the page shows which scored name it counts as, or "not scored" (for "cut", say), as they type;
   - cross, backhand, jump: each one not said, yes or no. A typed name containing the word sets it to yes.
   - where it came from: a sound hint accepted, or added by hand.
3. **Rally.** The Rallies step, for the clip's one rally: the hit that ended it (default the last), how (in, out, into the net, or not seen), why (winner or let in when in; forced or unforced when out or in the net; or not sure), the hit where it turned if it did, and notes. The winner follows from the end and its hitter (the rule in `hand_labels.winner`); the validator checks they agree.
4. **Check.** Opening it saves the blind file and freezes it: from then on every edit goes to the checked copy and is logged. The person loads the clip's analysis file. The page matches labelled hits to found hits as `hand_labels` does (closest pairs within 250 ms; a found hit's shot is the one starting within 100 ms of it) and lists, in time order:
   - a labelled hit the analysis did not find, and a found hit with no label;
   - a different hitter;
   - a name whose scored names do not include the analysis's call (a call of "push or lift" agrees with either), with the analysis's chances;
   - a cross, backhand or jump mark that says yes or no where the analysis called the other;
   - a different last hit, end, winner or reason (`summary.end`, `summary.reasons`), and a different turn (the pressure turn in `summary.reasons.turn`, with `summary.valueTurn` shown beside it).

   Check opens only when one rally is labelled, since the analysis takes one rally per clip.

   For each, the video goes to that moment and both answers are shown. The person keeps theirs, changes it, or marks it "can't tell". A missed hit they now see can be added. Edits made outside the list are logged too.
5. **Save checked labels** writes the checked file.

If the analysis found no shots, Check says so and the checked file is a copy of the blind one.

### Files

- `Clip 11.labels.json`: the blind labels, in the golden schema at version 2.
- `Clip 11.checked.json`: the same schema, plus which analysis it was checked against (file name and a hash of its contents), the change log (for each: the moment, what changed, before, after, what the analysis said, and whether it came from the list), and the "can't tell" marks.

Version 2 adds, per hit: hitter, name as written, the three marks, where it came from; per rally: the end hit and how, the reason, the turn and notes. Version 1 files stay valid, and the other readers of golden files (`evaluation/evaluate.py`, `track_camera.py`) read version 2 too. The scored name is always worked out from the written name when read, never stored beside it.

### Scoring

`hand_labels` reads label files instead of `hittimes.txt`. Given a clip's blind file it scores as now; when a checked file sits beside it, it prints both lines and "changed after seeing the analysis: n of m disagreements, k of them to the analysis's answer". "Can't tell" items are left out of the checked score. It also scores the reason and the turn, which today only a scratch script does. The true accuracy lies between the two lines: the blind one counts the person's own misses against the analysis, the checked one may count a doubtful change in its favour.

`shot_names_benchmark adapt` takes checked files when present, else blind ones, and leaves out "can't tell" items.

### Clips 6-10

A one-off script, kept out of the repo, writes their blind files from `hittimes.txt` and `reasons.txt` (source marked as `hittimes`, no court points, no checked files). `hand_labels` must print the same numbers for Clips 6-10 from the new files as from the old text. Then `read_labels` and the text format go, and `test_hand_labels.py` builds label documents instead of text.

## Calls made in this design

- Both scores are reported, not the blind one alone. The user approved "blind for testing, checked for training"; scoring against blind only would charge the analysis for every hit the person missed.
- The three marks become yes, no or not said, instead of words inside the name. A label can then say a shot was not cross, which the text format could not.
- Label files stay next to the videos and out of git.
- "Load worker result" is deleted.
- The page computes the disagreements itself rather than a Python command writing them, so there is one fewer command per clip; the shared case file keeps the two matchings equal.

## Left to the builder

- Keys, layout and wording on the page.
- Exact field names in schema version 2, and whether the hit fields sit on `contacts` or `shots`, keeping one place for each fact.
- How the hash of the analysis file is taken.
- How the rally's start and end times are set for a one-rally clip.
