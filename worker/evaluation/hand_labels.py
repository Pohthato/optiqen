# worker/evaluation/hand_labels.py
"""Clips labelled by hand in the labeller (golden schema version 2), and analyses scored against
them: the blind labels, and beside them the checked ones, made after the analysis was seen.

    python -m evaluation.hand_labels "Clips/Clip 9.labels.json=clip9.analysis.json" "Clips/Clip 8.labels.json=clip8.analysis.json"

A found hit is matched to a labelled one, closest pairs first, within the tolerance. Its hitter
and name are those of the analysis's shot that starts within 100 ms of it (the name: the most
likely one). A labelled name stands for the golden labels it may be (`golden.labels_for`).

Each hit marks cross, backhand and jump as yes, no or not said. On hits marked either way the
report gives what the analysis called; on the rest only how often it said the mark.

The rally's end names the hit that ended it and how: in, out or into the net. The hitter won when
it was in, and lost otherwise. The analysis ended the rally with its last shot, as its landing's
call says; a shot not followed to the floor says nothing about the end. The reason (winner, let
in, forced or unforced) and the turn are scored against the analysis's own.

A checked file (`<clip>.checked.json` beside `<clip>.labels.json`) is scored too, and the report
says how many of the disagreements listed were changed and on how many of those the checked labels
now give the analysis's answer. What the labeller could not tell is left out of the checked score. The true
accuracy lies between the two scores: the blind one counts the labeller's own misses against the
analysis, the checked one may count a doubtful change in its favour.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from evaluation.golden import GOLDEN_SHOT_LABELS, HOWS, MARKS, PLAYERS, labels_for, validate_golden, winner_of
from evaluation.metrics import macro_f1, macro_f1_interval, match_events

TOLERANCE_MS = 250.0  # hits timed by eye, some with the racket blurred or hidden
SHOT_WITHIN_MS = 100.0
TOO_CLOSE = "too close to call"
RALLY_FIELDS = ("end", "reason", "turn")
REASON_CALLS = {"winner": "winner", "let in": "let in", "forced error": "forced", "unforced error": "unforced"}


@dataclass(frozen=True)
class LabelledHit:
    time_ms: float
    hitter: str | None  # "near" | "far"; None when the labeller could not tell
    name: str  # as written
    labels: tuple[str, ...]  # the golden labels it may be; () when it is not scored
    end: str | None = None  # "in", "out" or "net" when the rally ended at this hit
    marks: dict[str, bool | None] = field(default_factory=dict)  # cross, backhand, jump: yes, no or None


@dataclass(frozen=True)
class ClipLabels:
    clip: str
    hits: list[LabelledHit]
    reason: str | None  # "winner", "let in", "forced", "unforced"; None when not said
    turn: float | str | None  # the hit it turned at, "none", or None when not said
    ignored_ms: tuple[float, ...] = ()  # hits the labeller could not tell were hits: not scored either way
    listed: tuple[dict, ...] = ()  # a checked file's disagreements, with what was done about each


def read_label_file(path: Path) -> ClipLabels:
    """A clip's labels from its label file; in a checked file, what the labeller could not tell
    is left unscored."""
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    errors = validate_golden(doc)
    if not errors and doc["schemaVersion"] != 2:
        errors = ["hand labels need schema version 2 (each hit's hitter and name)"]
    if not errors and len(doc.get("rallies") or []) > 1:
        errors = ["a clip holds one rally"]
    if errors:
        raise ValueError(f"{path}: " + "; ".join(errors))
    checked = doc.get("checked") or {}
    cant = [item for item in checked.get("listed", []) if item["outcome"] == "cantTell"]
    rally_unsure = {item["field"] for item in cant if item["field"] in RALLY_FIELDS}
    hit_unsure = {(item["field"], item.get("timeMs")) for item in cant if item["field"] not in RALLY_FIELDS}
    rally = (doc.get("rallies") or [{}])[0]
    end = None if "end" in rally_unsure else rally.get("end")
    hits, ignored = [], []
    for shot in sorted(doc["shots"], key=lambda item: item["timeMs"]):
        time = shot["timeMs"]
        if ("hit", time) in hit_unsure:
            ignored.append(time)
            continue
        hits.append(LabelledHit(
            time,
            None if ("hitter", time) in hit_unsure else shot["hitter"],
            shot["name"],
            () if ("name", time) in hit_unsure else labels_for(shot["name"]),
            end.get("how") if end and end["timeMs"] == time else None,
            {key: None if (f"marks.{key}", time) in hit_unsure else shot["marks"][key] for key in MARKS},
        ))
    ignored += [item["timeMs"] for item in cant if item["field"] == "hit" and item.get("timeMs") not in ignored and item.get("timeMs") is not None]
    return ClipLabels(
        doc["clipId"], hits,
        None if "reason" in rally_unsure else rally.get("reason"),
        None if "turn" in rally_unsure else rally.get("turn"),
        tuple(ignored), tuple(checked.get("listed", [])),
    )


def checked_beside(path: Path) -> Path | None:
    """The checked file beside a blind one ("Clip 9.labels.json" -> "Clip 9.checked.json"), if any."""
    path = Path(path)
    if not path.name.endswith(".labels.json"):
        return None
    checked = path.with_name(path.name[: -len(".labels.json")] + ".checked.json")
    return checked if checked.is_file() else None


def _top_name(shot: dict[str, Any] | None) -> str | None:
    name = (shot or {}).get("name")
    return max(name["p"], key=name["p"].get) if name else None


def _sureness(shot: dict[str, Any] | None) -> float | None:
    name = (shot or {}).get("name")
    return max(name["p"].values()) if name else None


def said_end(analysis: dict[str, Any]) -> dict[str, Any] | None:
    """How the analysis ended the rally (its summary's end): with its last shot, in, out, into the
    net or too close to call (None when it was not seen to come down), with the chance of each,
    and the winner (None when that was too close to call)."""
    shots = analysis.get("shots") or []
    if not shots:
        return None
    last, end = shots[-1], (analysis.get("summary") or {}).get("end")
    return {
        "shot": last["shot"], "hitMs": last["hitMs"], "hitter": last["hitter"],
        "call": None if end is None else end["call"], "p": None if end is None else end["p"],
        "winner": None if end is None or end["winner"] not in ("near", "far") else end["winner"],
    }


def match_clip(labels: ClipLabels, analysis: dict[str, Any], tolerance_ms: float = TOLERANCE_MS) -> tuple[list[dict], list[dict]]:
    """Each labelled hit with what was found for it, and the found hits that match none. The hit
    that ended the rally also carries how the analysis ended it. The hits the labeller could not
    tell were hits are matched like the others, so a found hit closer to a labelled one still counts
    for it; the found hits matched to them, and any other found hit near them, are left out."""
    hits = labels.hits
    shots = analysis.get("shots") or []
    found = [event for event in analysis["events"] if event["type"] == "contact"]

    def shot_at(time_ms: float) -> dict[str, Any] | None:
        near = [shot for shot in shots if abs(shot["hitMs"] - time_ms) <= SHOT_WITHIN_MS]
        return min(near, key=lambda shot: abs(shot["hitMs"] - time_ms)) if near else None

    match = match_events([event["timeMs"] for event in found], [hit.time_ms for hit in hits] + list(labels.ignored_ms), tolerance_ms)
    by_truth = {t: p for p, t in match.pairs}
    rows = []
    for t, hit in enumerate(hits):
        event = found[by_truth[t]] if t in by_truth else None
        shot = shot_at(event["timeMs"]) if event is not None else None
        rows.append({
            "timeMs": hit.time_ms, "hitter": hit.hitter, "name": hit.name, "labels": list(hit.labels),
            "foundMs": None if event is None else event["timeMs"],
            "shot": None if shot is None else shot.get("shot"),
            "foundHitter": None if shot is None else shot["hitter"],
            "predicted": _top_name(shot),
            "call": (shot or {}).get("name", {}).get("call"),
            "sure": _sureness(shot),
            "marks": dict(hit.marks),
            **{key: ((shot or {}).get("name") or {}).get(key) for key in MARKS},
            "end": hit.end,
            "saidEnd": said_end(analysis) if hit.end is not None else None,
        })
    matched = set(by_truth.values())
    extras = []
    for p, event in enumerate(found):
        if p not in matched and not any(abs(event["timeMs"] - time) <= tolerance_ms for time in labels.ignored_ms):
            shot = shot_at(event["timeMs"])
            extras.append({"timeMs": event["timeMs"], "hitter": None if shot is None else shot["hitter"], "evidence": event.get("evidence")})
    return rows, extras


def _names(rows: list[dict], end_to_end: bool) -> dict[str, Any] | None:
    """Macro-F1 of the names on the scored labelled hits: those named by the analysis, or with
    `end_to_end` all of them, a missed or unnamed hit counting as a wrong name. A labelled name
    that may be two labels takes the one named when it is either."""
    scored = [row for row in rows if row["labels"] and (end_to_end or row["predicted"] is not None)]
    if not any(row["predicted"] is not None for row in scored):
        return None
    truth = [row["predicted"] if row["predicted"] in row["labels"] else row["labels"][0] for row in scored]
    predicted = [row["predicted"] or "none" for row in scored]
    result = macro_f1(truth, predicted, GOLDEN_SHOT_LABELS)
    low, high = macro_f1_interval(truth, predicted, GOLDEN_SHOT_LABELS)
    return {
        "shots": len(scored), "right": sum(t == p for t, p in zip(truth, predicted)),
        "macroF1": round(result["macroF1"], 4), "interval": [round(low, 3), round(high, 3)], "perLabel": result["perLabel"],
    }


def _calls(rows: list[dict]) -> dict[str, Any]:
    """How the model's calls fared (the rally's serves left out): a name given alone, against how
    sure it said it was, and two names, against whether the label was one of them."""
    called = [row for row in rows if row["labels"] and row["call"] not in (None, "serve")]
    alone = [row for row in called if " or " not in row["call"]]
    two = [row for row in called if " or " in row["call"]]
    return {
        "alone": {"given": len(alone), "right": sum(row["call"] in row["labels"] for row in alone), "meanP": round(float(np.mean([row["sure"] for row in alone])), 3) if alone else None},
        "twoNames": {"given": len(two), "labelAmong": sum(bool(set(row["call"].split(" or ")) & set(row["labels"])) for row in two)},
    }


def _details(rows: list[dict]) -> dict[str, Any]:
    """Each mark on the labelled hits, serves left out of the found ones: for hits marked yes and
    hits marked no, how many, how many were found as shots and what the analysis called on those
    (None: it did not know); on found hits marked neither way, how often the analysis said the mark
    and how often it gave any answer."""
    found = [row for row in rows if row["shot"] is not None and row["name"] != "serve"]
    out = {}
    for key in MARKS:
        def marked(value: bool) -> dict[str, Any]:
            shots = [row for row in found if row["marks"].get(key) is value]
            calls = Counter((row[key] or {}).get("call") for row in shots)
            return {"labelled": sum(row["marks"].get(key) is value for row in rows), "shots": len(shots), "calls": {str(call): n for call, n in sorted(calls.items(), key=str)}}

        rest = [row for row in found if row["marks"].get(key) is None]
        out[key] = {
            "yes": marked(True), "no": marked(False),
            "notSaid": {"shots": len(rest), "said": sum((row[key] or {}).get("call") == key for row in rest), "known": sum(row[key] is not None for row in rest)},
        }
    return out


def score_rally(labels: ClipLabels, analysis: dict[str, Any], tolerance_ms: float = TOLERANCE_MS) -> dict[str, Any]:
    """The rally's reason and turn as labelled and as the analysis said them. A turn the analysis
    puts at a shot is given as the labelled hit that shot was matched to ("shot n" when none);
    the value's turn is given beside it."""
    summary = analysis.get("summary") or {}
    reasons = summary.get("reasons") or {}
    rows, _ = match_clip(labels, analysis, tolerance_ms)
    at_shot = {row["shot"]: row["timeMs"] for row in rows if row["shot"] is not None}

    def turn(entry: dict[str, Any] | None) -> float | str | None:
        call = (entry or {}).get("call")
        if isinstance(call, int) and not isinstance(call, bool):
            return at_shot.get(call, f"shot {call}")
        return "none" if call == "no turn" else call

    said = reasons.get("call")
    return {
        "reason": {"label": labels.reason, "said": REASON_CALLS.get(said, said), "p": reasons.get("p")},
        "turn": {"label": labels.turn, "said": turn(reasons.get("turn")), "value": turn(summary.get("valueTurn"))},
    }


def _rally_calls(rallies: list[dict], key: str) -> dict[str, int]:
    """Over the rallies whose `key` was labelled: how often the analysis gave an answer (not too
    close to call) and how often it was the label."""
    labelled = [rally[key] for rally in rallies if rally[key]["label"] is not None]
    called = [item for item in labelled if item["said"] is not None and item["said"] != TOO_CLOSE]
    return {"labelled": len(labelled), "called": len(called), "right": sum(item["said"] == item["label"] for item in called)}


def _ends(rows: list[dict]) -> dict[str, Any] | None:
    """The rallies' ends against the labels: whether the analysis's last shot was the labelled
    last hit, how often it called the end (in, out or net) and was right, and the same for the winner
    where the labels say who won."""
    ended = [row for row in rows if row["end"] is not None]
    if not ended:
        return None
    rallies = []
    for row in ended:
        said = row["saidEnd"] or {}
        rallies.append({
            "timeMs": row["timeMs"], "hitter": row["hitter"], "name": row["name"], "end": row["end"], "winner": winner_of(row["hitter"], row["end"]) if row["hitter"] else None,
            "lastShot": row["shot"] is not None and row["shot"] == said.get("shot"), "said": row["saidEnd"],
        })
    called = [rally for rally in rallies if (rally["said"] or {}).get("call") in ("in", "out", "net")]
    won = [rally for rally in rallies if rally["winner"] is not None and (rally["said"] or {}).get("winner") is not None]
    return {
        "labelled": len(rallies), "lastShot": sum(rally["lastShot"] for rally in rallies),
        "called": len(called), "right": sum(rally["said"]["call"] == rally["end"] for rally in called),
        "winnerCalled": len(won), "winnerRight": sum(rally["said"]["winner"] == rally["winner"] for rally in won),
        "rallies": rallies,
    }


def summarise(rows: list[dict], extras: list[dict], rallies: list[dict] = ()) -> dict[str, Any]:
    """Hits, hitters, names and marks over labelled hits from one clip or many, and the rallies'
    ends, reasons and turns (`rallies`: score_rally's, one per clip)."""
    matched = [row for row in rows if row["foundMs"] is not None]
    errors = np.array([row["foundMs"] - row["timeMs"] for row in matched])
    known = [row for row in matched if row["foundHitter"] is not None and row["hitter"] is not None]
    named = [row for row in matched if row["labels"] and row["predicted"] is not None]
    confusion: dict[str, dict[str, int]] = {}
    for row in named:
        truth = row["predicted"] if row["predicted"] in row["labels"] else "/".join(row["labels"])
        confusion.setdefault(truth, {}).setdefault(row["predicted"], 0)
        confusion[truth][row["predicted"]] += 1
    found = len(matched) + len(extras)
    return {
        "labelled": len(rows), "found": found, "matched": len(matched),
        "recall": round(len(matched) / len(rows), 4) if rows else None,
        "precision": round(len(matched) / found, 4) if found else None,
        "timingMs": None if not len(errors) else {
            "medianAbs": round(float(np.median(np.abs(errors))), 1), "maxAbs": round(float(np.abs(errors).max()), 1), "mean": round(float(errors.mean()), 1),
        },
        "hitterRight": sum(row["foundHitter"] == row["hitter"] for row in known), "hitterKnown": len(known),
        "missed": [row for row in rows if row["foundMs"] is None],
        "extra": extras,
        "wrongHitter": [row for row in known if row["foundHitter"] != row["hitter"]],
        "names": None if not named else {"found": _names(rows, False), "endToEnd": _names(rows, True), "confusion": confusion, "calls": _calls(rows)},
        "details": _details(rows),
        "ends": _ends(rows),
        "reasons": _rally_calls(list(rallies), "reason"),
        "turns": _rally_calls(list(rallies), "turn"),
    }


def _line(title: str, report: dict[str, Any]) -> str:
    timing = report["timingMs"]
    text = (f"{title}: labelled {report['labelled']}, found {report['found']}, matched {report['matched']}"
            f" (recall {report['recall']:.0%}, precision {report['precision'] or 0:.0%})")
    if timing:
        text += f", timing {timing['medianAbs']:.0f} / {timing['maxAbs']:.0f} ms, hitter {report['hitterRight']} of {report['hitterKnown']}"
    if report["names"]:
        found, end, alone = report["names"]["found"], report["names"]["endToEnd"], report["names"]["calls"]["alone"]
        low, high = found["interval"]
        text += f", names {found['right']} of {found['shots']} (macro-F1 {found['macroF1']:.2f}, {low:.2f}-{high:.2f}; end to end {end['macroF1']:.2f})"
        if alone["given"]:
            text += f", alone right {alone['right']} of {alone['given']} at mean p {alone['meanP']:.2f}"
    for key, detail in report["details"].items():
        yes, no, rest = detail["yes"], detail["no"], detail["notSaid"]
        if yes["shots"] or no["shots"] or rest["said"]:
            said = [", ".join(f"{call} {n}" for call, n in marks["calls"].items()) or "none" for marks in (yes, no)]
            text += (f"\n  {key}: yes {yes['labelled']}, found {yes['shots']} ({said[0]}); no {no['labelled']}, found {no['shots']} ({said[1]});"
                     f" said on {rest['said']} of {rest['known']} not marked")
    for key in ("reasons", "turns"):
        calls = report[key]
        if calls["labelled"]:
            text += f"\n  {key}: labelled {calls['labelled']}, called {calls['called']}, right {calls['right']}"
    ends = report["ends"]
    if ends:
        text += (f"\n  ends: labelled {ends['labelled']}, the last shot {ends['lastShot']}, called {ends['called']} (right {ends['right']}),"
                 f" winner called {ends['winnerCalled']} (right {ends['winnerRight']})")
    for rally in (ends or {}).get("rallies", []):
        said = rally["said"]
        won = f"{rally['winner']} won" if rally["winner"] else "winner not known"
        text += f"\n  end    {rally['timeMs'] / 1000:6.2f} s {rally['hitter'] or '-':4s} {rally['name']}: {rally['end']}, {won}; said "
        if said is None:
            text += "nothing (no shots)"
            continue
        text += said["call"] or "no end seen"
        if said["p"] is not None:
            text += " (" + ", ".join(f"{said['p'][kind]:.2f} {kind}" for kind in ("in", "out", "net")) + f"; {said['winner'] or 'winner too close to call'})"
        text += f" at shot {said['shot']} ({said['hitMs'] / 1000:.2f} s)" + ("" if rally["lastShot"] else ", not the labelled last hit")
    for row in report["missed"]:
        text += f"\n  missed {row['timeMs'] / 1000:6.2f} s {row['hitter'] or '-':4s} {row['name']}"
    for row in report["extra"]:
        text += f"\n  extra  {row['timeMs'] / 1000:6.2f} s {row['hitter'] or '-':4s} ({row['evidence']})"
    for row in report["wrongHitter"]:
        text += f"\n  wrong hitter at {row['timeMs'] / 1000:.2f} s: said {row['foundHitter']}, was {row['hitter']}"
    return text


def _agrees(item: dict[str, Any], labels: ClipLabels, tolerance_ms: float) -> bool:
    """Whether the labels as saved give the analysis's answer to a disagreement listed: for a name,
    one it scores as is among those the analysis called, however it is written; for the end, the
    same last hit, and how it ended and who won wherever the analysis said."""
    field, theirs = item["field"], item["theirs"]
    if field == "hit":
        return any(abs(hit.time_ms - item["timeMs"]) <= tolerance_ms for hit in labels.hits) == theirs
    if field == "end":
        ended = next((hit for hit in labels.hits if hit.end is not None), None)
        if ended is None or ended.time_ms != theirs["timeMs"]:
            return False
        how = theirs["how"] not in HOWS or ended.end == theirs["how"]
        won = theirs.get("winner") not in PLAYERS or (ended.hitter is not None and winner_of(ended.hitter, ended.end) == theirs["winner"])
        return how and won
    if field in RALLY_FIELDS:
        return getattr(labels, field) == theirs
    hit = next((hit for hit in labels.hits if hit.time_ms == item["timeMs"]), None)
    if hit is None:
        return False
    if field == "hitter":
        return hit.hitter == theirs
    if field == "name":
        return bool(set(hit.labels) & set(str(theirs).split(" or ")))
    return hit.marks.get(field.split(".", 1)[1]) == theirs


def _changes(labels: ClipLabels, tolerance_ms: float = TOLERANCE_MS) -> dict[str, int]:
    """A checked file's disagreements listed, how many the labeller changed, and on how many of
    those the labels now give the analysis's answer."""
    changed = [item for item in labels.listed if item["outcome"] == "changed"]
    return {"listed": len(labels.listed), "changed": len(changed), "toTheAnalysis": sum(_agrees(item, labels, tolerance_ms) for item in changed)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score analyses against clips labelled by hand: the blind labels, and the checked ones beside them.")
    parser.add_argument("clips", nargs="+", help='"Clips/Clip 9.labels.json=clip9.analysis.json", one per clip')
    parser.add_argument("--tolerance-ms", type=float, default=TOLERANCE_MS)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    report: dict[str, Any] = {"toleranceMs": args.tolerance_ms, "clips": {}}
    pooled: dict[str, tuple[list, list, list]] = {"blind": ([], [], []), "checked": ([], [], [])}
    checked_clips = 0
    for item in args.clips:
        path, _, analysis_path = item.partition("=")
        analysis = json.loads(Path(analysis_path).read_text(encoding="utf-8"))
        blind = read_label_file(Path(path))
        beside = checked_beside(Path(path))
        checked = read_label_file(beside) if beside else None
        checked_clips += checked is not None
        entry: dict[str, Any] = {}
        for kind, labels in (("blind", blind), ("checked", checked)):
            if labels is None:
                entry[kind] = None
                continue
            rows, extras = match_clip(labels, analysis, args.tolerance_ms)
            rally = score_rally(labels, analysis, args.tolerance_ms)
            entry[kind] = summarise(rows, extras, [rally])
            print(_line(f"{blind.clip} {kind}", entry[kind]))
            for pool in (["blind", "checked"] if kind == "blind" and checked is None else [kind]):
                pooled[pool][0].extend(rows)
                pooled[pool][1].extend(extras)
                pooled[pool][2].append(rally)
        entry["changes"] = None if checked is None else _changes(checked, args.tolerance_ms)
        if checked is not None:
            changes = entry["changes"]
            print(f"  changed after seeing the analysis: {changes['changed']} of {changes['listed']} listed, {changes['toTheAnalysis']} to the analysis's answer")
        report["clips"][blind.clip] = entry
    if len(args.clips) > 1:
        report["pooled"] = {"blind": summarise(*pooled["blind"]), "checked": summarise(*pooled["checked"]) if checked_clips else None}
        for kind, title in (("blind", "All blind"), ("checked", f"All checked ({checked_clips} of {len(args.clips)} clips checked)")):
            if report["pooled"][kind] is None:
                continue
            summary = report["pooled"][kind]
            ends = summary["ends"]
            print(_line(title, {**summary, "missed": [], "extra": [], "wrongHitter": [], "ends": ends and {**ends, "rallies": []}}))
    if args.out:
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
