# worker/test_hand_labels.py
import copy
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

from evaluation.golden import winner_of
from evaluation.hand_labels import ClipLabels, LabelledHit, _changes, checked_beside, main, match_clip, read_label_file, score_rally, summarise


def shot(time_ms, hitter, name, cross=None, backhand=None, jump=None):
    return {"timeMs": time_ms, "hitter": hitter, "name": name, "marks": {"cross": cross, "backhand": backhand, "jump": jump}, "source": "added", "landing": None}


CLIP3 = [
    shot(1170, "far", "serve"), shot(1820, "near", "net"), shot(2510, "far", "chop net"), shot(3380, "near", "cross push/lift", cross=True),
    shot(4880, "far", "half smash"), shot(5460, "near", "cross block", cross=True), shot(6400, "far", "backhand cut off cross", cross=True, backhand=True),
    shot(7260, "near", "push", cross=False),
]
CLIP4 = [shot(500, "near", "serve")]


def label_doc(clip, shots, end=None, reason=None, turn=None, checked=None):
    """A version 2 label file: the shots and one rally ending at `end` = (time, how)."""
    shots = copy.deepcopy(shots)
    times =[item["timeMs"] for item in shots]
    hitter = {item["timeMs"]: item["hitter"] for item in shots}
    doc = {
        "schemaVersion": 2, "clipId": clip, "sourceFps": 30, "imageSize": [1920, 1080], "courtKeypoints": [],
        "contacts": [{"timeMs": t} for t in times], "shots": shots,
        "rallies": [{
            "startMs": max(0, times[0] - 600), "endMs": times[-1] + 1500, "winner": winner_of(hitter[end[0]], end[1]) if end else "unknown",
            "end": {"timeMs": end[0], "how": end[1]} if end else None, "reason": reason, "turn": turn, "notes": "",
        }],
    }
    if checked is not None:
        doc["checked"] = checked
    return doc


def write(folder, name, doc):
    path = Path(folder) / name
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


def checked_block(listed, changes=()):
    return {"analysis": {"file": "3.json", "sha256": "0" * 64}, "listed": list(listed), "changes": list(changes)}


def named(call):
    """A shot's name as the analysis gives it: alone at 0.9, or two names at 0.6 and 0.4."""
    first, *second = call.split(" or ")
    return {"call": call, "p": {first: 0.6, second[0]: 0.4} if second else {first: 0.9, "other": 0.1}}


def analysis(contacts, shots):
    return {
        "events": [{"type": "contact", "timeMs": t, "evidence": "flights"} for t in contacts],
        "shots": [{"shot": n, "hitMs": t, "hitter": who, **({"name": named(call)} if call else {})} for n, (t, who, call) in enumerate(shots, start=1)],
    }


class ReadLabelFileTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)

    def test_reads_hitters_names_marks_and_the_end(self):
        labels = read_label_file(write(self.folder.name, "Clip 3.labels.json", label_doc("Clip 3", CLIP3, end=(7260, "out"), reason="unforced", turn="none")))
        hits = labels.hits
        self.assertEqual(labels.clip, "Clip 3")
        self.assertEqual([h.time_ms for h in hits], [1170, 1820, 2510, 3380, 4880, 5460, 6400, 7260])
        self.assertEqual([h.hitter for h in hits], ["far", "near", "far", "near", "far", "near", "far", "near"])
        self.assertEqual([h.name for h in hits], ["serve", "net", "chop net", "cross push/lift", "half smash", "cross block", "backhand cut off cross", "push"])
        self.assertEqual([h.end for h in hits], [None] * 7 + ["out"])
        self.assertEqual((hits[3].labels, hits[6].labels), (("push", "lift"), ()))
        self.assertEqual(hits[6].marks, {"cross": True, "backhand": True, "jump": None})
        self.assertEqual((labels.reason, labels.turn), ("unforced", "none"))

    def test_a_file_that_is_not_valid_is_refused(self):
        doc = label_doc("Clip 3", CLIP3)
        doc["shots"][0]["hitter"] = "umpire"
        with self.assertRaisesRegex(ValueError, "hitter"):
            read_label_file(write(self.folder.name, "bad.labels.json", doc))

    def test_cant_tell_leaves_items_out(self):
        listed = [
            {"field": "name", "timeMs": 2510, "mine": "chop net", "theirs": "drop", "outcome": "cantTell"},
            {"field": "hit", "timeMs": 4880, "mine": True, "theirs": False, "outcome": "cantTell"},
            {"field": "hitter", "timeMs": 1820, "mine": "near", "theirs": "far", "outcome": "cantTell"},
            {"field": "marks.cross", "timeMs": 3380, "mine": True, "theirs": False, "outcome": "cantTell"},
            {"field": "reason", "timeMs": None, "mine": "unforced", "theirs": "forced", "outcome": "cantTell"},
        ]
        labels = read_label_file(write(self.folder.name, "Clip 3.checked.json", label_doc("Clip 3", CLIP3, end=(7260, "out"), reason="unforced", checked=checked_block(listed))))
        by_time = {h.time_ms: h for h in labels.hits}
        self.assertNotIn(4880, by_time)
        self.assertEqual(labels.ignored_ms, (4880,))
        self.assertEqual(by_time[2510].labels, ())
        self.assertIsNone(by_time[1820].hitter)
        self.assertIsNone(by_time[3380].marks["cross"])
        self.assertIsNone(labels.reason)
        rows, extras = match_clip(labels, analysis([1170, 4900], []))
        self.assertEqual([row["foundMs"] for row in rows if row["foundMs"] is not None], [1170])
        self.assertEqual(extras, [])

    def test_the_checked_file_beside_a_blind_one(self):
        blind = write(self.folder.name, "Clip 3.labels.json", label_doc("Clip 3", CLIP3))
        self.assertIsNone(checked_beside(blind))
        checked = write(self.folder.name, "Clip 3.checked.json", label_doc("Clip 3", CLIP3, checked=checked_block([])))
        self.assertEqual(checked_beside(blind), checked)


class ScoreTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name
        self.hits = read_label_file(write(self.folder, "Clip 3.labels.json", label_doc("Clip 3", CLIP3, end=(7260, "out"))))

    def test_hits_hitters_and_names_against_the_labels(self):
        found = analysis(
            [1150, 1850, 2600, 3300, 5500, 6400, 7200, 9000],
            [(1150, "far", "serve"), (1850, "near", "net"), (2600, "far", "drop or net"), (3300, "near", "lift"), (5500, "near", "net"), (7200, "far", "push"), (9000, "near", "clear")],
        )
        report = summarise(*match_clip(self.hits, found))
        self.assertEqual((report["labelled"], report["found"], report["matched"]), (8, 8, 7))
        self.assertEqual([row["timeMs"] for row in report["missed"]], [4880])
        self.assertEqual([row["timeMs"] for row in report["extra"]], [9000])
        self.assertEqual(report["timingMs"]["maxAbs"], 90.0)
        # 6.4 s was found with no shot: no hitter and no name. 7.26 s was given to the far player.
        self.assertEqual((report["hitterRight"], report["hitterKnown"]), (5, 6))
        self.assertEqual([row["timeMs"] for row in report["wrongHitter"]], [7260])
        names = report["names"]
        # Named: serve, net, drop for a net, lift for push or lift (right), net for a block, push.
        # The cut is not scored, so end to end adds only the missed smash.
        self.assertEqual((names["found"]["shots"], names["found"]["right"]), (6, 4))
        self.assertEqual((names["endToEnd"]["shots"], names["endToEnd"]["right"]), (7, 4))
        self.assertEqual(names["confusion"]["lift"], {"lift": 1})
        self.assertEqual(names["confusion"]["net"], {"net": 1, "drop": 1})
        self.assertLess(names["endToEnd"]["macroF1"], names["found"]["macroF1"])
        low, high = names["found"]["interval"]
        self.assertTrue(low <= names["found"]["macroF1"] <= high)
        # The model's own calls, the serve left out: net, lift, net (for the block) and push alone,
        # each said at 0.9; "drop or net" for the chop net has its label among the two.
        self.assertEqual(names["calls"], {"alone": {"given": 4, "right": 3, "meanP": 0.9}, "twoNames": {"given": 1, "labelAmong": 1}})

    def test_marks_yes_no_and_not_said(self):
        found = analysis([1170, 1820, 3380, 5460, 6400, 7260], [(1170, "far", "serve"), (1820, "near", "net"), (3380, "near", "push"), (5460, "near", "block"), (6400, "far", "drop"), (7260, "near", "push")])
        said = {1820: ("cross", "forehand"), 3380: ("cross", None), 5460: ("too close to call", "backhand"), 6400: ("straight", "backhand"), 7260: ("straight", "forehand")}
        for item in found["shots"]:
            if item["hitMs"] in said:
                cross, hand = said[item["hitMs"]]
                item["name"]["cross"] = {"call": cross, "p": 0.5}
                item["name"]["backhand"] = None if hand is None else {"call": hand, "p": 0.5}
        details = summarise(*match_clip(self.hits, found))["details"]
        # Marked cross: 3.38 s (cross push/lift), 5.46 s (cross block), 6.4 s (backhand cut off cross).
        self.assertEqual(details["cross"]["yes"], {"labelled": 3, "shots": 3, "calls": {"cross": 1, "straight": 1, "too close to call": 1}})
        # Marked not cross: the push at 7.26 s, said straight.
        self.assertEqual(details["cross"]["no"], {"labelled": 1, "shots": 1, "calls": {"straight": 1}})
        # Not said either way, the serve left out: 1.82 s, said to be cross.
        self.assertEqual(details["cross"]["notSaid"], {"shots": 1, "said": 1, "known": 1})
        self.assertEqual(details["backhand"]["yes"], {"labelled": 1, "shots": 1, "calls": {"backhand": 1}})
        self.assertEqual(details["backhand"]["notSaid"], {"shots": 4, "said": 1, "known": 3})  # 3.38 s had no body
        self.assertEqual(details["jump"]["yes"]["shots"], 0)

    def test_reason_and_turn_against_the_analysis(self):
        labels = read_label_file(write(self.folder, "Clip 3.labels.json", label_doc("Clip 3", CLIP3, end=(7260, "out"), reason="forced", turn=2510)))
        found = analysis([1170, 1820, 2510, 7260], [(1170, "far", "serve"), (1820, "near", "net"), (2510, "far", "net"), (7260, "near", "push")])
        found["summary"] = {"reasons": {"call": "forced error", "p": {"forced error": 0.8}, "turn": {"call": 3, "pAt": [0, 0, 0.9, 0], "pNoTurn": 0.1}}, "valueTurn": {"call": "no turn"}}
        rally = score_rally(labels, found)
        self.assertEqual(rally["reason"], {"label": "forced", "said": "forced", "p": {"forced error": 0.8}})
        self.assertEqual(rally["turn"], {"label": 2510, "said": 2510, "value": "none"})
        rows, extras = match_clip(labels, found)
        report = summarise(rows, extras, [rally])
        self.assertEqual((report["reasons"], report["turns"]), ({"labelled": 1, "called": 1, "right": 1}, {"labelled": 1, "called": 1, "right": 1}))
        found["summary"]["reasons"] = {"call": "too close to call", "p": {}, "turn": {"call": "no turn"}}
        rally = score_rally(labels, found)
        report = summarise(rows, extras, [rally])
        self.assertEqual((report["reasons"], report["turns"]), ({"labelled": 1, "called": 0, "right": 0}, {"labelled": 1, "called": 1, "right": 0}))

    def test_the_rally_end_against_how_the_analysis_ended_it(self):
        found = analysis([1170, 1820, 7260], [(1170, "far", "serve"), (1820, "near", "net"), (7260, "near", "push")])
        ends = summarise(*match_clip(self.hits, found))["ends"]
        # The push at 7.26 s went out, so the far player won; the analysis's last shot is that hit,
        # but it was not seen to come down.
        self.assertEqual((ends["labelled"], ends["lastShot"], ends["called"], ends["winnerCalled"]), (1, 1, 0, 0))
        rally = ends["rallies"][0]
        self.assertEqual((rally["end"], rally["winner"], rally["said"]["call"], rally["said"]["winner"]), ("out", "far", None, None))
        for call, won, right, won_right in (
            ("out", "far", 1, 1), ("net", "far", 0, 1), ("in", "near", 0, 0), ("too close to call", "far", None, 1), ("too close to call", "too close to call", None, None),
        ):
            found["summary"] = {"end": {"shot": 3, "hitter": "near", "call": call, "p": {"in": 0.0, "out": 0.5, "net": 0.5}, "winner": won}}
            ends = summarise(*match_clip(self.hits, found))["ends"]
            self.assertEqual((ends["called"], ends["right"]), (int(right is not None), right or 0))
            self.assertEqual((ends["winnerCalled"], ends["winnerRight"]), (int(won_right is not None), won_right or 0))
        # A later shot ends the analysis's rally: it is not the labelled last hit.
        found["shots"].append({"shot": 4, "hitMs": 9000, "hitter": "far"})
        found["summary"] = {"end": {"shot": 4, "hitter": "far", "call": "in", "p": {"in": 0.97, "out": 0.03, "net": 0.0}, "winner": "far"}}
        ends = summarise(*match_clip(self.hits, found))["ends"]
        self.assertEqual((ends["lastShot"], ends["called"], ends["right"], ends["winnerCalled"], ends["winnerRight"]), (0, 1, 0, 1, 1))
        clip4 = read_label_file(write(self.folder, "Clip 4.labels.json", label_doc("Clip 4", CLIP4)))
        self.assertIsNone(summarise(*match_clip(clip4, found))["ends"])

    def test_no_names_in_the_analysis_scores_hits_only(self):
        found = analysis([1170, 1820], [(1170, "far", None), (1820, "near", None)])
        report = summarise(*match_clip(self.hits, found))
        self.assertIsNone(report["names"])
        self.assertEqual(report["matched"], 2)

    def test_the_tolerance_decides_a_match(self):
        found = analysis([4880 + 240], [])
        self.assertEqual(summarise(*match_clip(self.hits, found))["matched"], 1)
        self.assertEqual(summarise(*match_clip(self.hits, found, tolerance_ms=200))["matched"], 0)

    def test_the_command_scores_each_clip_and_pools_them(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            clip3 = write(folder, "Clip 3.labels.json", label_doc("Clip 3", CLIP3, end=(7260, "out")))
            clip4 = write(folder, "Clip 4.labels.json", label_doc("Clip 4", CLIP4))
            write(folder, "3.json", analysis([1170, 1820], [(1820, "near", "net")]))
            write(folder, "4.json", analysis([500, 3000], []))
            with redirect_stdout(StringIO()) as printed:
                main([f"{clip3}={folder / '3.json'}", f"{clip4}={folder / '4.json'}", "--out", str(folder / "report.json")])
            report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
        pooled = report["pooled"]["blind"]
        self.assertEqual((pooled["labelled"], pooled["found"], pooled["matched"]), (9, 4, 3))
        self.assertIsNone(report["pooled"]["checked"])
        self.assertIn("All blind: labelled 9, found 4, matched 3", printed.getvalue())

    def test_the_command_prints_blind_and_checked(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            clip3 = write(folder, "Clip 3.labels.json", label_doc("Clip 3", CLIP3, end=(7260, "out")))
            fixed = [dict(item, name="drop") if item["timeMs"] == 2510 else item for item in CLIP3]
            listed = [
                {"field": "name", "timeMs": 2510, "mine": "chop net", "theirs": "drop", "outcome": "changed"},
                {"field": "hit", "timeMs": 9000, "mine": False, "theirs": True, "outcome": "kept"},
            ]
            changes = [{"timeMs": 2510, "field": "name", "before": "chop net", "after": "drop", "analysisSaid": "drop"}]
            write(folder, "Clip 3.checked.json", label_doc("Clip 3", fixed, end=(7260, "out"), checked=checked_block(listed, changes)))
            write(folder, "3.json", analysis([1170, 2510, 9000], [(2510, "far", "drop")]))
            with redirect_stdout(StringIO()) as printed:
                main([f"{clip3}={folder / '3.json'}", "--out", str(folder / "report.json")])
            report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
        text = printed.getvalue()
        self.assertIn("Clip 3 blind:", text)
        self.assertIn("Clip 3 checked:", text)
        self.assertIn("changed after seeing the analysis: 1 of 2 listed, 1 to the analysis's answer", text)
        clip = report["clips"]["Clip 3"]
        self.assertEqual((clip["blind"]["names"]["found"]["right"], clip["checked"]["names"]["found"]["right"]), (0, 1))
        self.assertEqual(clip["changes"], {"listed": 2, "changed": 1, "toTheAnalysis": 1})

    def test_changes_to_the_analysiss_answer_are_counted_against_the_labels_as_saved(self):
        no_marks = {"cross": None, "backhand": None, "jump": None}
        hits = [
            LabelledHit(1000, "near", "backhand drop", ("drop",), marks=no_marks),
            LabelledHit(2000, "far", "lift", ("lift",), marks=no_marks),
            LabelledHit(3000, "near", "clear", ("clear",), marks=no_marks),
            LabelledHit(4000, "far", "smash", ("smash",), "out", {"cross": False, "backhand": None, "jump": None}),
        ]
        listed = (
            {"field": "name", "timeMs": 1000, "mine": "chop", "theirs": "drop", "outcome": "changed"},
            {"field": "name", "timeMs": 2000, "mine": "clear", "theirs": "drop or lift", "outcome": "changed"},
            {"field": "name", "timeMs": 3000, "mine": "smash", "theirs": "drop", "outcome": "changed"},
            {"field": "hit", "timeMs": 5000, "mine": True, "theirs": False, "outcome": "changed"},
            {"field": "marks.cross", "timeMs": 4000, "mine": True, "theirs": False, "outcome": "changed"},
            {"field": "end", "timeMs": None, "mine": {"timeMs": 4000, "how": "in", "winner": "far"}, "theirs": {"timeMs": 4000, "how": "out", "winner": "near"}, "outcome": "changed"},
            {"field": "reason", "timeMs": None, "mine": "winner", "theirs": "unforced", "outcome": "changed"},
            {"field": "hitter", "timeMs": 4000, "mine": "far", "theirs": "near", "outcome": "kept"},
        )
        # The name at 3000 and the reason changed, but not to what the analysis said.
        self.assertEqual(_changes(ClipLabels("Clip 1", hits, "forced", None, listed=listed)), {"listed": 8, "changed": 7, "toTheAnalysis": 5})

    def test_cant_tell_on_a_hit_leaves_the_hits_around_it_matched(self):
        labels = ClipLabels("Clip 1", [LabelledHit(3300, "near", "clear", ("clear",))], None, None, ignored_ms=(3600,))
        rows, extras = match_clip(labels, analysis([3390, 3610], []))
        # 3390 is within the tolerance of the hit at 3600 too, but closer to 3300; 3610 is the hit
        # the labeller could not tell, so it counts neither way.
        self.assertEqual([row["foundMs"] for row in rows], [3390])
        self.assertEqual(extras, [])

    def test_cant_tell_on_the_end_hitter_leaves_the_winner_unscored(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            clip3 = write(folder, "Clip 3.labels.json", label_doc("Clip 3", CLIP3, end=(7260, "out")))
            listed = [{"field": "hitter", "timeMs": 7260, "mine": "near", "theirs": "far", "outcome": "cantTell"}]
            write(folder, "Clip 3.checked.json", label_doc("Clip 3", CLIP3, end=(7260, "out"), checked=checked_block(listed)))
            found = analysis([1170, 1820, 7260], [(1170, "far", "serve"), (1820, "near", "net"), (7260, "far", "push")])
            found["summary"] = {"end": {"shot": 3, "hitter": "far", "call": "out", "p": {"in": 0.0, "out": 0.9, "net": 0.1}, "winner": "near"}}
            write(folder, "3.json", found)
            with redirect_stdout(StringIO()) as printed:
                main([f"{clip3}={folder / '3.json'}", "--out", str(folder / "report.json")])
            report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
        ends = report["clips"]["Clip 3"]["checked"]["ends"]
        self.assertEqual((ends["called"], ends["right"], ends["winnerCalled"], ends["winnerRight"]), (1, 1, 0, 0))
        self.assertIn("winner called 0 (right 0)", printed.getvalue())

if __name__ == "__main__":
    unittest.main()
