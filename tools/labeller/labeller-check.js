// tools/labeller/labeller-check.js
// The Check step: where a clip's blind labels and its analysis disagree, and the checked copy
// with what the labeller did about each. No DOM access; loaded after labeller-core.js.
(function (global, factory) {
  const api = factory(global.LabellerCore);
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  global.LabellerCheck = api;
})(typeof globalThis !== "undefined" ? globalThis : this, function (core) {
  "use strict";

  // As worker/evaluation/hand_labels.py.
  const TOLERANCE_MS = core.MATCH_TOLERANCE_MS;
  const SHOT_WITHIN_MS = 100;
  const TOO_CLOSE = "too close to call";
  const REASON_CALLS = { winner: "winner", "let in": "let in", "forced error": "forced", "unforced error": "unforced" };

  /** One-to-one pairs (found index, labelled index), the closest taken first, as Python's match_events. */
  function matchTimes(found, labelled, toleranceMs) {
    const candidates = [];
    found.forEach((p, pi) => labelled.forEach((t, ti) => {
      if (Math.abs(p - t) <= toleranceMs) candidates.push([Math.abs(p - t), pi, ti]);
    }));
    candidates.sort((a, b) => a[0] - b[0] || a[1] - b[1] || a[2] - b[2]);
    const usedFound = new Set();
    const usedLabelled = new Set();
    const pairs = [];
    for (const [, pi, ti] of candidates) {
      if (usedFound.has(pi) || usedLabelled.has(ti)) continue;
      usedFound.add(pi);
      usedLabelled.add(ti);
      pairs.push([pi, ti]);
    }
    return pairs.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  }

  const baseName = path => String(path).split(/[\\/]/).pop();

  /** Why an analysis file cannot be checked against this video, or that it found nothing. */
  function analysisProblem(analysis, videoName) {
    if (!analysis || typeof analysis !== "object" || !Array.isArray(analysis.events)) {
      return { message: "This is not an analysis file: it has no list of hits.", blocking: true };
    }
    if (baseName(analysis.video) !== baseName(videoName)) {
      return { message: `This analysis is of ${baseName(analysis.video)}, not ${baseName(videoName)}.`, blocking: true };
    }
    if (!Array.isArray(analysis.shots) || !analysis.shots.length) {
      return { message: "The analysis found no shots, so there is nothing to check: the checked labels are the blind ones.", blocking: false };
    }
    return null;
  }

  /**
   * Every place the labels and the analysis disagree: hits one side has and the other lacks, and
   * for matched hits the hitter, name and marks, in time order; then the rally's end, reason and
   * turn. An answer of too close to call, or a question one side left open, is no disagreement.
   */
  function disagreements(doc, analysis, toleranceMs = TOLERANCE_MS, shotWithinMs = SHOT_WITHIN_MS) {
    const shots = Array.isArray(analysis.shots) ? analysis.shots : [];
    if (!shots.length) return [];
    const hits = [...doc.shots].sort((a, b) => a.timeMs - b.timeMs);
    const found = analysis.events.filter(event => event && event.type === "contact");
    const pairs = matchTimes(found.map(event => event.timeMs), hits.map(hit => hit.timeMs), toleranceMs);
    const foundFor = new Map(pairs.map(([p, t]) => [t, p]));
    const shotAt = timeMs => {
      let best = null;
      for (const shot of shots) {
        const distance = Math.abs(shot.hitMs - timeMs);
        if (distance <= shotWithinMs && (best === null || distance < Math.abs(best.hitMs - timeMs))) best = shot;
      }
      return best;
    };
    const items = [];
    const hitAtShot = new Map();
    hits.forEach((hit, t) => {
      const timeMs = hit.timeMs;
      if (!foundFor.has(t)) {
        items.push({ field: "hit", timeMs, mine: true, theirs: false });
        return;
      }
      const shot = shotAt(found[foundFor.get(t)].timeMs);
      if (!shot) return;
      hitAtShot.set(shot.shot, timeMs);
      if (shot.hitter !== hit.hitter) items.push({ field: "hitter", timeMs, mine: hit.hitter, theirs: shot.hitter });
      const name = shot.name;
      if (!name) return;
      const labels = core.labelsFor(hit.name);
      const calls = String(name.call).split(" or ");
      if (labels.length && name.call !== TOO_CLOSE && !labels.some(label => calls.includes(label))) {
        items.push({ field: "name", timeMs, mine: hit.name, theirs: name.call, p: name.p });
      }
      for (const mark of core.MARKS) {
        const said = name[mark];
        if (hit.marks[mark] === null || !said || said.call === TOO_CLOSE) continue;
        // The analysis gives the chance of the mark; p is the chance of its own answer.
        const theirs = said.call === mark;
        if (theirs !== hit.marks[mark]) items.push({ field: `marks.${mark}`, timeMs, mine: hit.marks[mark], theirs, p: theirs ? said.p : 1 - said.p });
      }
    });
    const matched = new Set(pairs.map(([p]) => p));
    found.forEach((event, p) => {
      if (!matched.has(p)) items.push({ field: "hit", timeMs: event.timeMs, mine: false, theirs: true });
    });
    items.sort((a, b) => a.timeMs - b.timeMs || core.FIELDS.indexOf(a.field) - core.FIELDS.indexOf(b.field));

    const rally = (doc.rallies || [])[0];
    if (!rally) return items;
    const summary = analysis.summary || {};
    // A turn the analysis puts at a shot is the labelled hit that shot was matched to.
    const turnOf = entry => {
      const call = entry ? entry.call : null;
      if (Number.isInteger(call)) return hitAtShot.has(call) ? hitAtShot.get(call) : `shot ${call}`;
      return call === "no turn" ? "none" : call ?? null;
    };
    // The end: the hit it ended on, how, and who won. How and who won are compared only where
    // both sides said; the analysis can be sure of the winner and not of how.
    const end = summary.end;
    if (rally.end && end) {
      const last = shots[shots.length - 1];
      const mine = { timeMs: rally.end.timeMs, how: rally.end.how, winner: core.PLAYERS.includes(rally.winner) ? rally.winner : null };
      const theirs = { timeMs: hitAtShot.has(last.shot) ? hitAtShot.get(last.shot) : last.hitMs, how: end.call, winner: end.winner };
      const how = mine.how !== null && core.HOWS.includes(theirs.how) && theirs.how !== mine.how;
      const winner = mine.winner !== null && core.PLAYERS.includes(theirs.winner) && theirs.winner !== mine.winner;
      if (theirs.timeMs !== mine.timeMs || how || winner) items.push({ field: "end", timeMs: null, mine, theirs, p: end.p });
    }
    const reasons = summary.reasons || {};
    const reason = REASON_CALLS[reasons.call];
    if (rally.reason != null && reason && reason !== rally.reason) {
      items.push({ field: "reason", timeMs: null, mine: rally.reason, theirs: reason, p: reasons.p });
    }
    const turn = turnOf(reasons.turn);
    if (rally.turn != null && turn != null && turn !== TOO_CLOSE && turn !== rally.turn) {
      items.push({ field: "turn", timeMs: null, mine: rally.turn, theirs: turn, value: summary.valueTurn ?? null, valueAt: turnOf(summary.valueTurn) });
    }
    return items;
  }

  /** Keep the blind labels as they are now; every edit from here on is logged. */
  function freeze(state, blindDoc) {
    if (state.frozen) throw new Error("The blind labels are already frozen.");
    if (state.rallies.length !== 1 || blindDoc.rallies.length !== 1) {
      throw new Error("Check needs exactly one rally, ended and confirmed: the analysis takes one rally per clip.");
    }
    state.frozen = { blind: JSON.parse(JSON.stringify(blindDoc)), analysis: null, listed: [], changes: [], active: null };
  }

  function frozenOf(state) {
    if (!state.frozen) throw new Error("Freeze the blind labels first.");
    return state.frozen;
  }

  function startChecking(state, file, sha256, list) {
    const frozen = frozenOf(state);
    frozen.analysis = { file, sha256 };
    frozen.listed = list.map(item => ({ ...item, outcome: null }));
    frozen.active = null;
  }

  /** The disagreement being looked at: edits to its field and hit count as answers to it. */
  function setActive(state, index) {
    const frozen = frozenOf(state);
    if (index !== null && !frozen.listed[index]) throw new Error(`No disagreement at index ${index}`);
    frozen.active = index;
  }

  /**
   * Whether the labels now differ from the blind ones at a disagreement: the log holds a change to
   * its field on its hit (for a hit, any within the matching tolerance; for the end, also the
   * hitter of the hit it ended on, which decides who won).
   */
  function changedFor(state, item) {
    return frozenOf(state).changes.some(change => {
      if (item.timeMs === null) {
        return change.timeMs === null ? change.field === item.field : item.field === "end" && change.field === "hitter" && change.timeMs === item.mine.timeMs;
      }
      if (change.field !== item.field || change.timeMs === null) return false;
      return item.field === "hit" ? Math.abs(change.timeMs - item.timeMs) <= TOLERANCE_MS : change.timeMs === item.timeMs;
    });
  }

  const outcomeOf = (state, item, outcome) => (outcome === "cantTell" ? outcome : changedFor(state, item) ? "changed" : "kept");

  /** Can't tell, or else kept or changed as the labels now stand there, whichever was pressed; returns the outcome. */
  function resolve(state, index, outcome) {
    const frozen = frozenOf(state);
    if (!core.OUTCOMES.includes(outcome)) throw new Error(`Unknown outcome: ${outcome}`);
    if (!frozen.listed[index]) throw new Error(`No disagreement at index ${index}`);
    frozen.listed[index].outcome = outcomeOf(state, frozen.listed[index], outcome);
    return frozen.listed[index].outcome;
  }

  /** The checked labels: the labels as they are now, the analysis they were checked against, what was done about each disagreement, and every change. */
  function buildChecked(state) {
    const frozen = frozenOf(state);
    if (!frozen.analysis) throw new Error("Load the clip's analysis before saving checked labels.");
    const open = frozen.listed.filter(item => item.outcome === null).length;
    if (open) throw new Error(`${open} disagreement(s) not checked yet: Keep mine, Change mine or Can't tell on each before saving.`);
    const { doc, warnings } = core.buildGolden(state);
    if (doc.rallies.length !== 1) throw new Error("The checked labels must keep the clip's one rally.");
    // Kept or changed again, for edits made after an item was resolved.
    doc.checked = {
      analysis: { file: frozen.analysis.file, sha256: frozen.analysis.sha256 },
      listed: frozen.listed.map(item => ({ field: item.field, timeMs: item.timeMs, mine: item.mine, theirs: item.theirs, outcome: outcomeOf(state, item, item.outcome) })),
      changes: frozen.changes.map(change => ({ ...change })),
    };
    return { doc, warnings };
  }

  return { matchTimes, analysisProblem, disagreements, freeze, startChecking, setActive, changedFor, resolve, buildChecked };
});
