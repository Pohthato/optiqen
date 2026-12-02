// tools/labeller/labeller-check.test.ts
// @ts-nocheck
import { execFileSync } from "node:child_process";
import path from "node:path";
import { beforeAll, describe, expect, it } from "vitest";

const workerDir = path.resolve(import.meta.dirname, "..", "..", "worker");
const python = process.env.PYTHON ?? "python";

function runPython(code: string, input?: string): string {
  return execFileSync(python, ["-c", code], { cwd: workerDir, input, encoding: "utf8" });
}

let core: any;
let check: any;

beforeAll(async () => {
  await import("./labeller-core.js");
  await import("./labeller-check.js");
  core = (globalThis as any).LabellerCore;
  check = (globalThis as any).LabellerCheck;
});

/** Four labelled hits and one rally: ended in at 4000 by a winner, turned at 3000. */
function labelled() {
  const state = core.emptyState("Clip 9", 30, [1920, 1080]);
  core.setServer(state, "far");
  core.addContact(state, 1000, "serve");
  core.addContact(state, 2000, "lift");
  core.cycleMark(state, 1, "cross");
  core.addContact(state, 3000, "clear");
  core.addContact(state, 4000, "smash");
  core.startRally(state, 500);
  core.endRally(state, 5000);
  core.setRallyEnd(state, 0, 4000, "in");
  core.setReason(state, 0, "winner");
  core.setTurn(state, 0, 3000);
  return state;
}

const shot = (number: number, hitMs: number, hitter: string, call: string, details: any = {}) => ({
  shot: number, hitMs, hitter,
  name: { call, p: { [call]: 0.9 }, said: call, cross: details.cross ?? null, backhand: null, jump: null },
});

const ANALYSIS = {
  video: "Clip 9.mp4",
  events: [1010, 2050, 3500, 4020].map(timeMs => ({ type: "contact", timeMs, evidence: "flights" })),
  shots: [
    shot(1, 1010, "far", "serve"),
    shot(2, 2050, "near", "clear", { cross: { call: "straight", p: 0.1 } }),
    shot(3, 3500, "far", "drop"),
    shot(4, 4020, "far", "smash"),
  ],
  summary: {
    end: { shot: 4, hitter: "far", timeMs: 4400, p: { in: 0.1, out: 0.85, net: 0.05 }, call: "out", winner: "near", pHitterWon: 0.1 },
    reasons: { p: { "unforced error": 0.7 }, call: "unforced error", turn: { call: "no turn", pAt: [0, 0, 0, 0.2], pNoTurn: 0.8 } },
    valueTurn: { call: 2, pAt: [0, 0.6, 0.2, 0.1], pNoTurn: 0.1 },
  },
};

describe("labeller check: matching", () => {
  it("matchTimes agrees with Python", () => {
    let seed = 7;
    const random = () => ((seed = (seed * 1664525 + 1013904223) >>> 0) / 2 ** 32);
    const times = () => Array.from({ length: Math.floor(random() * 13) }, () => Math.round(random() * 60) * 50);
    const cases = Array.from({ length: 50 }, () => [times(), times()]);
    const pythonPairs = JSON.parse(
      runPython("import json,sys; from evaluation.metrics import match_events; print(json.dumps([match_events(f, t, 250).pairs for f, t in json.load(sys.stdin)]))", JSON.stringify(cases)),
    );
    expect(cases.map(([found, truth]) => check.matchTimes(found, truth, 250))).toEqual(pythonPairs);
  });
});

describe("labeller check: disagreements", () => {
  it("lists every kind of disagreement", () => {
    const items = check.disagreements(core.buildGolden(labelled()).doc, ANALYSIS);
    expect(items.map((item: any) => [item.field, item.timeMs])).toEqual([
      ["name", 2000], ["marks.cross", 2000], ["hit", 3000], ["hit", 3500], ["hitter", 4000], ["end", null], ["reason", null], ["turn", null],
    ]);
    const at = (field: string) => items.find((item: any) => item.field === field);
    expect(at("name")).toMatchObject({ mine: "lift", theirs: "clear", p: { clear: 0.9 } });
    // The analysis gave cross a chance of 0.1: its answer, straight, has 0.9.
    expect(at("marks.cross")).toMatchObject({ mine: true, theirs: false });
    expect(at("marks.cross").p).toBeCloseTo(0.9);
    expect(items[2]).toMatchObject({ mine: true, theirs: false });
    expect(items[3]).toMatchObject({ mine: false, theirs: true });
    expect(at("hitter")).toMatchObject({ mine: "near", theirs: "far" });
    expect(at("end")).toMatchObject({ mine: { timeMs: 4000, how: "in", winner: "near" }, theirs: { timeMs: 4000, how: "out", winner: "near" } });
    expect(at("reason")).toMatchObject({ mine: "winner", theirs: "unforced" });
    expect(at("turn")).toMatchObject({ mine: 3000, theirs: "none", value: ANALYSIS.summary.valueTurn });
  });

  it("a call of two names agrees with either, and too close to call is no disagreement", () => {
    const analysis = structuredClone(ANALYSIS);
    analysis.shots[1].name.call = "drop or lift";
    analysis.shots[1].name.cross = { call: "too close to call", p: 0.5 };
    analysis.summary.reasons.call = "too close to call";
    analysis.summary.reasons.turn.call = "too close to call";
    analysis.summary.end.call = "too close to call";
    const fields = check.disagreements(core.buildGolden(labelled()).doc, analysis).map((item: any) => item.field);
    expect(fields).toEqual(["hit", "hit", "hitter"]);
  });

  it("lists a sure winner beside an end too close to call, and no end the labels did not see", () => {
    const analysis = structuredClone(ANALYSIS);
    analysis.summary.end.call = "too close to call";
    analysis.summary.end.winner = "far";
    const end = check.disagreements(core.buildGolden(labelled()).doc, analysis).find((item: any) => item.field === "end");
    expect(end).toMatchObject({ mine: { timeMs: 4000, how: "in", winner: "near" }, theirs: { timeMs: 4000, how: "too close to call", winner: "far" } });
    const unseen = labelled();
    core.setRallyEnd(unseen, 0, 4000, null);
    expect(check.disagreements(core.buildGolden(unseen).doc, ANALYSIS).map((item: any) => item.field)).not.toContain("end");
  });

  it("refuses an analysis of another video and passes an empty one", () => {
    expect(check.analysisProblem({ video: "Clip 8.mp4", events: [], shots: [{}] }, "Clip 9.mp4").blocking).toBe(true);
    expect(check.analysisProblem({ video: "Clips/Clip 9.mp4", events: [], shots: [{}] }, "Clip 9.mp4")).toBeNull();
    expect(check.analysisProblem({ shots: [] }, "Clip 9.mp4").blocking).toBe(true);
    const empty = { video: "Clip 9.mp4", events: [], shots: [], summary: {} };
    expect(check.analysisProblem(empty, "Clip 9.mp4")).toMatchObject({ blocking: false });
    expect(check.disagreements(core.buildGolden(labelled()).doc, empty)).toEqual([]);
  });
});

describe("labeller check: freezing and the change log", () => {
  function checking() {
    const state = labelled();
    const blind = core.buildGolden(state).doc;
    check.freeze(state, blind);
    check.startChecking(state, "Clip 9.analysis.json", "a".repeat(64), check.disagreements(blind, ANALYSIS));
    return state;
  }

  it("logs edits after freezing and keeps the blind copy", () => {
    const state = checking();
    check.setActive(state, 0);
    core.setName(state, 1, "clear");
    check.setActive(state, null);
    core.removeContact(state, 2);
    core.addContact(state, 3500);
    // The rally turned on the hit at 3000, so deleting it clears the turn. The hitter at 4000
    // flips when 3000 goes and back when 3500 comes, so it is not a change.
    expect(state.frozen.changes.map((c: any) => [c.field, c.timeMs, c.before, c.after, c.analysisSaid])).toEqual([
      ["name", 2000, "lift", "clear", "clear"],
      ["hit", 3000, true, false, null],
      ["turn", null, 3000, null, null],
      ["hit", 3500, false, true, null],
    ]);
    expect(state.frozen.blind.shots).toHaveLength(4);
    expect(state.frozen.blind.shots[1].name).toBe("lift");
  });

  it("a hit deleted and added back on the same frame is compared with the blind labels again", () => {
    const state = checking();
    core.setName(state, 0, "short serve");
    core.removeContact(state, 0);
    core.addContact(state, 1000);
    expect(state.frozen.changes.map((c: any) => [c.field, c.timeMs, c.before, c.after])).toEqual([["name", 1000, "serve", ""]]);
    core.setName(state, 0, "serve");
    expect(state.frozen.changes).toEqual([]);
  });

  it("a change counts as from the list only when it is the active item's field and hit", () => {
    const state = checking();
    check.setActive(state, 0);
    core.cycleMark(state, 0, "jump");
    expect(state.frozen.changes[0]).toMatchObject({ field: "marks.jump", analysisSaid: null });
    check.setActive(state, 3);
    core.addContact(state, 3510);
    expect(state.frozen.changes[1]).toMatchObject({ field: "hit", timeMs: 3510, analysisSaid: true });
    expect(() => check.setActive(state, 99)).toThrow(/No disagreement/);
  });

  it("typing a name letter by letter logs one change, and undoing it logs none", () => {
    const state = checking();
    ["c", "cl", "cle", "clea", "clear"].forEach(name => core.setName(state, 1, name));
    expect(state.frozen.changes.map((c: any) => [c.field, c.before, c.after])).toEqual([["name", "lift", "clear"]]);
    core.setName(state, 1, "lift");
    expect(state.frozen.changes).toEqual([]);
  });

  it("logs the hitters a flip re-alternates and the rally fields it touches", () => {
    const state = checking();
    core.setHitter(state, 2, "near");
    expect(state.frozen.changes.map((c: any) => [c.field, c.timeMs, c.before, c.after])).toEqual([
      ["hitter", 3000, "far", "near"],
      ["hitter", 4000, "near", "far"],
    ]);
    core.setRallyEnd(state, 0, 4000, "out");
    core.setReason(state, 0, "forced");
    core.setTurn(state, 0, "none");
    // Changing how drops the reason (winner no longer fits); picking a new one merges with that.
    expect(state.frozen.changes.slice(2).map((c: any) => [c.field, c.before, c.after])).toEqual([
      ["end", { timeMs: 4000, how: "in" }, { timeMs: 4000, how: "out" }],
      ["reason", "winner", "forced"],
      ["turn", 3000, "none"],
    ]);
  });

  it("logs nothing before freezing", () => {
    const state = labelled();
    core.setName(state, 1, "clear");
    expect(state.frozen).toBeUndefined();
  });

  it("freezing needs exactly one rally, once", () => {
    const state = labelled();
    core.startRally(state, 6000);
    core.endRally(state, 7000);
    core.setRallyEnd(state, 1, null, null);
    expect(() => check.freeze(state, core.buildGolden(state).doc)).toThrow(/one rally/);
    const one = labelled();
    check.freeze(one, core.buildGolden(one).doc);
    expect(() => check.freeze(one, core.buildGolden(one).doc)).toThrow(/already/);
  });

  it("survives a reload mid-check", () => {
    const state = checking();
    check.setActive(state, 0);
    core.setName(state, 1, "clear");
    check.resolve(state, 0, "changed");
    const reloaded = core.normalizeState(JSON.parse(JSON.stringify(state)));
    expect(reloaded.frozen).toEqual(state.frozen);
    expect(reloaded.contacts).toEqual(state.contacts);
  });

  it("writes a checked file Python reads", () => {
    const state = checking();
    state.frozen.listed.forEach((item: any, i: number) => check.resolve(state, i, item.field === "name" ? "cantTell" : "kept"));
    expect(() => check.resolve(state, 0, "maybe")).toThrow(/outcome/);
    const { doc, warnings } = check.buildChecked(state);
    expect(warnings).toEqual([]);
    expect(doc.checked.analysis).toEqual({ file: "Clip 9.analysis.json", sha256: "a".repeat(64) });
    const out = JSON.parse(runPython(
      "import json,sys,tempfile,pathlib; from evaluation.golden import validate_golden; from evaluation.hand_labels import read_label_file\n" +
        "doc = json.load(sys.stdin); path = pathlib.Path(tempfile.mkdtemp()) / 'Clip 9.checked.json'; path.write_text(json.dumps(doc), encoding='utf-8')\n" +
        "labels = read_label_file(path); print(json.dumps({'errors': validate_golden(doc), 'labels': {str(int(h.time_ms)): list(h.labels) for h in labels.hits}}))",
      JSON.stringify(doc),
    ));
    expect(out.errors).toEqual([]);
    expect(out.labels["2000"]).toEqual([]);
    expect(out.labels["3000"]).toEqual(["clear"]);
  });

  it("will not save the checked file while a disagreement is open", () => {
    const state = checking();
    check.resolve(state, 1, "kept");
    expect(() => check.buildChecked(state)).toThrow(/7 disagreement\(s\) not checked yet/);
  });

  it("kept or changed is whether the labels changed there, when resolved and again when saved", () => {
    const state = checking();
    core.setName(state, 1, "clear");
    expect(check.resolve(state, 0, "kept")).toBe("changed"); // Keep mine after changing the name
    expect(check.resolve(state, 1, "changed")).toBe("kept"); // Done with the cross mark as it was
    state.frozen.listed.forEach((item: any, i: number) => i > 1 && check.resolve(state, i, "cantTell"));
    core.setName(state, 1, "lift");
    core.cycleMark(state, 1, "cross");
    expect(check.buildChecked(state).doc.checked.listed.slice(0, 3).map((item: any) => item.outcome)).toEqual(["kept", "changed", "cantTell"]);
  });

  it("a new hitter on the hit that ended the rally changes its end", () => {
    const state = checking();
    const end = state.frozen.listed.findIndex((item: any) => item.field === "end");
    core.setHitter(state, 3, "far");
    expect(check.resolve(state, end, "kept")).toBe("changed");
  });
});
