// tools/labeller/labeller-core.js
// Pure labelling logic for the golden-set labeller. No DOM access, so it is unit-tested
// under vitest and loaded as a classic script by index.html (works from file://).
(function (global, factory) {
  const api = factory();
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  global.LabellerCore = api;
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  "use strict";

  // Keep these in sync with worker/geometry/court_model.py and worker/evaluation/golden.py;
  // labeller-core.test.ts fails if they drift.
  const SHOT_LABELS = ["serve", "clear", "drop", "net", "lift", "drive", "push", "smash", "block", "other"];
  const ROWS = ["back0", "long0", "short0", "short1", "long1", "back1"];
  const COLUMNS = ["dl", "sl", "c", "sr", "dr"];
  const KEYPOINT_NAMES = [
    ...ROWS.flatMap(row => COLUMNS.map(column => `${row}_${column}`)),
    "post_left_base",
    "post_left_top",
    "post_right_base",
    "post_right_top",
    "net_centre_top",
  ];
  const WINNERS = ["near", "far", "unknown"];
  const PLAYERS = ["near", "far"];
  const SCHEMA_VERSIONS = [1, 2];
  // Where a hit came from: a sound hint accepted, added by hand, or converted from hittimes.txt.
  const SOURCES = ["sound", "added", "hittimes"];
  // Each true, false or null (not said).
  const MARKS = ["cross", "backhand", "jump"];
  // A typed name sets a mark when one of its words starts like this; "across" is not "cross".
  const MARK_WORDS = { cross: /\bcros/i, backhand: /\bbackhand/i, jump: /\bjump/i };
  const HOWS = ["in", "out", "net"];
  const REASONS = { in: ["winner", "let in"], out: ["forced", "unforced"], net: ["forced", "unforced"] };
  const FIELDS = ["hit", "hitter", "name", "marks.cross", "marks.backhand", "marks.jump", "end", "reason", "turn"];
  const RALLY_FIELDS = ["end", "reason", "turn"];
  const OUTCOMES = ["kept", "changed", "cantTell"];
  // A labelled hit and a found one are the same hit this close together, as hand_labels.py.
  const MATCH_TOLERANCE_MS = 250;
  // The scored names a written name may be, from the first of these words it contains.
  const NAME_WORDS = [
    ["cut", []],
    ["serve", ["serve"]],
    ["smash", ["smash"]],
    ["drop", ["drop"]],
    ["clear", ["clear"]],
    ["block", ["block"]],
    ["drive", ["drive"]],
    ["lift", ["lift"]],
    ["push", ["push"]],
    ["net", ["net"]],
  ];
  const COCO_JOINTS = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
  ];
  // Joint pairs drawn as limbs.
  const SKELETON = [[5, 6], [5, 7], [7, 9], [6, 8], [8, 10], [5, 11], [6, 12], [11, 12], [11, 13], [13, 15], [12, 14], [14, 16], [0, 1], [0, 2], [1, 3], [2, 4]];
  const MERGE_WINDOW_MS = 20;
  // Sound reaches a phone 15-45 ms after the racket meets the shuttle on a court.
  const SOUND_LEAD_MS = 30;
  const RALLY_GAP_MS = 2500;
  // A suggested hit is accepted only at a frame this close to it; anything further is a different hit.
  const SUGGESTION_WINDOW_MS = 250;
  const KEYPOINT_SOURCES = ["clicked", "adjusted", "proposed"];
  // Shuttle clicks: just before each hit (incoming), just after, then early and mid flight.
  const SHUTTLE_OFFSETS_MS = [-130, 70, 200, 400];

  // Court geometry in metres, mirroring worker/geometry/court_model.py.
  // BWF dimensions run to the outer edges of the 40 mm lines; points are line centres, half a line inside.
  const SINGLES_WIDTH_M = 5.18;
  const DOUBLES_MARGIN_M = 0.46;
  const COURT_LENGTH_M = 13.4;
  const NET_Y_M = COURT_LENGTH_M / 2;
  const HALF_LINE_M = 0.02;
  const COLUMN_X = {
    dl: -DOUBLES_MARGIN_M + HALF_LINE_M,
    sl: HALF_LINE_M,
    c: SINGLES_WIDTH_M / 2,
    sr: SINGLES_WIDTH_M - HALF_LINE_M,
    dr: SINGLES_WIDTH_M + DOUBLES_MARGIN_M - HALF_LINE_M,
  };
  const ROW_Y = {
    back0: HALF_LINE_M,
    long0: 0.76 + HALF_LINE_M,
    short0: NET_Y_M - 1.98 - HALF_LINE_M,
    short1: NET_Y_M + 1.98 + HALF_LINE_M,
    long1: COURT_LENGTH_M - 0.76 - HALF_LINE_M,
    back1: COURT_LENGTH_M - HALF_LINE_M,
  };
  const KEYPOINT_POSITIONS = {};
  for (const row of ROWS) for (const column of COLUMNS) KEYPOINT_POSITIONS[`${row}_${column}`] = [COLUMN_X[column], ROW_Y[row], 0];
  KEYPOINT_POSITIONS.post_left_base = [COLUMN_X.dl, NET_Y_M, 0];
  KEYPOINT_POSITIONS.post_left_top = [COLUMN_X.dl, NET_Y_M, 1.55];
  KEYPOINT_POSITIONS.post_right_base = [COLUMN_X.dr, NET_Y_M, 0];
  KEYPOINT_POSITIONS.post_right_top = [COLUMN_X.dr, NET_Y_M, 1.55];
  KEYPOINT_POSITIONS.net_centre_top = [COLUMN_X.c, NET_Y_M, 1.524];
  const FLOOR_NAMES = KEYPOINT_NAMES.filter(name => KEYPOINT_POSITIONS[name][2] === 0);
  // Painted lines as pairs of named floor points, plus the line under the net for orientation.
  const COURT_LINES = [
    ...ROWS.map(row => [`${row}_dl`, `${row}_dr`]),
    ...["dl", "sl", "sr", "dr"].map(column => [`back0_${column}`, `back1_${column}`]),
    ["back0_c", "short0_c"],
    ["short1_c", "back1_c"],
    ["post_left_base", "post_right_base"],
  ];

  const round2 = n => Math.round(n * 100) / 100;

  // A collapsed window or hidden tab gives the page zero-size layout, so coordinate maths
  // can yield NaN/Infinity. JSON.stringify would turn those into null in the export.
  function finite(value, what) {
    if (!Number.isFinite(value)) throw new Error(`${what} must be a finite number`);
    return value;
  }

  function emptyState(clipId, fps, imageSize) {
    return {
      clipId,
      fps,
      imageSize: [imageSize[0], imageSize[1]],
      keypoints: {},
      contacts: [],
      rallies: [],
      server: "near",
      selectedPlayer: null,
      poses: {},
      shuttle: {},
      hitSuggestions: [],
    };
  }

  const noMarks = () => ({ cross: null, backhand: null, jump: null });
  const otherPlayer = player => (player === "near" ? "far" : "near");

  function newRally(startMs, endMs) {
    return { startMs, endMs, winner: "unknown", end: null, reason: null, turn: null, notes: "" };
  }

  /** Fill in fields that autosaves from older versions of the labeller lack. */
  function normalizeState(saved) {
    const state = {
      ...emptyState(saved.clipId, saved.fps, saved.imageSize || [0, 0]),
      ...saved,
      server: PLAYERS.includes(saved.server) ? saved.server : "near",
      contacts: (saved.contacts || []).map(contact => {
        if ("name" in contact) return contact;
        const { label, ...rest } = contact;
        return { ...rest, hitter: null, hitterSet: false, name: !label || label === "other" ? "" : label, marks: noMarks(), source: "added" };
      }),
      rallies: (saved.rallies || []).map(rally => ({ ...newRally(rally.startMs, rally.endMs), ...rally })),
      poses: saved.poses || {},
      shuttle: saved.shuttle || {},
      hitSuggestions: saved.hitSuggestions || [],
      selectedPlayer: saved.selectedPlayer || null,
    };
    settle(state);
    return state;
  }

  function contactAt(state, index) {
    if (!state.contacts[index]) throw new Error(`No contact at index ${index}`);
    return state.contacts[index];
  }

  function rallyAt(state, index) {
    if (!state.rallies[index]) throw new Error(`No rally at index ${index}`);
    return state.rallies[index];
  }

  function checkPlayer(player) {
    if (!PLAYERS.includes(player)) throw new Error(`A hitter must be near or far, not ${player}`);
  }

  /** Who won a rally that ended at `hitter`'s shot, as Python's winner_of. */
  function winnerOf(hitter, how) {
    if (how === null) return "unknown";
    return how === "in" ? hitter : otherPlayer(hitter);
  }

  /**
   * Hitters alternate from the server, except hits set by hand; the first hit is the serve, so a
   * hand-set first hitter becomes the server. Each rally's winner follows the hit it ended on.
   */
  function settle(state) {
    state.contacts.forEach((contact, i) => {
      if (i === 0) {
        if (contact.hitterSet) state.server = contact.hitter;
        contact.hitterSet = false;
        contact.hitter = state.server;
      } else if (!contact.hitterSet) {
        contact.hitter = otherPlayer(state.contacts[i - 1].hitter);
      }
    });
    for (const rally of state.rallies) {
      if (!rally.end) continue;
      const hit = state.contacts.find(contact => contact.timeMs === rally.end.timeMs);
      rally.winner = hit ? winnerOf(hit.hitter, rally.end.how) : "unknown";
    }
  }

  // ---- The change log: once the blind labels are frozen, every edit to a field is logged ----

  const sameValue = (a, b) => JSON.stringify(a) === JSON.stringify(b);
  const copy = value => (value === undefined ? null : JSON.parse(JSON.stringify(value)));

  /** What the blind labels said for a field of a hit, or of the rally; has is false for a hit they lack. */
  function blindValue(blind, field, timeMs) {
    if (field === "hit") return { has: true, value: blind.shots.some(shot => shot.timeMs === timeMs) };
    if (RALLY_FIELDS.includes(field)) return { has: true, value: blind.rallies[0][field] ?? null };
    const shot = blind.shots.find(item => item.timeMs === timeMs);
    if (!shot) return { has: false };
    return { has: true, value: field.startsWith("marks.") ? shot.marks[field.slice("marks.".length)] : shot[field] };
  }

  /** The answer of the disagreement being looked at, when a change is to its field and hit. */
  function analysisSaid(frozen, field, timeMs) {
    const item = frozen.active === null ? undefined : frozen.listed[frozen.active];
    if (!item || item.field !== field) return null;
    if (item.timeMs === null || timeMs === null) return item.timeMs === timeMs ? item.theirs : null;
    const same = field === "hit" ? Math.abs(item.timeMs - timeMs) <= MATCH_TOLERANCE_MS : item.timeMs === timeMs;
    return same ? item.theirs : null;
  }

  /**
   * One entry per field and hit (timeMs null for the rally), from what the blind labels said (for a
   * hit added since, the value before its first edit) to the value now; an edit back removes it.
   */
  function logChange(state, timeMs, field, before, after) {
    const frozen = state.frozen;
    if (!frozen) return;
    const said = analysisSaid(frozen, field, timeMs);
    let index = frozen.changes.length - 1;
    while (index >= 0 && !(frozen.changes[index].field === field && frozen.changes[index].timeMs === timeMs)) index -= 1;
    if (index >= 0) {
      const change = frozen.changes[index];
      if (sameValue(change.before, after)) frozen.changes.splice(index, 1);
      else Object.assign(change, { after: copy(after), analysisSaid: said ?? change.analysisSaid });
      return;
    }
    const blind = blindValue(frozen.blind, field, timeMs);
    const start = blind.has ? blind.value : before;
    if (!sameValue(start, after)) frozen.changes.push({ timeMs, field, before: copy(start), after: copy(after), analysisSaid: copy(said) });
  }

  const hittersOf = state => new Map(state.contacts.map(contact => [contact.timeMs, contact.hitter]));

  /** Hitters that settling re-alternated. */
  function logHitters(state, before) {
    if (!state.frozen) return;
    for (const contact of state.contacts) {
      const was = before.get(contact.timeMs);
      if (was !== undefined && was !== contact.hitter) logChange(state, contact.timeMs, "hitter", was, contact.hitter);
    }
  }

  /** A hit's own fields against the blind labels' hit at the same time, when they had one. */
  function logHitFields(state, contact) {
    if (!state.frozen || !blindValue(state.frozen.blind, "name", contact.timeMs).has) return;
    logChange(state, contact.timeMs, "hitter", null, contact.hitter);
    logChange(state, contact.timeMs, "name", null, contact.name);
    for (const mark of MARKS) logChange(state, contact.timeMs, `marks.${mark}`, null, contact.marks[mark]);
  }

  const rallyFieldsOf = rally => ({ end: copy(rally.end), reason: rally.reason, turn: rally.turn });

  function logRallyFields(state, before, rally) {
    for (const field of RALLY_FIELDS) {
      const after = field === "end" ? copy(rally.end) : rally[field];
      if (!sameValue(before[field], after)) logChange(state, null, field, before[field], after);
    }
  }

  /** The scored names a written name counts as, as Python's labels_for: [] when it is not scored. */
  function labelsFor(name) {
    const words = String(name).toLowerCase().split(/[:,(]/)[0].trim().split(/\s+/).join(" ");
    if (words.includes("push") && words.includes("lift")) return ["push", "lift"];
    const found = NAME_WORDS.find(([word]) => words.includes(word));
    return found ? [...found[1]] : [];
  }

  /** The name as typed; a mark word in it sets that mark, and nothing typed clears one. */
  function nameHit(contact, name) {
    contact.name = String(name);
    for (const mark of MARKS) if (MARK_WORDS[mark].test(contact.name)) contact.marks[mark] = true;
  }

  function addContact(state, timeMs, name = "", source = "added") {
    const time = Math.round(finite(timeMs, "Contact time"));
    const existing = state.contacts.findIndex(contact => Math.abs(contact.timeMs - time) <= MERGE_WINDOW_MS);
    if (existing >= 0) return existing;
    const hitters = hittersOf(state);
    const contact = { timeMs: time, hitter: state.server, hitterSet: false, name: "", marks: noMarks(), source };
    nameHit(contact, name);
    state.contacts.push(contact);
    state.contacts.sort((a, b) => a.timeMs - b.timeMs);
    settle(state);
    logChange(state, time, "hit", false, true);
    logHitters(state, hitters);
    logHitFields(state, contact);
    return state.contacts.indexOf(contact);
  }

  function setServer(state, hitter) {
    checkPlayer(hitter);
    const hitters = hittersOf(state);
    state.server = hitter;
    settle(state);
    logHitters(state, hitters);
  }

  function setHitter(state, index, hitter) {
    checkPlayer(hitter);
    const contact = contactAt(state, index);
    const hitters = hittersOf(state);
    contact.hitter = hitter;
    contact.hitterSet = true;
    settle(state);
    logHitters(state, hitters);
  }

  function setName(state, index, name) {
    const contact = contactAt(state, index);
    const before = { name: contact.name, ...contact.marks };
    nameHit(contact, name);
    logChange(state, contact.timeMs, "name", before.name, contact.name);
    for (const mark of MARKS) if (before[mark] !== contact.marks[mark]) logChange(state, contact.timeMs, `marks.${mark}`, before[mark], contact.marks[mark]);
  }

  /** Not said, then yes, then no, then not said again. */
  function cycleMark(state, index, mark) {
    if (!MARKS.includes(mark)) throw new Error(`Unknown mark: ${mark}`);
    const contact = contactAt(state, index);
    const before = contact.marks[mark];
    contact.marks[mark] = before === null ? true : before === true ? false : null;
    logChange(state, contact.timeMs, `marks.${mark}`, before, contact.marks[mark]);
  }

  /**
   * Deleting a hit also drops its pose, and any rally end or turn on it. Once frozen, the hit is
   * logged as removed and the log forgets its own fields: added back, it is compared afresh.
   */
  function removeContact(state, index) {
    const hitters = hittersOf(state);
    const [removed] = state.contacts.splice(index, 1);
    if (!removed) return;
    if (state.poses) delete state.poses[String(removed.timeMs)];
    const rallies = state.rallies.map(rally => {
      const before = rallyFieldsOf(rally);
      if (rally.end && rally.end.timeMs === removed.timeMs) Object.assign(rally, { end: null, reason: null, winner: "unknown" });
      if (rally.turn === removed.timeMs) rally.turn = null;
      return before;
    });
    settle(state);
    if (!state.frozen) return;
    state.frozen.changes = state.frozen.changes.filter(change => change.timeMs !== removed.timeMs || change.field === "hit");
    logChange(state, removed.timeMs, "hit", true, false);
    state.rallies.forEach((rally, i) => logRallyFields(state, rallies[i], rally));
    logHitters(state, hitters);
  }

  function nearestContactIndex(state, timeMs, toleranceMs = Infinity) {
    let best = -1;
    let bestDistance = Infinity;
    state.contacts.forEach((contact, index) => {
      const distance = Math.abs(contact.timeMs - timeMs);
      if (distance <= toleranceMs && distance < bestDistance) {
        best = index;
        bestDistance = distance;
      }
    });
    return best;
  }

  function startRally(state, timeMs) {
    const time = Math.round(finite(timeMs, "Rally start"));
    const open = state.rallies.find(rally => rally.endMs === null);
    if (open) {
      open.startMs = time;
      return;
    }
    state.rallies.push(newRally(time, null));
  }

  function endRally(state, timeMs) {
    const open = state.rallies.find(rally => rally.endMs === null);
    if (!open) throw new Error("No rally is open. Press R to start one first.");
    const time = Math.round(finite(timeMs, "Rally end"));
    if (time <= open.startMs) throw new Error("A rally must end after it starts.");
    open.endMs = time;
  }

  const reasonFits = (reason, how) => reason === null || (REASONS[how] || []).includes(reason);

  /**
   * The hit the rally ended on and how (in, out, net, or null when not seen); null for both when
   * not said. This confirms a suggested rally; a reason that no longer fits is dropped.
   */
  function setRallyEnd(state, index, timeMs, how) {
    const rally = rallyAt(state, index);
    const before = rallyFieldsOf(rally);
    if (how !== null && !HOWS.includes(how)) throw new Error(`A rally ends in, out or in the net, or how is not seen; not ${how}.`);
    if (timeMs === null) {
      if (how !== null) throw new Error("Say which hit ended the rally before how it ended.");
      Object.assign(rally, { end: null, winner: "unknown" });
    } else {
      if (!state.contacts.some(contact => contact.timeMs === timeMs)) throw new Error(`No hit at ${timeMs} ms to end the rally on.`);
      rally.end = { timeMs, how };
    }
    if (!reasonFits(rally.reason, how)) rally.reason = null;
    delete rally.confirmed;
    settle(state);
    logRallyFields(state, before, rally);
  }

  function setReason(state, index, reason) {
    const rally = rallyAt(state, index);
    const how = rally.end ? rally.end.how : null;
    if (!reasonFits(reason, how)) throw new Error(`"${reason}" does not fit a rally that ended ${how === null ? "not seen" : how}.`);
    const before = rallyFieldsOf(rally);
    rally.reason = reason;
    logRallyFields(state, before, rally);
  }

  /** Where the rally turned: null when not said, "none", or the time of the hit it turned on. */
  function setTurn(state, index, turn) {
    const rally = rallyAt(state, index);
    if (turn !== null && turn !== "none" && !state.contacts.some(contact => contact.timeMs === turn)) {
      throw new Error("A turn is not said, none, or a hit's time.");
    }
    const before = rallyFieldsOf(rally);
    rally.turn = turn;
    logRallyFields(state, before, rally);
  }

  function setNotes(state, index, text) {
    rallyAt(state, index).notes = String(text);
  }

  // timeMs is the frame the point was clicked on: handheld clips move the camera, so a
  // court point only means something together with its frame.
  // source records where the point came from: "clicked" by a person, "proposed" by the
  // geometry and accepted as-is, or "adjusted" (a proposal a person moved). Missing = clicked.
  function setKeypoint(state, name, x, y, timeMs, source) {
    if (!KEYPOINT_NAMES.includes(name)) throw new Error(`Unknown court keypoint: ${name}`);
    if (source !== undefined && !KEYPOINT_SOURCES.includes(source)) throw new Error(`Unknown keypoint source: ${source}`);
    const point = { x: round2(finite(x, "Pixel x")), y: round2(finite(y, "Pixel y")) };
    if (timeMs !== undefined) point.timeMs = Math.round(finite(timeMs, "Keypoint time"));
    if (source !== undefined) point.source = source;
    state.keypoints[name] = point;
  }

  /** A person placed or dragged a point on the frame at timeMs; proposals they move become adjusted. */
  function moveKeypoint(state, name, x, y, timeMs) {
    const existing = state.keypoints[name];
    const source = existing && (existing.source === "proposed" || existing.source === "adjusted") ? "adjusted" : "clicked";
    setKeypoint(state, name, x, y, timeMs, source);
  }

  function removeKeypoint(state, name) {
    delete state.keypoints[name];
  }

  // ---- Court completion: a homography from clicked floor points proposes the rest ----

  function solveLinear(matrix, vector) {
    const n = vector.length;
    const a = matrix.map((row, i) => [...row, vector[i]]);
    for (let col = 0; col < n; col += 1) {
      let pivot = col;
      for (let r = col + 1; r < n; r += 1) if (Math.abs(a[r][col]) > Math.abs(a[pivot][col])) pivot = r;
      if (Math.abs(a[pivot][col]) < 1e-10) return null;
      [a[col], a[pivot]] = [a[pivot], a[col]];
      for (let r = 0; r < n; r += 1) {
        if (r === col) continue;
        const factor = a[r][col] / a[col][col];
        for (let c = col; c <= n; c += 1) a[r][c] -= factor * a[col][c];
      }
    }
    return a.map((row, i) => row[n] / row[i]);
  }

  // Similarity transform moving points to their centroid with mean distance sqrt(2), which
  // keeps the least-squares system well conditioned when mixing metres and pixels.
  function normaliser(points) {
    const cx = points.reduce((sum, p) => sum + p[0], 0) / points.length;
    const cy = points.reduce((sum, p) => sum + p[1], 0) / points.length;
    const spread = points.reduce((sum, p) => sum + Math.hypot(p[0] - cx, p[1] - cy), 0) / points.length;
    const s = spread > 0 ? Math.SQRT2 / spread : 1;
    return [[s, 0, -s * cx], [0, s, -s * cy], [0, 0, 1]];
  }

  function multiply3(a, b) {
    return a.map(row => [0, 1, 2].map(col => row[0] * b[0][col] + row[1] * b[1][col] + row[2] * b[2][col]));
  }

  function transformPoint(h, point) {
    const [x, y] = point;
    const w = h[2][0] * x + h[2][1] * y + h[2][2];
    return [(h[0][0] * x + h[0][1] * y + h[0][2]) / w, (h[1][0] * x + h[1][1] * y + h[1][2]) / w, w];
  }

  /** Least-squares homography from >= 4 point pairs; null when degenerate. */
  function homography(from, to) {
    if (from.length < 4 || from.length !== to.length) return null;
    const tf = normaliser(from);
    const tt = normaliser(to);
    const a = Array.from({ length: 8 }, () => new Array(8).fill(0));
    const b = new Array(8).fill(0);
    for (let i = 0; i < from.length; i += 1) {
      const [x, y] = transformPoint(tf, from[i]);
      const [u, v] = transformPoint(tt, to[i]);
      for (const row of [[x, y, 1, 0, 0, 0, -u * x, -u * y, u], [0, 0, 0, x, y, 1, -v * x, -v * y, v]]) {
        for (let p = 0; p < 8; p += 1) {
          b[p] += row[p] * row[8];
          for (let q = 0; q < 8; q += 1) a[p][q] += row[p] * row[q];
        }
      }
    }
    const h = solveLinear(a, b);
    if (!h) return null;
    const s = tt[0][0];
    const inverseTo = [[1 / s, 0, -tt[0][2] / s], [0, 1 / s, -tt[1][2] / s], [0, 0, 1]];
    return multiply3(multiply3(inverseTo, [[h[0], h[1], h[2]], [h[3], h[4], h[5]], [h[6], h[7], 1]]), tf);
  }

  function triangleArea(a, b, c) {
    return Math.abs((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])) / 2;
  }

  // Points that pin down a homography. With exactly four, no three may lie on one line;
  // with more, some triangle must cover more than 0.5 square metres.
  function wellSpread(points) {
    const triples = [];
    for (let i = 0; i < points.length; i += 1)
      for (let j = i + 1; j < points.length; j += 1)
        for (let k = j + 1; k < points.length; k += 1) triples.push(triangleArea(points[i], points[j], points[k]));
    return points.length === 4 ? triples.every(area => area > 0.5) : triples.some(area => area > 0.5);
  }

  /** Floor points a person placed (not accepted proposals) on the frame most of them share. */
  function evidencePoints(state) {
    const byFrame = new Map();
    for (const [name, point] of Object.entries(state.keypoints)) {
      if (!FLOOR_NAMES.includes(name) || point.source === "proposed") continue;
      const frame = point.timeMs ?? null;
      if (!byFrame.has(frame)) byFrame.set(frame, []);
      byFrame.get(frame).push(name);
    }
    let best = { frame: null, names: [] };
    byFrame.forEach((names, frame) => {
      if (names.length > best.names.length) best = { frame, names };
    });
    return best;
  }

  /** The court-to-image homography from the person's floor points on one frame, or null. */
  function courtHomography(state) {
    const { frame, names } = evidencePoints(state);
    const court = names.map(name => KEYPOINT_POSITIONS[name].slice(0, 2));
    if (names.length < 4 || !wellSpread(court)) return null;
    const h = homography(court, names.map(name => [state.keypoints[name].x, state.keypoints[name].y]));
    if (!h) return null;
    // The side of the camera the clicked points are on; points on the other side are behind it.
    return { h, sign: Math.sign(transformPoint(h, court[0])[2]), frame };
  }

  /**
   * A court looks the same mirrored or turned around, so wrongly named corners still fit a
   * perfect-looking court with every name wrong. Seen from above (any phone above the floor),
   * the singles corners back0_sl -> back0_sr -> back1_sr -> back1_sl run clockwise in the image,
   * and the back0 baseline is the one nearest the camera, so it looks longer.
   */
  function courtProblem(state) {
    const fit = courtHomography(state);
    if (!fit) return null;
    const corners = ["back0_sl", "back0_sr", "back1_sr", "back1_sl"].map(name => transformPoint(fit.h, KEYPOINT_POSITIONS[name]));
    let twiceArea = 0;
    for (let i = 0; i < 4; i += 1) {
      const [a, b] = [corners[i], corners[(i + 1) % 4]];
      twiceArea += a[0] * b[1] - b[0] * a[1];
    }
    const nearLength = Math.hypot(corners[0][0] - corners[1][0], corners[0][1] - corners[1][1]);
    const farLength = Math.hypot(corners[3][0] - corners[2][0], corners[3][1] - corners[2][1]);
    if (nearLength < 0.85 * farLength) {
      return "These points have near and far swapped: back0 is the baseline nearest the camera (it looks longer), back1 the far one.";
    }
    if (twiceArea >= 0) {
      return "These points have left and right swapped: sl is the left singles sideline as seen from the camera, sr the right.";
    }
    return null;
  }

  /** Image position of a court point through the fitted homography; null if behind the camera. */
  function projectCourtPoint(fit, position) {
    const [x, y, w] = transformPoint(fit.h, position);
    return Math.sign(w) === fit.sign && Number.isFinite(x) && Number.isFinite(y) ? [x, y] : null;
  }

  /** Proposed pixel positions for every unplaced floor point that lands inside the frame. */
  function proposeCourtPoints(state) {
    const fit = courtHomography(state);
    if (!fit || courtProblem(state)) return {};
    const [width, height] = state.imageSize;
    const proposals = {};
    for (const name of FLOOR_NAMES) {
      if (state.keypoints[name]) continue;
      const pixel = projectCourtPoint(fit, KEYPOINT_POSITIONS[name]);
      if (pixel && pixel[0] >= 0 && pixel[1] >= 0 && pixel[0] < width && pixel[1] < height) {
        proposals[name] = { x: round2(pixel[0]), y: round2(pixel[1]) };
      }
    }
    return proposals;
  }

  /** Keep proposals as keypoints marked "proposed", on the frame the person's points share. */
  function acceptCourtProposals(state, proposals) {
    const { frame } = evidencePoints(state);
    const names = Object.keys(proposals);
    for (const name of names) setKeypoint(state, name, proposals[name].x, proposals[name].y, frame ?? undefined, "proposed");
    return names.length;
  }

  /** After a person moves one of their points, move the untouched proposals with it. */
  function rederiveProposed(state) {
    const fit = courtHomography(state);
    if (!fit || courtProblem(state)) return 0;
    let moved = 0;
    for (const [name, point] of Object.entries(state.keypoints)) {
      if (point.source !== "proposed") continue;
      const pixel = projectCourtPoint(fit, KEYPOINT_POSITIONS[name]);
      if (!pixel) continue;
      const [x, y] = [round2(pixel[0]), round2(pixel[1])];
      if (x !== point.x || y !== point.y) moved += 1;
      setKeypoint(state, name, x, y, point.timeMs, "proposed");
    }
    return moved;
  }

  function invert3(m) {
    const [[a, b, c], [d, e, f], [g, h, i]] = m;
    const det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
    return [
      [(e * i - f * h) / det, (c * h - b * i) / det, (b * f - c * e) / det],
      [(f * g - d * i) / det, (a * i - c * g) / det, (c * d - a * f) / det],
      [(d * h - e * g) / det, (b * g - a * h) / det, (a * e - b * d) / det],
    ];
  }

  /** Floor position (court metres) of an image pixel, through the fitted homography. */
  function imageToCourt(fit, pixel) {
    const [x, y] = transformPoint(invert3(fit.h), pixel);
    return [x, y];
  }

  // ---- Hits from audio ----

  const ONSET_FRAME_S = 0.0025;
  const ONSET_RISE = 0.5; // log10 of the energy ratio over the local noise floor: ~3x louder
  const ONSET_MIN_GAP_MS = 120;
  const ONSET_ATTACK_MS = 20; // a hit must also jump this much above the 20 ms just before it
  const ONSET_BLOCK_S = 0.5; // the noise floor is the median of +/- 2 such blocks around each frame
  const ONSET_FLOOR_MIN = -8; // log10 energy: digital silence must not make faint noise look like hits

  function median(values) {
    const sorted = Float64Array.from(values).sort();
    const middle = sorted.length >> 1;
    return sorted.length % 2 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
  }

  // Second-order filter coefficients (RBJ audio-EQ cookbook, Q = 1/sqrt(2)).
  function biquad(type, frequency, sampleRate) {
    const w0 = (2 * Math.PI * frequency) / sampleRate;
    const cos = Math.cos(w0);
    const alpha = Math.sin(w0) / (2 * Math.SQRT1_2);
    const b = type === "highpass" ? [(1 + cos) / 2, -(1 + cos), (1 + cos) / 2] : [(1 - cos) / 2, 1 - cos, (1 - cos) / 2];
    const a0 = 1 + alpha;
    return { b0: b[0] / a0, b1: b[1] / a0, b2: b[2] / a0, a1: (-2 * cos) / a0, a2: (1 - alpha) / a0, x1: 0, x2: 0, y1: 0, y2: 0 };
  }

  function runBiquad(f, x) {
    const y = f.b0 * x + f.b1 * f.x1 + f.b2 * f.x2 - f.a1 * f.y1 - f.a2 * f.y2;
    f.x2 = f.x1;
    f.x1 = x;
    f.y2 = f.y1;
    f.y1 = y;
    return y;
  }

  /**
   * Sharp, bright onsets (racket hits) in mono samples. Per 2.5 ms frame we take the energy in
   * the 2-9 kHz band where the racket "thwack" lives (4th-order high- and low-pass, filtered as
   * the samples stream past), so voices, footsteps and broadband hiss count for little. An
   * onset is a frame ~3x louder than both the running noise floor around it and the 20 ms just
   * before it: the sharp attack is what tells a racket hit from a shout or a reverb tail, so
   * sustained sounds trigger at most once while a hit inside them is still found. Strength is
   * how much louder (log10) the peak is, so quieter hits from a neighbouring court rank lower.
   */
  function detectOnsets(samples, sampleRate, options = {}) {
    const frame = Math.max(2, Math.round(sampleRate * ONSET_FRAME_S));
    const count = Math.floor(samples.length / frame);
    if (count < 8) return [];
    const top = Math.min(9000, 0.45 * sampleRate);
    const filters = [biquad("highpass", 2000, sampleRate), biquad("highpass", 2000, sampleRate), biquad("lowpass", top, sampleRate), biquad("lowpass", top, sampleRate)];
    const level = new Float64Array(count);
    for (let f = 0; f < count; f += 1) {
      let sum = 0;
      for (let i = f * frame; i < (f + 1) * frame; i += 1) {
        let y = samples[i];
        for (const filter of filters) y = runBiquad(filter, y);
        sum += y * y;
      }
      level[f] = Math.log10(sum / frame + 1e-12);
    }
    // A running noise floor follows crowd noise and quiet passages instead of one clip-wide value.
    const block = Math.max(1, Math.round((ONSET_BLOCK_S * sampleRate) / frame));
    const blocks = Math.ceil(count / block);
    const blockFloor = Array.from({ length: blocks }, (_, b) => median(level.subarray(b * block, Math.min(count, (b + 1) * block))));
    const floorAt = new Float64Array(blocks);
    for (let b = 0; b < blocks; b += 1) {
      floorAt[b] = Math.max(ONSET_FLOOR_MIN, median(blockFloor.slice(Math.max(0, b - 2), Math.min(blocks, b + 3))));
    }
    const floor = f => floorAt[Math.floor(f / block)];
    const rise = options.rise ?? ONSET_RISE;
    const gap = Math.max(1, Math.round((((options.minGapMs ?? ONSET_MIN_GAP_MS) / 1000) * sampleRate) / frame));
    const attack = Math.max(1, Math.round(((ONSET_ATTACK_MS / 1000) * sampleRate) / frame));
    const peakWindow = Math.max(1, Math.round((0.03 * sampleRate) / frame));
    const onsets = [];
    let f = 0;
    while (f < count) {
      let before = 0;
      for (let g = Math.max(0, f - attack); g < f; g += 1) before += level[g];
      const recent = f > 0 ? before / (f - Math.max(0, f - attack)) : floor(f);
      if (level[f] - floor(f) < rise || level[f] - recent < rise) {
        f += 1;
        continue;
      }
      // The hit can start late in the previous frame if that frame is already clearly louder.
      const start = f > 0 && level[f - 1] - floor(f - 1) > rise * 0.3 ? f - 1 : f;
      let peak = level[f];
      for (let g = f; g < Math.min(count, f + peakWindow); g += 1) peak = Math.max(peak, level[g]);
      onsets.push({ timeMs: Math.round(((start * frame) / sampleRate) * 10000) / 10, strength: round2(peak - floor(f)) });
      f += gap;
    }
    return onsets;
  }

  /** Audio onsets become pending suggestions, except ones a labelled hit already explains. */
  function setHitSuggestions(state, onsets) {
    state.hitSuggestions = onsets
      .map(onset => ({ timeMs: Math.round(onset.timeMs), strength: onset.strength, status: "pending" }))
      .filter(s => !state.contacts.some(c => s.timeMs >= c.timeMs - MERGE_WINDOW_MS && s.timeMs <= c.timeMs + 80));
    return state.hitSuggestions.length;
  }

  /** Where to put the playhead for a suggestion: the sound arrives after the hit. */
  function suggestionSeekMs(suggestion) {
    return Math.max(0, suggestion.timeMs - SOUND_LEAD_MS);
  }

  function nextPendingSuggestion(state, afterIndex) {
    return state.hitSuggestions.findIndex((s, i) => i > afterIndex && s.status === "pending");
  }

  function acceptSuggestion(state, index, contactTimeMs, name) {
    const suggestion = state.hitSuggestions[index];
    if (!suggestion) throw new Error(`No suggestion at index ${index}`);
    if (Math.abs(contactTimeMs - suggestion.timeMs) > SUGGESTION_WINDOW_MS) {
      throw new Error(`That frame is far from the suggested hit at ${(suggestion.timeMs / 1000).toFixed(2)} s; press N to go back to it.`);
    }
    const contact = addContact(state, contactTimeMs, name, "sound");
    state.contacts[contact].source = "sound";
    if (name) setName(state, contact, name);
    state.hitSuggestions[index].status = "accepted";
    return contact;
  }

  function dismissSuggestion(state, index) {
    if (!state.hitSuggestions[index]) throw new Error(`No suggestion at index ${index}`);
    state.hitSuggestions[index].status = "dismissed";
  }

  // ---- Rallies ----

  /** Hits more than RALLY_GAP_MS apart start a new rally (serve toss before, landing after). */
  function suggestRallies(contacts, gapMs = RALLY_GAP_MS) {
    const times = contacts.map(contact => contact.timeMs).sort((a, b) => a - b);
    const groups = [];
    for (const time of times) {
      const group = groups[groups.length - 1];
      if (group && time - group[group.length - 1] <= gapMs) group.push(time);
      else groups.push([time]);
    }
    return groups.map(group => ({ startMs: Math.max(0, group[0] - 600), endMs: group[group.length - 1] + 1500 }));
  }

  /** Suggested rallies stay unconfirmed (and out of the export) until how each ended is set. */
  function applyRallySuggestions(state, durationMs) {
    let added = 0;
    for (const suggestion of suggestRallies(state.contacts)) {
      const endMs = durationMs ? Math.min(suggestion.endMs, Math.round(durationMs)) : suggestion.endMs;
      const overlaps = state.rallies.some(rally => suggestion.startMs < (rally.endMs ?? Infinity) && rally.startMs < endMs);
      if (overlaps || endMs <= suggestion.startMs) continue;
      state.rallies.push({ ...newRally(suggestion.startMs, endMs), confirmed: false });
      added += 1;
    }
    state.rallies.sort((a, b) => a.startMs - b.startMs);
    return added;
  }

  function setRallyBounds(state, index, startMs, endMs) {
    const rally = state.rallies[index];
    if (!rally) throw new Error(`No rally at index ${index}`);
    const start = Math.round(finite(startMs, "Rally start"));
    const end = Math.round(finite(endMs, "Rally end"));
    if (end <= start) throw new Error("A rally must end after it starts.");
    rally.startMs = start;
    rally.endMs = end;
  }

  /** The rally containing a time, else the latest rally that started before it, else -1. */
  function rallyIndexAt(state, timeMs) {
    let latest = -1;
    for (let i = 0; i < state.rallies.length; i += 1) {
      const rally = state.rallies[i];
      if (rally.startMs <= timeMs && timeMs <= (rally.endMs ?? Infinity)) return i;
      if (rally.startMs <= timeMs && (latest < 0 || rally.startMs > state.rallies[latest].startMs)) latest = i;
    }
    return latest;
  }

  // ---- Body poses: the selected player's 17 COCO joints at each hit frame ----

  function setSelectedPlayer(state, player) {
    if (!PLAYERS.includes(player)) throw new Error(`Unknown player: ${player}`);
    if (Object.values(state.poses).some(pose => pose.player !== player)) {
      throw new Error("Delete the other player's poses before switching player: a clip labels one player.");
    }
    state.selectedPlayer = player;
  }

  /** A detected pose belongs to one frame; confirming it on any other frame would mislabel it. */
  function canConfirmPose(pose, frameMs) {
    return Boolean(pose && pose.keypoints && pose.timeMs === frameMs);
  }

  /** Right-click cycle: visible -> hidden (placed but not seen) -> not labelled -> visible. */
  function nextVisibility(visibility) {
    return visibility === 2 ? 1 : visibility === 1 ? 0 : 2;
  }

  function setPose(state, timeMs, player, keypoints) {
    if (!PLAYERS.includes(player)) throw new Error(`Unknown player: ${player}`);
    if (!Array.isArray(keypoints) || keypoints.length !== COCO_JOINTS.length) {
      throw new Error(`A pose needs all ${COCO_JOINTS.length} COCO joints`);
    }
    const joints = keypoints.map(([x, y, v], i) => {
      if (![0, 1, 2].includes(v)) throw new Error(`Joint ${COCO_JOINTS[i]} visibility must be 0, 1 or 2`);
      return [round2(finite(x, "Joint x")), round2(finite(y, "Joint y")), v];
    });
    state.poses[String(Math.round(finite(timeMs, "Pose time")))] = { player, keypoints: joints };
  }

  function removePose(state, timeMs) {
    delete state.poses[String(Math.round(timeMs))];
  }

  /** Frames (ms) to click the shuttle on: fixed offsets around every labelled hit, inside the clip. */
  function shuttleTargets(state, durationMs) {
    const times = new Set();
    for (const contact of state.contacts) {
      for (const offset of SHUTTLE_OFFSETS_MS) {
        const time = frameTimeMs(frameIndexAt((contact.timeMs + offset) / 1000, state.fps), state.fps);
        if (contact.timeMs + offset >= 0 && time < durationMs) times.add(time);
      }
    }
    return [...times].sort((a, b) => a - b);
  }

  function setShuttle(state, timeMs, x, y) {
    state.shuttle[String(Math.round(finite(timeMs, "Shuttle time")))] = { x: round2(finite(x, "Shuttle x")), y: round2(finite(y, "Shuttle y")) };
  }

  /** The shuttle cannot be seen on this frame: hidden, out of the picture, or not in play. */
  function setShuttleHidden(state, timeMs) {
    state.shuttle[String(Math.round(finite(timeMs, "Shuttle time")))] = { visible: false };
  }

  function removeShuttle(state, timeMs) {
    delete state.shuttle[String(Math.round(timeMs))];
  }

  /** Hit times that still need the selected player's pose. */
  function poseTargets(state) {
    return state.contacts.map(contact => contact.timeMs).filter(time => !state.poses[String(time)]);
  }

  /**
   * Pose-model output ({keypoints: [{x, y, score}], score}) as candidates with [x, y, visibility]
   * joints. Low-confidence joints are model guesses, not labels: they start unlabelled (0) and
   * become labels only when a person drags them. Joints are kept inside the frame.
   */
  function candidatesFromDetections(detections, minJointScore = 0.3, imageSize = null) {
    const clamp = (value, size) => (size ? Math.min(Math.max(value, 0), size - 0.01) : value);
    return detections
      .filter(detection => Array.isArray(detection.keypoints) && detection.keypoints.length === COCO_JOINTS.length)
      .map(detection => {
        const keypoints = detection.keypoints.map(joint => [
          round2(clamp(joint.x, imageSize && imageSize[0])),
          round2(clamp(joint.y, imageSize && imageSize[1])),
          (joint.score ?? 0) >= minJointScore ? 2 : 0,
        ]);
        return { keypoints, score: detection.score ?? 0, bottom: Math.max(...keypoints.map(joint => joint[1])) };
      });
  }

  function centre(keypoints) {
    const sum = keypoints.reduce((acc, joint) => [acc[0] + joint[0], acc[1] + joint[1]], [0, 0]);
    return [sum[0] / keypoints.length, sum[1] / keypoints.length];
  }

  /** Where a candidate stands: the midpoint of their ankles, else their lowest joint. */
  function feetOf(candidate) {
    const ankles = [candidate.keypoints[15], candidate.keypoints[16]].filter(joint => joint[2] > 0);
    if (ankles.length) return [ankles.reduce((s, j) => s + j[0], 0) / ankles.length, ankles.reduce((s, j) => s + j[1], 0) / ankles.length];
    const lowest = candidate.keypoints.reduce((a, b) => (b[1] > a[1] ? b : a));
    return [lowest[0], lowest[1]];
  }

  /**
   * The candidate that is the selected player. With a court fit, only people standing on that
   * player's half are considered (when anyone is). Among those: the one nearest their last
   * confirmed pose, or the lowest in the frame for the near player and the highest for the far one.
   */
  function pickPlayer(candidates, player, previousKeypoints, fit) {
    if (!candidates.length) return -1;
    if (fit) {
      const onSide = candidates
        .map((candidate, index) => ({ candidate, index }))
        .filter(({ candidate }) => {
          const [, y] = imageToCourt(fit, feetOf(candidate));
          return player === "near" ? y < NET_Y_M : y > NET_Y_M;
        });
      if (onSide.length && onSide.length < candidates.length) {
        const pick = pickPlayer(onSide.map(item => item.candidate), player, previousKeypoints, null);
        return onSide[pick].index;
      }
    }
    let best = 0;
    if (previousKeypoints) {
      const target = centre(previousKeypoints);
      const distance = candidate => {
        const c = centre(candidate.keypoints);
        return Math.hypot(c[0] - target[0], c[1] - target[1]);
      };
      candidates.forEach((candidate, i) => {
        if (distance(candidate) < distance(candidates[best])) best = i;
      });
      return best;
    }
    candidates.forEach((candidate, i) => {
      const better = player === "near" ? candidate.bottom > candidates[best].bottom : candidate.bottom < candidates[best].bottom;
      if (better) best = i;
    });
    return best;
  }

  /** The selected player's most recent confirmed pose before a time, or null. */
  function previousPose(state, timeMs) {
    let found = null;
    let foundTime = -Infinity;
    for (const [time, pose] of Object.entries(state.poses)) {
      const t = Number(time);
      if (t < timeMs && t > foundTime && pose.player === state.selectedPlayer) {
        found = pose.keypoints;
        foundTime = t;
      }
    }
    return found;
  }

  function buildGolden(state) {
    const warnings = [];
    const rallies = [];
    let unchecked = 0;
    for (const rally of state.rallies) {
      if (rally.endMs === null) {
        warnings.push(`Rally starting at ${rally.startMs} ms has no end and was left out of the export.`);
        continue;
      }
      if (rally.confirmed === false) {
        unchecked += 1;
        continue;
      }
      rallies.push({
        startMs: rally.startMs,
        endMs: rally.endMs,
        winner: rally.winner,
        end: rally.end ? { timeMs: rally.end.timeMs, how: rally.end.how } : null,
        reason: rally.reason,
        turn: rally.turn,
        notes: rally.notes,
      });
    }
    if (unchecked > 0) warnings.push(`${unchecked} suggested rally(s) not checked yet: say how each ended to confirm it.`);
    const unnamed = state.contacts.filter(contact => !contact.name.trim()).length;
    if (unnamed > 0) warnings.push(`${unnamed} hit(s) have no name.`);
    const missingPoses = state.selectedPlayer ? poseTargets(state).length : 0;
    if (missingPoses > 0) warnings.push(`${missingPoses} hit frame(s) still need a body pose.`);
    const doc = {
      schemaVersion: 2,
      clipId: state.clipId,
      sourceFps: state.fps,
      imageSize: [state.imageSize[0], state.imageSize[1]],
      courtKeypoints: Object.entries(state.keypoints).map(([name, point]) => {
        const item = { name, x: point.x, y: point.y };
        if (point.timeMs !== undefined) item.timeMs = point.timeMs;
        if (point.source !== undefined) item.source = point.source;
        return item;
      }),
      contacts: state.contacts.map(contact => ({ timeMs: contact.timeMs })),
      shots: state.contacts.map(contact => ({
        timeMs: contact.timeMs,
        hitter: contact.hitter,
        name: contact.name,
        marks: { cross: contact.marks.cross, backhand: contact.marks.backhand, jump: contact.marks.jump },
        source: contact.source,
        landing: null,
      })),
      rallies,
    };
    if (state.selectedPlayer) doc.selectedPlayer = state.selectedPlayer;
    const contactTimes = new Set(state.contacts.map(contact => contact.timeMs));
    const allPoses = Object.entries(state.poses).map(([time, pose]) => ({ timeMs: Number(time), player: pose.player, keypoints: pose.keypoints }));
    const orphans = allPoses.filter(pose => !contactTimes.has(pose.timeMs)).length;
    if (orphans > 0) warnings.push(`${orphans} pose(s) are not on a hit and were left out of the export.`);
    const poses = allPoses.filter(pose => contactTimes.has(pose.timeMs)).sort((a, b) => a.timeMs - b.timeMs);
    if (poses.length) doc.poses = poses;
    const shuttle = Object.entries(state.shuttle || {})
      .map(([time, point]) => (point.visible === false ? { timeMs: Number(time), visible: false } : { timeMs: Number(time), x: point.x, y: point.y }))
      .sort((a, b) => a.timeMs - b.timeMs);
    if (shuttle.length) doc.shuttlePoints = shuttle;
    return { doc, warnings };
  }

  function stateFromGolden(doc) {
    if ("checked" in doc) {
      throw new Error(`This is a checked file, made after seeing the analysis. Load the blind labels, ${doc.clipId}.labels.json, instead.`);
    }
    const state = emptyState(doc.clipId, doc.sourceFps, doc.imageSize);
    for (const item of doc.courtKeypoints || []) {
      const point = { x: item.x, y: item.y };
      if (item.timeMs !== undefined) point.timeMs = item.timeMs;
      if (item.source !== undefined) point.source = item.source;
      state.keypoints[item.name] = point;
    }
    // Version 1 files name each hit by one label and say nothing of hitters: they alternate from
    // the server. In version 2 the first hit's hitter is the server and any hitter that breaks the
    // alternation was set by hand.
    const version2 = doc.schemaVersion === 2;
    const shotAt = new Map((doc.shots || []).map(shot => [shot.timeMs, shot]));
    for (const contact of doc.contacts || []) {
      const shot = shotAt.get(contact.timeMs) || {};
      state.contacts.push(version2
        ? { timeMs: contact.timeMs, hitter: shot.hitter, hitterSet: false, name: shot.name, marks: { ...noMarks(), ...shot.marks }, source: shot.source }
        : { timeMs: contact.timeMs, hitter: null, hitterSet: false, name: !shot.label || shot.label === "other" ? "" : shot.label, marks: noMarks(), source: "added" });
    }
    state.contacts.sort((a, b) => a.timeMs - b.timeMs);
    if (version2) {
      state.contacts.forEach((contact, i) => {
        if (i === 0) state.server = contact.hitter;
        else contact.hitterSet = contact.hitter !== otherPlayer(state.contacts[i - 1].hitter);
      });
    }
    for (const rally of doc.rallies || []) {
      state.rallies.push({
        ...newRally(rally.startMs, rally.endMs),
        winner: rally.winner,
        end: rally.end ? { timeMs: rally.end.timeMs, how: rally.end.how ?? null } : null,
        reason: rally.reason ?? null,
        turn: rally.turn ?? null,
        notes: rally.notes ?? "",
      });
    }
    settle(state);
    state.selectedPlayer = doc.selectedPlayer || null;
    for (const pose of doc.poses || []) state.poses[String(pose.timeMs)] = { player: pose.player, keypoints: pose.keypoints };
    for (const point of doc.shuttlePoints || []) {
      state.shuttle[String(point.timeMs)] = point.visible === false ? { visible: false } : { x: point.x, y: point.y };
    }
    return state;
  }

  // ---- Loading files safely ----

  const isNumber = value => typeof value === "number" && Number.isFinite(value);

  /** The checks of worker/evaluation/golden.py validate_golden, for files loaded in the browser. */
  function validateGolden(doc) {
    if (!doc || typeof doc !== "object" || Array.isArray(doc)) return ["document must be a JSON object"];
    const errors = [];
    const version = doc.schemaVersion;
    if (!SCHEMA_VERSIONS.includes(version)) errors.push("schemaVersion must be one of 1, 2");
    if (typeof doc.clipId !== "string" || !doc.clipId.trim()) errors.push("clipId must be a non-empty string");
    if (!isNumber(doc.sourceFps) || doc.sourceFps <= 0) errors.push("sourceFps must be a positive number");
    const size = doc.imageSize;
    const sizeOk = Array.isArray(size) && size.length === 2 && size.every(side => Number.isInteger(side) && side > 0);
    if (!sizeOk) errors.push("imageSize must be [width, height] positive integers");
    const inside = (x, y) => !sizeOk || (x >= 0 && x < size[0] && y >= 0 && y < size[1]);
    const points = doc.courtKeypoints === undefined ? [] : doc.courtKeypoints;
    if (!Array.isArray(points)) errors.push("courtKeypoints must be a list");
    (Array.isArray(points) ? points : []).forEach((item, i) => {
      const where = `courtKeypoints[${i}]`;
      if (!item || typeof item !== "object" || !KEYPOINT_NAMES.includes(item.name)) errors.push(`${where}: keypoint name must be one of the court model names`);
      else if (!isNumber(item.x) || !isNumber(item.y)) errors.push(`${where}: x and y must be numbers`);
      else if (!inside(item.x, item.y)) errors.push(`${where}: pixel is outside the image`);
      if (item && typeof item === "object" && "timeMs" in item && (!isNumber(item.timeMs) || item.timeMs < 0)) errors.push(`${where}: timeMs must be a non-negative number`);
      if (item && typeof item === "object" && "source" in item && !KEYPOINT_SOURCES.includes(item.source)) errors.push(`${where}: source must be clicked, adjusted or proposed`);
    });
    for (const key of ["contacts", "shots"]) if (!Array.isArray(doc[key])) errors.push(`${key} must be a list`);
    const contacts = Array.isArray(doc.contacts) ? doc.contacts : [];
    contacts.forEach((item, i) => {
      if (!item || !isNumber(item.timeMs) || item.timeMs < 0) errors.push(`contacts[${i}]: timeMs must be a non-negative number`);
    });
    const shots = Array.isArray(doc.shots) ? doc.shots : [];
    shots.forEach((item, i) => {
      if (!item || !isNumber(item.timeMs) || item.timeMs < 0) { errors.push(`shots[${i}]: timeMs must be a non-negative number`); return; }
      if (version === 2) errors.push(...hitErrors(`shots[${i}]`, item));
      else if (!SHOT_LABELS.includes(item.label)) errors.push(`shots[${i}]: unknown label`);
      const landing = item.landing;
      if (landing !== null && landing !== undefined) {
        const ok = typeof landing === "object" && isNumber(landing.x) && isNumber(landing.y) &&
          landing.x >= -DOUBLES_MARGIN_M - 1 && landing.x <= SINGLES_WIDTH_M + DOUBLES_MARGIN_M + 1 && landing.y >= -1 && landing.y <= COURT_LENGTH_M + 1;
        if (!ok) errors.push(`shots[${i}]: landing must be null or court metres near the court`);
      }
    });
    const rallies = doc.rallies === undefined ? [] : doc.rallies;
    (Array.isArray(rallies) ? rallies : []).forEach((item, i) => {
      if (!item || !isNumber(item.startMs) || !isNumber(item.endMs)) { errors.push(`rallies[${i}]: startMs and endMs must be numbers`); return; }
      if (item.startMs >= item.endMs) errors.push(`rallies[${i}]: startMs must be before endMs`);
      if (!WINNERS.includes(item.winner)) errors.push(`rallies[${i}]: unknown winner`);
      else if (version === 2) errors.push(...rallyErrors(`rallies[${i}]`, item, shots));
    });
    if ("selectedPlayer" in doc && !PLAYERS.includes(doc.selectedPlayer)) errors.push("selectedPlayer must be near or far when present");
    const contactTimes = new Set(contacts.filter(c => c && isNumber(c.timeMs)).map(c => c.timeMs));
    const seen = new Set();
    (Array.isArray(doc.poses) ? doc.poses : []).forEach((item, i) => {
      const where = `poses[${i}]`;
      if (!item || typeof item !== "object" || !isNumber(item.timeMs) || item.timeMs < 0) { errors.push(`${where}: timeMs must be a non-negative number`); return; }
      if (!PLAYERS.includes(item.player)) errors.push(`${where}: player must be near or far`);
      if (!Array.isArray(item.keypoints) || item.keypoints.length !== COCO_JOINTS.length) errors.push(`${where}: keypoints must list the 17 COCO joints`);
      else item.keypoints.forEach((joint, j) => {
        const ok = Array.isArray(joint) && joint.length === 3 && joint.every(isNumber) && [0, 1, 2].includes(joint[2]);
        if (!ok) errors.push(`${where}.${COCO_JOINTS[j]}: must be [x, y, visibility 0|1|2]`);
        else if (joint[2] > 0 && !inside(joint[0], joint[1])) errors.push(`${where}.${COCO_JOINTS[j]}: labelled joint is outside the image`);
      });
      if (!contactTimes.has(item.timeMs)) errors.push(`${where}: timeMs must be the time of a labelled contact`);
      if (seen.has(item.timeMs)) errors.push(`${where}: duplicate pose`);
      seen.add(item.timeMs);
      if (PLAYERS.includes(doc.selectedPlayer) && PLAYERS.includes(item.player) && item.player !== doc.selectedPlayer) errors.push(`${where}: player must be the selectedPlayer`);
    });
    const shuttle = doc.shuttlePoints === undefined ? [] : doc.shuttlePoints;
    if (!Array.isArray(shuttle)) errors.push("shuttlePoints must be a list");
    const shuttleTimes = new Set();
    (Array.isArray(shuttle) ? shuttle : []).forEach((item, i) => {
      const where = `shuttlePoints[${i}]`;
      if (!item || typeof item !== "object" || !isNumber(item.timeMs) || item.timeMs < 0) { errors.push(`${where}: timeMs must be a non-negative number`); return; }
      if ("visible" in item && item.visible !== false) errors.push(`${where}: visible, when given, must be false`);
      else if (item.visible === false) { if ("x" in item || "y" in item) errors.push(`${where}: a shuttle not seen has no x and y`); }
      else if (!isNumber(item.x) || !isNumber(item.y)) errors.push(`${where}: x and y must be numbers`);
      else if (!inside(item.x, item.y)) errors.push(`${where}: shuttle is outside the image`);
      if (shuttleTimes.has(item.timeMs)) errors.push(`${where}: duplicate frame`);
      shuttleTimes.add(item.timeMs);
    });
    if (version === 2) {
      const times = items => items.filter(item => item && isNumber(item.timeMs)).map(item => item.timeMs).sort((a, b) => a - b).join();
      if (times(shots) !== times(contacts)) errors.push("shots and contacts must hold the same hit times, one shot per contact");
      if ("checked" in doc) errors.push(...checkedErrors(doc.checked));
    }
    return errors;
  }

  const isObject = value => Boolean(value) && typeof value === "object" && !Array.isArray(value);

  function hitErrors(where, item) {
    const errors = [];
    if (typeof item.name !== "string") errors.push(`${where}: name must be a string (empty when not named)`);
    if (!PLAYERS.includes(item.hitter)) errors.push(`${where}: hitter must be near or far`);
    const marks = item.marks;
    const marksOk = isObject(marks) && Object.keys(marks).sort().join() === [...MARKS].sort().join() &&
      Object.values(marks).every(value => value === null || typeof value === "boolean");
    if (!marksOk) errors.push(`${where}: marks must give cross, backhand and jump, each true, false or null`);
    if (!SOURCES.includes(item.source)) errors.push(`${where}: source must be sound, added or hittimes`);
    return errors;
  }

  function rallyErrors(where, rally, shots) {
    const errors = [];
    const hitterAt = new Map(shots.filter(shot => shot && isNumber(shot.timeMs)).map(shot => [shot.timeMs, shot.hitter]));
    let end = rally.end ?? null;
    let how = null;
    if (end !== null) {
      if (!isObject(end) || !hitterAt.has(end.timeMs)) {
        errors.push(`${where}: end must be null or name a labelled hit by its timeMs`);
        end = null;
      } else if (end.how != null && !HOWS.includes(end.how)) {
        errors.push(`${where}: end how must be in, out, net or null (not seen)`);
      } else {
        how = end.how ?? null;
      }
    }
    if (!reasonFits(rally.reason ?? null, how)) errors.push(`${where}: reason does not fit how the rally ended`);
    if (end !== null && PLAYERS.includes(hitterAt.get(end.timeMs))) {
      const expected = winnerOf(hitterAt.get(end.timeMs), how);
      if (rally.winner !== expected) errors.push(`${where}: winner must be ${expected}, from the end`);
    }
    const turn = rally.turn ?? null;
    if (turn !== null && turn !== "none" && !hitterAt.has(turn)) errors.push(`${where}: turn must be null (not said), none or a labelled hit's timeMs`);
    if ("notes" in rally && typeof rally.notes !== "string") errors.push(`${where}: notes must be a string`);
    return errors;
  }

  function checkedErrors(checked) {
    if (!isObject(checked)) return ["checked must be an object"];
    const errors = [];
    const analysis = isObject(checked.analysis) ? checked.analysis : {};
    if (typeof analysis.file !== "string" || !analysis.file) errors.push("checked.analysis.file must name the analysis file");
    if (typeof analysis.sha256 !== "string" || !/^[0-9a-f]{64}$/.test(analysis.sha256)) errors.push("checked.analysis.sha256 must be 64 lowercase hex digits");
    for (const key of ["listed", "changes"]) {
      const items = checked[key];
      if (!Array.isArray(items)) {
        errors.push(`checked.${key} must be a list`);
        continue;
      }
      items.forEach((item, i) => {
        const where = `checked.${key}[${i}]`;
        if (!isObject(item)) return errors.push(`${where} must be an object`);
        if (!FIELDS.includes(item.field)) errors.push(`${where}: field must be one of ${FIELDS.join(", ")}`);
        if (item.timeMs != null && !isNumber(item.timeMs)) errors.push(`${where}: timeMs must be a number or null`);
        if (key === "listed" && !OUTCOMES.includes(item.outcome)) errors.push(`${where}: outcome must be kept, changed or cantTell`);
      });
    }
    return errors;
  }

  function escapeHtml(text) {
    return String(text).replace(/[&<>"']/g, ch => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[ch]);
  }

  /** An autosave belongs to one video file: same name, size, date, dimensions and length. */
  function autosaveMatches(saved, fingerprint) {
    const stored = saved && saved.fingerprint;
    if (!stored || !fingerprint) return false;
    return ["name", "size", "lastModified", "width", "height"].every(key => stored[key] === fingerprint[key]) &&
      Math.abs((stored.durationS ?? -1) - fingerprint.durationS) < 0.05;
  }

  // Video time <-> frames. A time anywhere within ~a quarter frame of a frame start or its
  // centre maps to that frame, which tolerates timestamp jitter in phone footage.
  function frameIndexAt(seconds, fps) {
    return Math.max(0, Math.floor(seconds * fps + 0.25));
  }

  function frameTimeMs(index, fps) {
    return Math.round((index * 1000) / fps);
  }

  function frameCentreSeconds(index, fps) {
    return (index + 0.5) / fps;
  }

  function stepSeconds(currentSeconds, frames, fps, durationSeconds) {
    const last = Math.max(0, Math.ceil(durationSeconds * fps) - 1);
    const index = Math.min(last, Math.max(0, frameIndexAt(currentSeconds, fps) + frames));
    return frameCentreSeconds(index, fps);
  }

  function fpsFromMediaTimes(times) {
    const deltas = [];
    for (let i = 1; i < times.length; i += 1) {
      const delta = times[i] - times[i - 1];
      if (delta > 0) deltas.push(delta);
    }
    if (deltas.length < 2) return null;
    deltas.sort((a, b) => a - b);
    return Math.round(1000 / deltas[Math.floor(deltas.length / 2)]) / 1000;
  }

  return {
    SHOT_LABELS,
    KEYPOINT_NAMES,
    KEYPOINT_POSITIONS,
    FLOOR_NAMES,
    COURT_LINES,
    COCO_JOINTS,
    SKELETON,
    PLAYERS,
    SOURCES,
    MARKS,
    HOWS,
    REASONS,
    FIELDS,
    OUTCOMES,
    MATCH_TOLERANCE_MS,
    SOUND_LEAD_MS,
    emptyState,
    normalizeState,
    logChange,
    labelsFor,
    addContact,
    setServer,
    setHitter,
    setName,
    cycleMark,
    removeContact,
    nearestContactIndex,
    startRally,
    endRally,
    setRallyEnd,
    setReason,
    setTurn,
    setNotes,
    setKeypoint,
    removeKeypoint,
    courtHomography,
    courtProblem,
    projectCourtPoint,
    imageToCourt,
    proposeCourtPoints,
    acceptCourtProposals,
    moveKeypoint,
    rederiveProposed,
    detectOnsets,
    setHitSuggestions,
    suggestionSeekMs,
    nextPendingSuggestion,
    acceptSuggestion,
    dismissSuggestion,
    suggestRallies,
    applyRallySuggestions,
    setRallyBounds,
    rallyIndexAt,
    setSelectedPlayer,
    canConfirmPose,
    nextVisibility,
    setPose,
    removePose,
    poseTargets,
    SHUTTLE_OFFSETS_MS,
    shuttleTargets,
    setShuttle,
    setShuttleHidden,
    removeShuttle,
    candidatesFromDetections,
    pickPlayer,
    previousPose,
    buildGolden,
    stateFromGolden,
    validateGolden,
    escapeHtml,
    autosaveMatches,
    frameIndexAt,
    frameTimeMs,
    frameCentreSeconds,
    stepSeconds,
    fpsFromMediaTimes,
  };
});
