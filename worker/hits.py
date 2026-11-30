# worker/hits.py
"""Racket hits as the boundaries between physically possible flights.

A shuttle between two hits can only fly one way: under gravity and drag (geometry.flight_fit).
So the detections of a rally are cut into pieces at every place a hit might be (each sound and
each break in the track), and each piece is fitted as one flight in 3D through the per-frame
cameras. Then neighbouring pieces are merged, weakest boundary first, while one flight explains
the pair nearly as well as two: what a split explains is measured in units of the detector's
noise, and a boundary a sound backs needs less of it. What survives are hits. A neighbouring
court's sound mid-flight merges away; a far-court smash that barely bends on screen is an
impossible single flight, so it stays.

A hit is timed where its two fitted flights are at the same place in the image (their drag counts,
their poorly seen depth does not), or, with sound, when it was heard less the sound's travel from
the fitted contact point to the phone and the phone's audio/video offset, which the clip's hits
agree on. A flight that appears after a pause, from below the service law's height, is a serve.
A flight whose incoming flight went unseen is a hit only if a sound times it, traced back to then
it was where a racket can be, and the flight before the gap does not explain it: a shuttle coming
back into view mid-flight is not a hit, whatever is heard.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Sequence

import numpy as np

from geometry.camera import Camera
from geometry.flight_fit import FlightFit, _Views, fit_flight

SPEED_OF_SOUND_M_S = 343.0
ONSET_GAP_MS = 40.0  # onsets for hit finding: a neighbouring court's sound must not hide a hit 40-120 ms later
HEARD_AFTER_HIT_MS = 90.0  # a hit is heard up to this long after it happens (travel plus A/V offset)
HEARD_BEFORE_FLIGHT_MS = (-120.0, 150.0)  # a serve's flight is first seen this long after the sound
LINK_GAP_FRAMES = 3  # missed frames allowed inside a tracklet
LINK_MIN_PX = 25.0  # a detection this far from the tracklet's prediction starts a new tracklet
START_SPEED_RAD_S = 8.0  # how fast a tracklet's second detection may move away from its first (a 40 m/s serve 5 m away)
STILL_PX = 10.0  # a tracklet that moves less than this is a still object, not the shuttle
HARD_GAP_MS = 500.0  # longer without the shuttle: no flight bridges it
MIN_PIECE = 6  # detections a piece needs to be fitted as a flight
SOUND_SPLIT_GAIN = 40.0  # noise units a sound-backed boundary must explain to be a hit
FLIGHT_SPLIT_GAIN = 150.0  # and a boundary with no sound
CARRIES_ON = 0.5  # flights whose image velocities differ by less than this share of the faster are one (Clips 6-10: hits differ by 0.78 and up, splits by 0.26 and below)
OUTLIER_SIGMAS = 6.0  # a detection's misfit is capped here when costing a fit
SCRAP_EXPLAINED_SIGMAS = 3.0  # a scrap's sightings within this of a neighbouring flight are that flight's
MAX_CONTACT_HEIGHT_M = 3.5
CONTACT_BOX = ((-1.5, 6.7), (-2.0, 15.4))  # where a racket can meet the shuttle (x, y)
MIN_OFFSET_HITS = 2  # sound-backed hits that must agree to measure the clip's audio/video offset
OFFSET_AGREEMENT_MS = 10.0  # how closely they must agree
SLIDE = 4  # a surviving boundary is tried this many detections either way, again while it keeps moving
MAX_SLIDE = 12  # in all
IMAGE_TURN_GAIN = 25.0  # noise units two image curves must explain over one to propose a hit there
IMAGE_SIDE = 5  # detections each side of a split when proposing image bends
IMAGE_WINDOW_MS = 160.0  # path either side of a hit used to time it in the image
IMAGE_SPLIT_SEARCH = 3  # detections either way the image split may move from the flights' boundary
IMAGE_MEET_PX = 5.0  # in detector noise: image curves that come no closer than this do not meet
SOUND_AGREEMENT_MS = 20.0  # a flights time further than this from the sound's says the flights are wrong
SOUND_SEARCH_MS = 120.0  # a boundary's sound, less its travel, lies this close to the sightings either side
SOUND_RESPLIT_COST = 25.0  # noise units the flights may lose when the boundary moves to the sound's time
SOUND_NEAR_FRAMES = 2.5  # a sound this close to the flights' time times the hit even if they fit worse there
SERVE_MAX_HEIGHT_M = 1.6  # the service law's 1.15 m at contact, plus what a serve rises before it is seen
MAX_FLIGHT_MS = 2500.0  # no shot stays up longer: a flight out of view this long has landed
MIN_HIT_INTERVAL_MS = 150.0  # no two hits come closer, even in the fastest exchanges
SEGMENT_GAP_MS = 3000.0  # nothing seen for this long: what follows is read on its own
SEGMENT_MARGIN_MS = 500.0
OFFSET_RERUN_MS = 15.0  # an audio offset larger than this is taken off the sounds and the clip read again
UNMEASURED_SOUND_MS = 60.0  # with no offset measured, a sound further than this from the flights' time is not the hit's
NOISE_WINDOW = 7  # detections in a stretch of path the detector's noise is measured on
DEFAULT_NOISE_PX = 2.0
SERVE_QUIET_MS = 1500.0  # without sound, a serve needs this long with no shuttle before it


@dataclass
class Piece:
    """Detections fitted as one flight; `start_ms` is where the flight may begin (a boundary)."""

    indices: list[int]
    start_ms: float
    fit: FlightFit | None = None
    cost: float = np.inf  # capped squared misfit, in noise units


@dataclass(frozen=True)
class Hit:
    time_ms: float  # when the racket met the shuttle
    heard_ms: float | None  # when it was heard, if a sound went with it
    met_ms: float  # when the two fitted flights meet (or a serve's flight is first seen)
    evidence: str  # "[sound and ]flights" | "[sound and ]serve" | "sound and outgoing flight" (the incoming one unseen)
    position: tuple[float, float, float] | None  # the contact point in court metres
    frame: int  # the first detection after the hit
    gain: float  # what the split explains, in noise units (inf for serves)


@dataclass
class RallyAnalysis:
    hits: list[Hit]
    flights: list[Piece]
    noise_px: float
    audio_offset_ms: float | None = None  # how late the audio runs behind the video, once sound travel is taken off
    rejected_sounds: list[float] = field(default_factory=list)


def link_tracklets(track: Sequence[tuple[float, float] | None], times_ms: Sequence[float], focal_px: float = 1000.0) -> list[list[int]]:
    """Runs of detections that continue one another (each within reach of where the previous
    two said it would be; a second detection within reach of the fastest a shuttle starts off).
    Still objects and lone detections are dropped."""
    tracklets: list[list[int]] = []
    current: list[int] = []
    for index, point in enumerate(track):
        if point is None:
            continue
        if current and index - current[-1] - 1 <= LINK_GAP_FRAMES:
            last = np.asarray(track[current[-1]])
            elapsed = times_ms[index] - times_ms[current[-1]]
            start_reach = max(3 * LINK_MIN_PX, focal_px * START_SPEED_RAD_S * elapsed / 1000.0)
            spacing = times_ms[current[-1]] - times_ms[current[-2]] if len(current) >= 2 else 0.0
            if spacing > 0:
                rate = (last - np.asarray(track[current[-2]])) / spacing
                predicted, reach = last + rate * elapsed, max(LINK_MIN_PX, 0.5 * float(np.linalg.norm(rate)) * elapsed)
            else:
                predicted, reach = last, start_reach
            if np.linalg.norm(np.asarray(point) - predicted) <= reach:
                current.append(index)
                continue
            if len(current) == 2 and np.linalg.norm(np.asarray(point) - last) <= start_reach:
                current = current[1:] + [index]  # the first of the two was not this flight's
                continue
        if current:
            tracklets.append(current)
        current = [index]
    if current:
        tracklets.append(current)
    return [t for t in tracklets if len(t) >= 2 and np.ptp(np.array([track[i] for i in t]), axis=0).max() >= STILL_PX]


def detector_noise(track, times_ms: Sequence[float], tracklets: list[list[int]]) -> float | None:
    """The detector's pixel noise: the median misfit of a quadratic in time to every stretch of
    NOISE_WINDOW detections of a tracklet (a stretch over a hit misfits, the median ignores it)."""
    times = np.asarray(times_ms, dtype=float)
    sigmas = []
    for tracklet in tracklets:
        for start in range(0, len(tracklet) - NOISE_WINDOW + 1, 3):
            sel = tracklet[start : start + NOISE_WINDOW]
            t = (times[sel] - times[sel[0]]) / 1000.0
            p = np.array([track[i] for i in sel], dtype=float)
            misfit = sum(np.sum((np.polyval(np.polyfit(t, p[:, axis], 2), t) - p[:, axis]) ** 2) for axis in (0, 1))
            sigmas.append(np.sqrt(misfit / (2 * (NOISE_WINDOW - 3))))
    return float(np.clip(np.median(sigmas), 0.5, 5.0)) if len(sigmas) >= 5 else None


class _Fitter:
    def __init__(self, track, times_ms, cameras, jitter_px):
        self.track, self.times, self.cameras, self.jitter = track, np.asarray(times_ms, dtype=float), cameras, jitter_px
        self.cache: dict[tuple[tuple[int, ...], float], Piece] = {}

    def fit(self, indices: list[int], start_ms: float, initial: Sequence[np.ndarray] = ()) -> Piece:
        key = (tuple(indices), start_ms)
        if key in self.cache:
            return self.cache[key]
        piece = Piece(list(indices), start_ms)
        if len(indices) >= MIN_PIECE:
            piece.fit = fit_flight(
                self.times[indices], np.array([self.track[i] for i in indices]), [self.cameras[i] for i in indices],
                # The fit's robust scale and its "warm start is good enough" test keep a floor: below
                # it they turn every small model difference into a slow depth search.
                start_ms=start_ms, jitter_px=max(self.jitter, DEFAULT_NOISE_PX), initial=initial,
            )
            if piece.fit is not None:
                piece.cost = float(np.sum(np.minimum(self.misfits(piece), OUTLIER_SIGMAS * self.jitter) ** 2) / self.jitter**2)
        self.cache[key] = piece
        return piece

    def misfits(self, piece: Piece) -> np.ndarray:
        idx = piece.indices
        pixels = _Views([self.cameras[i] for i in idx]).project(piece.fit.positions_at(self.times[idx])[None])[0]
        return np.hypot(*(pixels - np.array([self.track[i] for i in idx])).T)

    def merged(self, a: Piece, b: Piece) -> Piece:
        initial = [np.concatenate([piece.fit.p0, piece.fit.v0]) for piece in (a, b) if piece.fit is not None]
        return self.fit(a.indices + b.indices, a.start_ms, initial)


def _meeting_point(a: FlightFit, b: FlightFit, low_ms: float, high_ms: float) -> np.ndarray:
    """Where flight a (running on) and flight b come closest in 3D, between low and high."""
    times = np.linspace(low_ms, high_ms, 41)
    gap = np.linalg.norm(a.positions_at(times) - b.positions_at(np.maximum(times, b.start_ms)), axis=1)
    best = float(times[int(np.argmin(gap))])
    return (a.position_at(best) + b.position_at(max(best, b.start_ms))) / 2


def _projected_meet(a: FlightFit, b: FlightFit, camera: Camera, low_ms: float, high_ms: float) -> float:
    """When flight a (running on) and flight b are at the same place in the image, between low and
    high: the fitted flights carry the drag a smash loses speed to, and in the image their depth,
    the poorly seen part of a 3D fit, does not count."""
    times = np.linspace(low_ms, high_ms, 41)
    views = _Views([camera] * len(times))
    gap = np.hypot(*(views.project(a.positions_at(times)[None])[0] - views.project(b.positions_at(np.maximum(times, b.start_ms))[None])[0]).T)
    return float(times[int(np.argmin(gap))])


def _carries_on(a: FlightFit, b: FlightFit, camera: Camera, low_ms: float, high_ms: float) -> bool:
    """Whether flight a runs on into flight b where they meet: both still go the same way along
    the court, and in the image their velocities differ by less than CARRIES_ON of the faster
    one's. A hit sends the shuttle back along the court; seen along the line of sight, as a far
    hit is from behind, that turn barely shows in the image, but it does in the fitted flights."""
    met = _projected_meet(a, b, camera, low_ms, high_ms)
    views = _Views([camera] * 2)

    def motion(fit: FlightFit) -> tuple[np.ndarray, float]:
        at = max(met, fit.start_ms + 5.0)  # a flight stands still before it starts
        ends = fit.positions_at([at - 5.0, at + 5.0])
        image = views.project(ends[None])[0]
        return image[1] - image[0], float(ends[1][1] - ends[0][1])

    (va, ya), (vb, yb) = motion(a), motion(b)
    return ya * yb > 0.0 and float(np.linalg.norm(vb - va)) < CARRIES_ON * max(float(np.linalg.norm(va)), float(np.linalg.norm(vb)))


def _image_meet(track, times: np.ndarray, before: list[int], after: list[int], jitter_px: float) -> float | None:
    """When the shuttle's image path before a hit and after it cross: of the detections within
    IMAGE_WINDOW_MS of the boundary, the cut (up to IMAGE_SPLIT_SEARCH detections either way)
    where a quadratic in time either side fits best, then the time between the frames either side
    of it where the two curves come closest. None when they never come close: one side is not
    the shuttle."""
    centre_ms = 0.5 * (times[before[-1]] + times[after[0]])
    joint = [i for i in before + after if abs(times[i] - centre_ms) <= IMAGE_WINDOW_MS]
    middle = sum(1 for i in joint if i in set(before))
    if middle < 3 or len(joint) - middle < 3:
        return None  # a curve needs three detections a side
    t_all = (np.asarray(times[joint], dtype=float) - centre_ms) / 1000.0
    p_all = np.array([track[i] for i in joint], dtype=float)

    def fitted(sel: slice):
        curves = [np.polyfit(t_all[sel], p_all[sel, axis], 2) for axis in (0, 1)]
        return curves, float(sum(np.sum((np.polyval(curves[axis], t_all[sel]) - p_all[sel, axis]) ** 2) for axis in (0, 1)))

    best = None
    for cut in range(max(3, middle - IMAGE_SPLIT_SEARCH), min(len(joint) - 3, middle + IMAGE_SPLIT_SEARCH) + 1):
        (c_left, e_left), (c_right, e_right) = fitted(slice(0, cut)), fitted(slice(cut, None))
        if best is None or e_left + e_right < best[0]:  # the same detections for every cut: totals compare
            best = (e_left + e_right, cut, c_left, c_right)
    if best is None:
        return None
    _, cut, c_left, c_right = best
    taus = np.linspace(t_all[cut - 1], t_all[cut], 41)
    gap = np.hypot(*(np.polyval(c_left[axis], taus) - np.polyval(c_right[axis], taus) for axis in (0, 1)))
    if gap.min() > IMAGE_MEET_PX * jitter_px:
        return None
    return float(np.clip(centre_ms + 1000.0 * taus[int(np.argmin(gap))], times[before[-1]], times[after[0]]))


def _image_turns(track, times: np.ndarray, tracklet: list[int], jitter_px: float) -> list[int]:
    """Detections (in the tracklet) before which the image path bends: two quadratics in time,
    either side, explain IMAGE_TURN_GAIN noise units more than one. Local peaks only."""
    if len(tracklet) < 2 * IMAGE_SIDE:
        return []
    t = (times[tracklet] - times[tracklet[0]]) / 1000.0
    p = np.array([track[i] for i in tracklet], dtype=float)

    def misfit(sel) -> float:
        return float(sum(np.sum((np.polyval(np.polyfit(t[sel], p[sel, axis], 2), t[sel]) - p[sel, axis]) ** 2) for axis in (0, 1)))

    gains = np.zeros(len(tracklet))
    for cut in range(IMAGE_SIDE, len(tracklet) - IMAGE_SIDE + 1):
        left, right = np.arange(cut - IMAGE_SIDE, cut), np.arange(cut, cut + IMAGE_SIDE)
        gains[cut] = (misfit(np.concatenate([left, right])) - misfit(left) - misfit(right)) / jitter_px**2
    return [tracklet[cut] for cut in range(1, len(tracklet)) if gains[cut] >= IMAGE_TURN_GAIN and gains[cut] >= gains[cut - 1] and gains[cut] >= gains[min(cut + 1, len(gains) - 1)]]


def _plausible_contact(point: np.ndarray, spread: np.ndarray = np.zeros(3)) -> bool:
    """Whether a racket can meet the shuttle at `point`, give or take `spread` per axis."""
    (x_low, x_high), (y_low, y_high) = CONTACT_BOX
    x, y, z = point
    sx, sy, sz = spread
    return x_low - sx <= x <= x_high + sx and y_low - sy <= y <= y_high + sy and -sz <= z <= MAX_CONTACT_HEIGHT_M + sz


def _spread(fit: FlightFit, time_ms: float) -> np.ndarray:
    """Two standard deviations of the fitted position, per axis."""
    return 2.0 * np.sqrt(np.maximum(np.diag(fit.position_covariance(time_ms)), 0.0))


def find_hits(
    track: Sequence[tuple[float, float] | None],
    times_ms: Sequence[float],
    cameras: Sequence[Camera | None],
    onsets: Sequence | None = None,
    jitter_px: float | None = None,
) -> RallyAnalysis:
    """Hits and the flights between them, from per-frame shuttle detections (pixel or None),
    their timestamps, the camera of every frame with a detection, and sound onsets (None for a
    silent video; detect them with min_gap_ms=ONSET_GAP_MS). The detector's noise is measured
    from the detections unless given. Stretches with nothing seen for SEGMENT_GAP_MS are read on
    their own. The audio offset is one for the clip; when it is large the clip is read again with
    it taken off the sounds, so every sound window sits where a hit's sound arrives."""
    times = np.asarray(times_ms, dtype=float)
    focal = next((camera.focal_px for camera in cameras if camera is not None), 1000.0)
    if jitter_px is None:
        jitter_px = detector_noise(track, times, link_tracklets(track, times, focal)) or DEFAULT_NOISE_PX
    sounds = sorted(onset.time_ms for onset in onsets) if onsets is not None else None
    runs: list[list[int]] = []
    for i, point in enumerate(track):
        if point is None:
            continue
        if runs and times[i] - times[runs[-1][1]] < SEGMENT_GAP_MS:
            runs[-1][1] = i
        else:
            runs.append([i, i])
    segments = [
        (int(np.searchsorted(times, times[a] - SEGMENT_MARGIN_MS)), int(np.searchsorted(times, times[b] + SEGMENT_MARGIN_MS, side="right")))
        for a, b in runs
    ]

    def read(shift: float, offset: float | None):
        parts = []
        for lo, hi in segments:
            near = None if sounds is None else [s - shift for s in sounds if times[lo] - SEGMENT_MARGIN_MS <= s - shift <= times[hi - 1] + SEGMENT_MARGIN_MS]
            parts.append((lo, *_read(track[lo:hi], times[lo:hi], cameras[lo:hi], near, jitter_px, focal, offset)))
        return parts

    parts = read(0.0, None)
    offset = _consensus([value for _, _, samples in parts for value in samples])
    shift = 0.0
    if offset is not None and (abs(offset) > OFFSET_RERUN_MS or any(a.audio_offset_ms is None or abs(a.audio_offset_ms - offset) > 5.0 for _, a, _ in parts)):
        shift = offset if abs(offset) > OFFSET_RERUN_MS else 0.0
        parts = read(shift, offset - shift)
    hits, flights = [], []
    for lo, analysis, _ in parts:
        hits += [replace(hit, frame=hit.frame + lo, heard_ms=None if hit.heard_ms is None else hit.heard_ms + shift) for hit in analysis.hits]
        flights += [replace(piece, indices=[i + lo for i in piece.indices]) for piece in analysis.flights]
    used = {hit.heard_ms for hit in hits}
    rejected = [s for s in sounds if s not in used] if sounds is not None else []
    noise = float(np.median([analysis.noise_px for _, analysis, _ in parts])) if parts else jitter_px
    return RallyAnalysis(sorted(hits, key=lambda h: h.time_ms), flights, noise, offset, rejected)


def _read(track, times: np.ndarray, cameras, sounds: list[float] | None, jitter_px: float, focal: float, offset: float | None):
    """One stretch of a clip: its analysis, and the audio offset each sound-backed hit measures.
    `sounds` is None when the video is silent; `offset`, when known, is used as is."""
    fitter = _Fitter(track, times, cameras, jitter_px)
    tracklets = link_tracklets(track, times, focal)
    kept = sorted(i for tracklet in tracklets for i in tracklet)
    sounds = sounds or []
    if not kept:
        return RallyAnalysis([], [], jitter_px, offset, list(sounds)), []
    tracklet_starts = {tracklet[0] for tracklet in tracklets}
    kept_times = times[kept]

    # Where a hit might be, as positions in `kept` (a boundary before kept[k]), and the sound behind it.
    hard = {k for k in range(1, len(kept)) if times[kept[k]] - times[kept[k - 1]] > HARD_GAP_MS}
    soft: dict[int, float | None] = {k: None for k in range(1, len(kept)) if k not in hard and kept[k] in tracklet_starts}
    position = {index: k for k, index in enumerate(kept)}
    for tracklet in tracklets:
        for index in _image_turns(track, times, tracklet, jitter_px):
            if position[index] not in hard:
                soft.setdefault(position[index], None)
    for heard in sounds:
        first, last = np.searchsorted(kept_times, [heard - HEARD_AFTER_HIT_MS, heard], side="left")[0], np.searchsorted(kept_times, heard, side="right")
        window = [k for k in range(max(1, first + 1), min(len(kept), last + 1)) if k not in hard]
        if window:
            k = min(window, key=lambda k: abs(times[kept[k]] - (heard - 20.0)))
            if soft.get(k) is None:
                soft[k] = heard
    edges = [0] + sorted(hard | set(soft)) + [len(kept)]
    pieces = [
        fitter.fit([kept[i] for i in range(lo, hi)], float(times[kept[lo - 1]] if lo in soft else times[kept[lo]]))
        for lo, hi in zip(edges, edges[1:])
    ]
    sound_of = [soft.get(edge) for edge in edges[1:-1]]  # the sound at the boundary after pieces[i]
    joinable = [edge not in hard for edge in edges[1:-1]]

    # Merge, weakest boundary first, while one flight explains a pair nearly as well as two.
    def own(piece: Piece) -> float:
        # Too short for a flight of its own: with a flight's six numbers free it fits exactly.
        return piece.cost if piece.fit is not None else 0.0

    def excess(i: int) -> float:
        a, b = pieces[i], pieces[i + 1]
        if not joinable[i]:
            return np.inf
        joined = fitter.merged(a, b)
        if joined.fit is None:
            # Scraps join while together they are still too few to fit; enough detections that no
            # flight explains hold a hit, and a flight does not take what it cannot explain.
            return -np.inf if a.fit is None and b.fit is None and len(joined.indices) < MIN_PIECE else np.inf
        return joined.cost - own(a) - own(b) - (SOUND_SPLIT_GAIN if sound_of[i] is not None else FLIGHT_SPLIT_GAIN)

    while len(pieces) > 1:
        scores = [excess(i) for i in range(len(pieces) - 1)]
        i = int(np.argmin(scores))
        if scores[i] >= 0:
            break
        joined = fitter.merged(pieces[i], pieces[i + 1])
        if joined.fit is None:  # both halves unfittable: keep them together without a flight
            joined = Piece(pieces[i].indices + pieces[i + 1].indices, pieces[i].start_ms)
        pieces[i : i + 2] = [joined]
        sound_of.pop(i)  # a sound whose boundary merged away was not a hit here
        joinable.pop(i)

    def resplit(a: Piece, b: Piece, cut: int) -> tuple[Piece, Piece]:
        """Flights a and b refitted with the boundary before the cut-th of their detections."""
        joint = a.indices + b.indices
        left = fitter.fit(joint[:cut], a.start_ms, [np.concatenate([a.fit.p0, a.fit.v0])])
        start = float(times[joint[cut - 1]])
        guesses = [np.concatenate([b.fit.p0, b.fit.v0])]
        if start >= b.start_ms:
            later = b.fit.positions_at([start, start + 1.0])
            guesses.append(np.concatenate([later[0], (later[1] - later[0]) * 1000.0]))
        return left, fitter.fit(joint[cut:], start, guesses)

    # A scrap between two flights may be the last sightings of one and the first of the next, cut
    # off together by a boundary set a sighting off the hit: give the flights their sightings back
    # when they explain them, so the hit is one boundary between the two.
    i = 1
    while i < len(pieces) - 1:
        a, scrap, b = pieces[i - 1 : i + 2]
        if scrap.fit is None and a.fit is not None and b.fit is not None and joinable[i - 1] and joinable[i]:
            rest = Piece(scrap.indices + b.indices, scrap.start_ms, b.fit, b.cost)
            best = None
            for cut in range(len(a.indices), len(a.indices) + len(scrap.indices) + 1):
                left, right = resplit(a, rest, cut)
                if left.fit is None or right.fit is None:
                    continue
                misses = np.concatenate([fitter.misfits(left)[len(a.indices) :], fitter.misfits(right)[: len(a.indices) + len(scrap.indices) - cut]])
                if (misses <= SCRAP_EXPLAINED_SIGMAS * fitter.jitter).all() and (best is None or left.cost + right.cost < best[0]):
                    best = (left.cost + right.cost, left, right)
            if best is not None:
                pieces[i - 1 : i + 2] = [best[1], best[2]]
                heard = [sound for sound in sound_of[i - 1 : i + 1] if sound is not None]
                sound_of[i - 1 : i + 1] = [min(heard, key=lambda s: abs(s - float(times[best[2].indices[0]]))) if heard else None]
                joinable[i - 1 : i + 1] = [True]
                continue
        i += 1

    # Slide each surviving boundary to where its two flights fit best; drop it if it no longer pays.
    i = 0
    while i < len(pieces) - 1:
        a, b = pieces[i], pieces[i + 1]
        if joinable[i] and a.fit is not None and b.fit is not None:
            joint = a.indices + b.indices
            best = (a.cost + b.cost, a, b)
            moved = 0
            while True:
                centre = len(best[1].indices)
                for cut in range(max(MIN_PIECE, centre - SLIDE), min(len(joint) - MIN_PIECE, centre + SLIDE) + 1):
                    if cut != centre:
                        left, right = resplit(best[1], best[2], cut)
                        if left.fit is not None and right.fit is not None and left.cost + right.cost < best[0]:
                            best = (left.cost + right.cost, left, right)
                shift = abs(len(best[1].indices) - centre)
                moved += shift
                if shift < SLIDE or moved >= MAX_SLIDE:
                    break
            pieces[i], pieces[i + 1] = best[1], best[2]
            if excess(i) < 0:
                joined = fitter.merged(pieces[i], pieces[i + 1])
                pieces[i : i + 2] = [joined]
                sound_of.pop(i)
                joinable.pop(i)
                continue
        i += 1

    fitted = [p for p in pieces if p.fit is not None]
    noise = 1.2 * float(np.median(np.concatenate([fitter.misfits(p) for p in fitted]))) if fitted else jitter_px

    frame_ms = float(np.median(np.diff(times))) if len(times) > 1 else 0.0

    (x_low, x_high), (y_low, y_high) = CONTACT_BOX

    def travel_ms(where: np.ndarray, frame: int) -> float:
        # From where a racket can be: a poorly fitted contact point must not make the sound absurd.
        point = np.clip(np.asarray(where, dtype=float), (x_low, y_low, 0.0), (x_high, y_high, MAX_CONTACT_HEIGHT_M))
        return float(np.linalg.norm(point - cameras[frame].centre)) / SPEED_OF_SOUND_M_S * 1000.0

    def first_seen(piece: Piece) -> int:
        """The piece's first detection its flight explains: a false one before it is not the shuttle."""
        explained = fitter.misfits(piece) <= OUTLIER_SIGMAS * noise
        return piece.indices[int(np.argmax(explained))] if explained.any() else piece.indices[0]

    # Hits: surviving boundaries between two flights (or a flight and a scrap too short for one),
    # timed by where the flights meet in the image, and plausible serves.
    def meeting(i: int):
        a, b = pieces[i], pieces[i + 1]
        low, high = float(times[a.indices[-1]]), float(times[b.indices[0]])
        if a.fit is not None and b.fit is not None:
            return _projected_meet(a.fit, b.fit, cameras[b.indices[0]], low, high), _meeting_point(a.fit, b.fit, low, high)
        # One side is too short for its own flight: the contact is where the other one ends.
        where = a.fit.position_at(low) if a.fit is not None else b.fit.position_at(high)
        return _image_meet(track, times, a.indices, b.indices, jitter_px), where

    def continues(i: int, gain: float = SOUND_SPLIT_GAIN) -> bool:
        """Whether the last flight before piece i, carried on out of view and past any scraps
        between (another court's shuttle, say), also explains piece i: at a cost within `gain`,
        counted in how well this clip's flights explain their own detections (noise), since out
        of view it is the flight model's error that adds up, not the detector's."""
        before, after = next((piece for piece in reversed(pieces[:i]) if piece.fit is not None), None), pieces[i]
        if before is None or after.fit is None or times[after.indices[0]] - times[before.indices[-1]] > MAX_FLIGHT_MS:
            return False
        joined = fitter.merged(before, after)
        if joined.fit is None:
            return False
        scale = max(noise, fitter.jitter)

        def cost(piece: Piece) -> float:
            return float(np.sum(np.minimum(fitter.misfits(piece), OUTLIER_SIGMAS * scale) ** 2)) / scale**2

        return cost(joined) - cost(before) - cost(after) < gain

    boundaries = []  # [piece index, met, where, sound]
    for i in range(len(pieces) - 1):
        if joinable[i] and (pieces[i].fit is not None or pieces[i + 1].fit is not None):
            if pieces[i].fit is None or pieces[i + 1].fit is None:
                # A scrap between two pieces of one flight is no shuttle being hit, on either side
                # of it; a sound at either side makes a hit there easier to show.
                after = next((k for k in range(i + 1, len(pieces)) if pieces[k].fit is not None), None)
                if after is not None:
                    before = max((k for k in range(after) if pieces[k].fit is not None), default=0)
                    heard = any(sound is not None for sound in sound_of[before:after])
                    if continues(after, SOUND_SPLIT_GAIN if heard else FLIGHT_SPLIT_GAIN):
                        continue
            elif _carries_on(pieces[i].fit, pieces[i + 1].fit, cameras[pieces[i + 1].indices[0]], float(times[pieces[i].indices[-1]]), float(times[pieces[i + 1].indices[0]])):
                # A racket changes the shuttle's path. Real flights do not follow the model
                # exactly, so a long one may fit better cut in two, most easily where another
                # court's sound backs the cut; halves that run on into each other are one flight.
                continue
            met, where = meeting(i)
            seen = pieces[i] if pieces[i].fit is not None else pieces[i + 1]
            if _plausible_contact(where, _spread(seen.fit, met if met is not None else float(times[seen.indices[0]]))):
                boundaries.append([i, met, where, None])

    serves = []  # [piece index, first detection, origin, sound, kind]
    for i, piece in enumerate(pieces):
        if piece.fit is None or not (i == 0 or not joinable[i - 1]):
            continue  # after a scrap, the boundary before it already decided
        frame = first_seen(piece)
        first_ms = float(times[frame])
        origin = piece.fit.position_at(first_ms)
        if not _plausible_contact(origin):
            continue
        heard = [s for s in sounds if HEARD_BEFORE_FLIGHT_MS[0] <= first_ms - s <= HEARD_BEFORE_FLIGHT_MS[1]]
        # A serve comes after a pause, from below the service law's height (half a frame back from
        # where it is first seen), heard or not. Anything else is a hit whose incoming flight went
        # unseen: with a sound to time it, a hit; with none, a shuttle coming back into view.
        earlier = kept_times[: int(np.searchsorted(kept_times, first_ms))]
        rise = (piece.fit.position_at(first_ms + 1.0)[2] - origin[2]) * 1000.0
        height = origin[2] - rise * 0.5 * frame_ms / 1000.0
        # Along the line of sight depth, and with it height, is uncertain: low enough within two
        # standard deviations is low enough.
        if (not len(earlier) or first_ms - earlier[-1] >= SERVE_QUIET_MS) and height - _spread(piece.fit, first_ms)[2] <= SERVE_MAX_HEIGHT_M:
            kind = "serve"
        elif heard and not continues(i):
            kind = "outgoing flight"
        else:
            continue
        serves.append([i, frame, origin, min(heard, key=lambda s: abs(first_ms - s)) if heard else None, kind])

    # Each sound to at most one boundary: the one whose flights met just before it was heard
    # (allowing for the sound's travel), nearest first. A boundary may sit a frame or two off, so
    # the search is wide; the check below keeps only sounds the flights agree with.
    taken = {serve[3] for serve in serves if serve[3] is not None}
    options = []
    for n, (i, met, where, _) in enumerate(boundaries):
        low, high = float(times[pieces[i].indices[-1]]), float(times[pieces[i + 1].indices[0]])
        reference = met if met is not None else 0.5 * (low + high)
        travel = travel_ms(where, pieces[i + 1].indices[0])
        lo_s, hi_s = np.searchsorted(sounds, [low - SOUND_SEARCH_MS + travel, high + SOUND_SEARCH_MS + travel], side="left")[0], np.searchsorted(sounds, high + SOUND_SEARCH_MS + travel, side="right")
        options += [(abs(heard - travel - reference), n, heard) for heard in sounds[lo_s:hi_s]]
    for _, n, heard in sorted(options):
        if boundaries[n][3] is None and heard not in taken:
            boundaries[n][3] = heard
            taken.add(heard)

    # A hit is heard after its sound travels from the contact point to the phone, plus whatever the
    # phone's audio runs behind its video: one offset for the clip, taken from the boundaries whose
    # flights time them and on which enough of them agree. With it, the sound times a hit to a few ms.
    samples = [heard - travel_ms(where, pieces[i + 1].indices[0]) - met for i, met, where, heard in boundaries if heard is not None and met is not None]
    if offset is None:
        offset = _consensus(samples)
    hits = []
    for entry in boundaries:
        i, met, where, heard = entry
        a, b = pieces[i], pieces[i + 1]
        met, where = meeting(i)  # the boundary before may have moved this flight's start
        frame = b.indices[0]
        when = met
        if heard is not None and (offset is not None or met is None):
            by_sound = heard - travel_ms(where, frame) - (offset or 0.0)
            if a.fit is None or b.fit is None:
                if met is None or abs(met - by_sound) > SOUND_AGREEMENT_MS:
                    # A scrap's image curve is weaker evidence; a flight seen leaving bounds the hit.
                    when = min(by_sound, float(times[frame])) if b.fit is not None else by_sound
            elif abs(met - by_sound) > SOUND_AGREEMENT_MS:
                # The flights and the sound disagree: move the boundary to the sound's time and
                # keep the sound only if the flights still fit nearly as well.
                joint = a.indices + b.indices
                cut = int(np.searchsorted(times[joint], by_sound))
                moved = resplit(a, b, cut) if MIN_PIECE <= cut <= len(joint) - MIN_PIECE else (Piece([], 0.0), Piece([], 0.0))
                fits = moved[0].fit is not None and moved[1].fit is not None and moved[0].cost + moved[1].cost - a.cost - b.cost <= SOUND_RESPLIT_COST
                if fits:
                    pieces[i], pieces[i + 1] = moved
                    a, b = moved
                    met, where = meeting(i)
                    frame = b.indices[0]
                if fits or abs(met - by_sound) <= SOUND_NEAR_FRAMES * frame_ms:
                    when = by_sound
                else:
                    heard = None  # someone else's sound
        elif heard is not None and abs(met - (heard - travel_ms(where, frame))) > UNMEASURED_SOUND_MS:
            heard = None  # no offset to time it by, and too far from the flights' time to be the hit's
        if when is None:
            when = float(times[frame]) - 0.5 * frame_ms  # between the sightings either side
        gain = fitter.merged(a, b).cost - own(a) - own(b)
        evidence = ("sound and " if heard is not None else "") + "flights"
        hits.append(Hit(when, heard, when if met is None else met, evidence, tuple(float(v) for v in where), frame, gain))
    for i, frame, origin, heard, kind in serves:
        first_ms = float(times[frame])
        when = first_ms - 0.5 * frame_ms
        if heard is not None:
            when = min(heard - travel_ms(origin, frame) - (offset or 0.0), first_ms)
            # Traced back to when the sound says it was hit, the flight must be where a racket can
            # be; a shuttle coming back into view mid-flight, next to someone else's sound, is not.
            back = fitter.fit([j for j in pieces[i].indices if j >= frame], when)
            if back.fit is not None and _plausible_contact(back.fit.position_at(when)):
                origin = back.fit.position_at(when)
            elif kind == "outgoing flight":
                continue
        hits.append(Hit(when, heard, first_ms, ("sound and " if heard is not None else "") + kind, tuple(float(v) for v in origin), frame, np.inf))
    # Two hits closer than any exchange allows are one: keep the better-explained.
    hits.sort(key=lambda h: h.time_ms)
    k = 0
    while k < len(hits) - 1:
        if hits[k + 1].time_ms - hits[k].time_ms < MIN_HIT_INTERVAL_MS:
            hits.pop(k if hits[k].gain < hits[k + 1].gain else k + 1)
        else:
            k += 1
    used = {hit.heard_ms for hit in hits}
    return RallyAnalysis(hits, pieces, noise, offset, [s for s in sounds if s not in used]), samples


def _consensus(values: Sequence[float]) -> float | None:
    """The value at least MIN_OFFSET_HITS of `values` agree on (within OFFSET_AGREEMENT_MS of one
    another), the median of the largest such group; None when no group is large enough."""
    values = np.sort(np.asarray(values, dtype=float))
    best = None
    for lo in range(len(values)):
        hi = int(np.searchsorted(values, values[lo] + OFFSET_AGREEMENT_MS, side="right"))
        group = values[lo:hi]
        if len(group) >= MIN_OFFSET_HITS and (best is None or len(group) > len(best) or (len(group) == len(best) and np.ptp(group) < np.ptp(best))):
            best = group
    return None if best is None else float(np.median(best))
