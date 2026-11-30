# worker/shots.py
"""What each shot of a rally did, from its fitted 3D flight.

Per shot: where it was hit and how high, by which half, how fast and at what angle it left the
racket, how high it went, how high it crossed the net and by how much it cleared it, how long it
flew, and, for the shot that ends a rally, where it landed and whether that was in. Every number
carries a standard deviation: the flight fit's covariance, the shuttle's drag, when exactly it
was hit and the court calibration's own error. A landing too close to a line for its uncertainty
is "too close to call" rather than a guess. The rally's end is in, out or into the net, each with
its chance, and the winner has its own (rally_end): out and net both lose the rally for the hitter.

The rules are the BWF's: lines are in; a rally shot must clear the net and land in the
opponent's half of the singles or doubles court; a serve must land in the service court
diagonally opposite, beyond the short service line and, in doubles, short of the doubles long
service line.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Callable

import cv2
import numpy as np

from geometry.court_model import (
    COLUMNS,
    COURT_LENGTH_M,
    DOUBLES_MARGIN_M,
    LONG_SERVICE_INSET_M,
    NET_CENTRE_HEIGHT_M,
    NET_POST_HEIGHT_M,
    NET_Y_M,
    SHORT_SERVICE_M,
    SINGLES_WIDTH_M,
)
from geometry.flight_fit import INLIER_SIGMAS, FlightFit, _Views, fit_flight
from geometry.rally_fit import Reach, Seen, at_terminal_velocity, fit_rally, refit_as
from geometry.rally_fit import terminal_velocity as measure_terminal_velocity
from geometry.shuttle_physics import GRAVITY
from hits import LINK_GAP_FRAMES, OFFSET_AGREEMENT_MS, Hit, _plausible_contact, _spread

CENTRE_X_M = SINGLES_WIDTH_M / 2  # the centre line is shared by both service courts
DOUBLES_X_M = (-DOUBLES_MARGIN_M, SINGLES_WIDTH_M + DOUBLES_MARGIN_M)  # the doubles sidelines' outer edges
POST_X_M = (COLUMNS["dl"], COLUMNS["dr"])  # the posts stand on the doubles sidelines
CALL_CONFIDENCE = 0.95  # a landing is called in or out only when it is this sure
CALL_SAMPLES = 4000
PATH_STEP_S = 0.002  # resolution of the path the apex, net crossing and landing are read from
SHOWN_EVERY = 10  # the path a shot reports, for drawing: every 20 ms
MAX_FLIGHT_S = 3.0  # no shot stays up longer
RALLY_GAP_S = MAX_FLIGHT_S + 0.5  # a next hit this much later is the next rally's
LANDED_BEFORE_NEXT_MS = 100.0  # a flight on the floor this long before the next hit had landed
OFF_FLIGHT_JITTERS = 8.0  # a sighting this many jitters from a flight is not on it
OFF_LANDING_JITTERS = 20.0  # one this many from where a flight came down is not the shuttle lying there
OFF_FLIGHT_SIGHTINGS = 3  # so many of them, with the flight still up: the shuttle was elsewhere
MIN_BACK_M_S = 1.0  # a reply leaves back towards the net at least this fast, however soft
SHORT_OF_NET_M = 3.0  # no shot comes down this far short of the net: it is the end of another
SEEN_PAST_NET_M = 1.5  # a flight still seen this far beyond the net got over it: the net stops what it meets
NET_MARGIN_M = 0.3  # how far outside the net's outline, in the image, a sighting may still be on the net
TO_THE_NET_S = 1.0  # no shot takes longer to reach the net
INTO_THE_NET_SIGMAS = 4.0  # a shot read this many sigmas below the tape met the net, whatever came after: low lifts that crossed were read up to 2.9 below
MIN_FLIGHT_MS = 100.0  # no shot comes down sooner
LYING_MS = 800.0  # a shuttle that came down lies at least this long before anyone picks it up
LYING_HEIGHT_M = 0.03  # the middle of a shuttle lying on the floor
HITS_AFTER_THE_END = 2  # the most a rally's end leaves behind (the shuttle falling, picked up, sent back)
STATE_STEP_S = 0.001
BACKWARD_LIMIT_S = 0.02  # drag run backwards blows up; never trace a flight back further than this
DIFFERENCE_STEP = 1e-3  # central-difference step on the flight's position (m), velocity (m/s) and clock
ONE_FLIGHT_RMS = 2.0  # pieces are one flight when fitting them together misses by at most this much more
ONE_FLIGHT_SHARE = 0.8  # and still explains this share of every piece's detections
EXPLAINED_RMS = 3.0  # a flight missing its detections by more than this many noise units is not one flight: its landing is not called
LOST_LANDING_M = 3.0  # nor is one known no better than this (its spread, or the shuttle then seen lying this far off): a spread wider than the court makes anything look out
MIN_LAUNCH_M_S = 3.5  # even a soft net shot leaves the racket faster than this
# The court calibration's own error, which the flight fit does not see: the camera-tracking
# gate's budget (median floor error under 5 cm) until labelled real clips measure it; for speeds,
# a 1 % error of scale (the focal length).
CALIBRATION_SIGMA_M = 0.05
CALIBRATION_SCALE = 0.01


@dataclass(frozen=True)
class Estimate:
    value: float
    sigma: float  # one standard deviation


@dataclass(frozen=True)
class NetCrossing:
    x_m: float
    height_m: Estimate
    clearance_m: Estimate  # above the top of the net where it crossed


@dataclass(frozen=True)
class Landing:
    point: tuple[float, float]
    covariance: tuple[tuple[float, float], tuple[float, float]]
    time_ms: float
    call: str  # "in" | "out" | "too close to call"
    p_in: float  # the chance it was in (over the net and inside the lines), given the uncertainty
    p_over_net: float = 1.0  # the chance it cleared the net


@dataclass(frozen=True)
class ShotFacts:
    hit_ms: float  # when the flights met at the racket (the joint fit's), or the hit's measured time
    hitter: str  # "near" | "far": the half it was hit from
    serve: bool
    contact: tuple[float, float, float]
    contact_sigma: tuple[float, float, float]
    speed_m_s: Estimate  # leaving the racket
    elevation_deg: Estimate  # above horizontal, leaving the racket
    apex_m: Estimate
    net: NetCrossing | None  # None when it never crossed the net
    flight_ms: float  # until it was played again, or until it landed
    landing: Landing | None  # None when it was played again before landing
    path: tuple[tuple[float, float, float, float], ...] = ()  # (time ms, x, y, z) from the hit to its end
    terminal_velocity: Estimate | None = None  # the shuttle's drag these facts were worked out with
    terminal_flights: int | None = None  # how many of the rally's flights measured it (None: given)
    velocity: tuple[float, float, float] = (0.0, 0.0, 0.0)  # leaving the racket, m/s
    # Of the contact and the velocity together (6 x 6): the fit's, the calibration's, the drag's
    # and the hit time's errors, so draws from it are whole flights that agree with each other.
    launch_covariance: tuple[tuple[float, ...], ...] = ()
    seen_over: bool = False  # seen well beyond the net, so it got over whatever its clearance says
    on_the_net: bool = False  # every sighting of it may be on the net: it may be the shot before falling down it


@dataclass(frozen=True)
class RallyEnd:
    time_ms: float  # when the last shot came down
    p: dict[str, float]  # the chance it came down "in", "out", or in the "net"
    call: str  # the one of those that is CALL_CONFIDENCE sure, or "too close to call"
    winner: str  # "near" | "far" | "too close to call"
    p_hitter_won: float  # the chance it was in
    p_half: float  # the chance the last shot was hit from the half it is given to


def rally_end(shots: list[ShotFacts]) -> RallyEnd | None:
    """How the rally ended, from its last shot (rally_shots ends the rally where the shuttle came
    down), and who won: the hitter when it was in, the other player when it was out or in the
    net, so the winner can be sure when the end is not, unless it is unsure which half the shot
    came from, or whether it was a shot at all: read as meeting the net and seen only where the
    net is in the image, after a shot from the other half, it may be that one falling down the
    net. None when the end was not seen."""
    if not shots or shots[-1].landing is None:
        return None
    shot, landing = shots[-1], shots[-1].landing
    p = {"in": landing.p_in, "out": max(landing.p_over_net - landing.p_in, 0.0), "net": 1.0 - landing.p_over_net}
    likeliest = max(p, key=p.get)
    other = "far" if shot.hitter == "near" else "near"
    winner = shot.hitter if p["in"] >= CALL_CONFIDENCE else other if p["in"] <= 1.0 - CALL_CONFIDENCE else "too close to call"
    far_half = _normal_cdf((shot.contact[1] - NET_Y_M) / max(shot.contact_sigma[1], 1e-6))
    p_half = far_half if shot.hitter == "far" else 1.0 - far_half
    if shot.on_the_net and landing.p_over_net < CALL_CONFIDENCE and len(shots) > 1 and shots[-2].hitter != shot.hitter:
        p_half = min(p_half, 0.5)  # its hitter's, or the other's, as likely as not
    if p_half < CALL_CONFIDENCE:
        winner = "too close to call"
    return RallyEnd(landing.time_ms, p, likeliest if p[likeliest] >= CALL_CONFIDENCE else "too close to call", winner, landing.p_in, p_half)


def net_height_m(x: float) -> float:
    """Height of the top of the net across the court: 1.55 m at the posts, sagging to 1.524 m
    at the centre (taken as a parabola), and no higher than the posts beyond them."""
    half_span = (POST_X_M[1] - POST_X_M[0]) / 2
    x = float(np.clip(x, *POST_X_M))
    return NET_CENTRE_HEIGHT_M + (NET_POST_HEIGHT_M - NET_CENTRE_HEIGHT_M) * ((x - CENTRE_X_M) / half_span) ** 2


def landing_area(court: str, hitter: str, serve_from_x: float | None = None) -> tuple[float, float, float, float]:
    """(x_low, x_high, y_low, y_high) where a shot from `hitter`'s half must land to be in, lines
    included. With `serve_from_x` (the server's contact), the diagonal service court."""
    if court not in ("singles", "doubles"):
        raise ValueError(f"court must be singles or doubles, not {court!r}")
    x_low, x_high = (0.0, SINGLES_WIDTH_M) if court == "singles" else DOUBLES_X_M
    near = hitter == "near"
    if serve_from_x is None:
        return (x_low, x_high, NET_Y_M, COURT_LENGTH_M) if near else (x_low, x_high, 0.0, NET_Y_M)
    # Diagonally opposite: the other side of the centre line, beyond the short service line.
    x_range = (x_low, CENTRE_X_M) if serve_from_x > CENTRE_X_M else (CENTRE_X_M, x_high)
    long_inset = LONG_SERVICE_INSET_M if court == "doubles" else 0.0
    if near:
        return (*x_range, NET_Y_M + SHORT_SERVICE_M, COURT_LENGTH_M - long_inset)
    return (*x_range, long_inset, NET_Y_M - SHORT_SERVICE_M)


_UNIT_SAMPLES = np.random.default_rng(0).standard_normal((CALL_SAMPLES, 2))


def _p_inside(point, covariance, area) -> float:
    """The chance a landing at `point` (with that covariance) is inside `area`, lines in."""
    root = np.linalg.cholesky(np.asarray(covariance, dtype=float) + np.eye(2) * 1e-12)
    samples = np.asarray(point, dtype=float) + _UNIT_SAMPLES @ root.T
    x_low, x_high, y_low, y_high = area
    return float(np.mean((samples[:, 0] >= x_low) & (samples[:, 0] <= x_high) & (samples[:, 1] >= y_low) & (samples[:, 1] <= y_high)))


def _verdict(p_in: float) -> str:
    if p_in >= CALL_CONFIDENCE:
        return "in"
    if p_in <= 1.0 - CALL_CONFIDENCE:
        return "out"
    return "too close to call"


def call_landing(point, covariance, area) -> tuple[str, float]:
    """In, out or too close to call, and the chance it was in: a landing is called only when its
    uncertainty leaves it at least CALL_CONFIDENCE sure."""
    p_in = _p_inside(point, covariance, area)
    return _verdict(p_in), p_in


def _may_be_on_the_net(camera, pixel) -> bool:
    """Whether what is seen at this pixel may be on the net, it being within the net's outline in
    the image: from behind the court a shuttle falling down the net looks like a flight going on
    beyond it."""
    left, right, top = POST_X_M[0] - NET_MARGIN_M, POST_X_M[1] + NET_MARGIN_M, NET_POST_HEIGHT_M + NET_MARGIN_M
    outline = camera.project(np.array([[left, NET_Y_M, -NET_MARGIN_M], [right, NET_Y_M, -NET_MARGIN_M], [right, NET_Y_M, top], [left, NET_Y_M, top]]))
    if not np.all(np.isfinite(outline)):
        return True
    return cv2.pointPolygonTest(outline.astype(np.float32), (float(pixel[0]), float(pixel[1])), False) >= 0


def _normal_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _judged(facts: ShotFacts, court: str) -> ShotFacts:
    """The landing's call: the chance it cleared the net times the chance it landed in. For a
    serve the service court is the one diagonally opposite the server, whose side of the centre
    line is itself only as sure as the contact point."""
    landing = facts.landing
    if landing is None:
        return facts
    if facts.serve:
        sigma = max(facts.contact_sigma[0], 1e-6)
        right = _normal_cdf((facts.contact[0] - CENTRE_X_M) / sigma)
        p_area = right * _p_inside(landing.point, landing.covariance, landing_area(court, facts.hitter, CENTRE_X_M + 1.0))
        p_area += (1 - right) * _p_inside(landing.point, landing.covariance, landing_area(court, facts.hitter, CENTRE_X_M - 1.0))
    else:
        p_area = _p_inside(landing.point, landing.covariance, landing_area(court, facts.hitter))
    if facts.seen_over:
        over = 1.0
    elif facts.net is not None:
        over = _normal_cdf(facts.net.clearance_m.value / max(facts.net.clearance_m.sigma, 1e-6))
    else:
        # As fitted, it came down before the net. To have got over instead, it would have crossed
        # the net's line above the tape, so landed beyond it by at least as far as it travels
        # while falling the tape's height.
        side = 1.0 if facts.hitter == "near" else -1.0
        (_, _, y1, z1), (_, _, y2, z2) = facts.path[-2:]
        reach = NET_CENTRE_HEIGHT_M * abs(y2 - y1) / max(z1 - z2, 1e-6)
        over = _normal_cdf((side * (landing.point[1] - NET_Y_M) - reach) / max(math.sqrt(landing.covariance[1][1]), 1e-6))
    p_in = p_area * over
    return replace(facts, landing=replace(landing, call=_verdict(p_in), p_in=p_in, p_over_net=over))


def _integrate(p: np.ndarray, v: np.ndarray, duration_s: float, step_s: float, terminal_velocity: float, gravity: float | np.ndarray = GRAVITY):
    """RK4 under gravity and drag for B flights at once, forwards or (duration < 0, only briefly:
    drag run backwards blows up) backwards. Returns positions and velocities (n + 1, B, 3) at
    every step, the last at exactly duration. `gravity` may differ per flight (FlightFit.clock)."""
    k = GRAVITY / terminal_velocity**2

    def acceleration(vel: np.ndarray) -> np.ndarray:
        a = -k * np.linalg.norm(vel, axis=1)[:, None] * vel
        a[:, 2] -= gravity
        return a

    count = max(1, int(np.ceil(abs(duration_s) / step_s - 1e-9)))
    h = duration_s / count
    ps, vs = [p], [v]
    with np.errstate(all="ignore"):
        for _ in range(count):
            a1 = acceleration(v)
            a2 = acceleration(v + 0.5 * h * a1)
            a3 = acceleration(v + 0.5 * h * a2)
            a4 = acceleration(v + h * a3)
            p = p + h * v + h * h / 6 * (a1 + a2 + a3)
            v = v + h / 6 * (a1 + 2 * a2 + 2 * a3 + a4)
            ps.append(p)
            vs.append(v)
    return np.stack(ps), np.stack(vs)


def _facts(params: np.ndarray, fit: FlightFit, hit_ms: float, ends_ms: float | None) -> list[dict]:
    """For each row of fit.parameters() (p0, v0 at fit.start_ms, and the clock if fitted): the
    shot's facts as numbers, the first row also its path. A flight that comes down to the floor
    before it is played again has landed."""
    p, v = params[:, :3], params[:, 3:6]
    gravity = GRAVITY * (params[:, 6] if params.shape[1] == 7 else np.full(len(params), fit.clock)) ** 2
    to_hit = max((hit_ms - fit.start_ms) / 1000.0, -BACKWARD_LIMIT_S)
    if abs(to_hit) > 1e-9:
        ps, vs = _integrate(p, v, to_hit, STATE_STEP_S, fit.terminal_velocity, gravity)
        p, v = ps[-1], vs[-1]
    duration = MAX_FLIGHT_S if ends_ms is None else max((ends_ms - hit_ms) / 1000.0, PATH_STEP_S)
    path, _ = _integrate(p, v, duration, PATH_STEP_S, fit.terminal_velocity, gravity)  # (n, B, 3)
    step = duration / (len(path) - 1)
    rows = []
    for b in range(len(params)):
        xyz = path[:, b]
        row = {
            "contact": p[b],
            "velocity": v[b],
            "speed": float(np.linalg.norm(v[b])),
            "elevation": float(np.degrees(np.arctan2(v[b, 2], np.hypot(v[b, 0], v[b, 1])))),
            "landing": None,
        }
        end = len(xyz)
        below = np.nonzero((xyz[1:, 2] <= 0.0) & (xyz[:-1, 2] > 0.0))[0]
        if len(below):
            i = int(below[0])
            f = xyz[i, 2] / (xyz[i, 2] - xyz[i + 1, 2])
            seconds = (i + f) * step
            if ends_ms is None or hit_ms + 1000.0 * seconds < ends_ms - LANDED_BEFORE_NEXT_MS:
                row["landing"] = (xyz[i, :2] + f * (xyz[i + 1, :2] - xyz[i, :2]), seconds)
                end = i + 2
        flown = xyz[:end]
        row["apex"] = float(np.max(flown[:, 2]))
        beyond = flown[:, 1] >= NET_Y_M
        cross = np.nonzero(beyond[1:] != beyond[:-1])[0]
        row["net"] = None
        if len(cross):
            i = int(cross[0])
            f = (NET_Y_M - flown[i, 1]) / (flown[i + 1, 1] - flown[i, 1])
            at = flown[i] + f * (flown[i + 1] - flown[i])
            row["net"] = (float(at[0]), float(at[2]), float(at[2] - net_height_m(at[0])))
        if b == 0:
            row["path"] = [(hit_ms + 1000.0 * k * step, *map(float, flown[k])) for k in range(0, len(flown), SHOWN_EVERY)]
            if row["landing"] is not None:
                (x, y), seconds = row["landing"]
                row["path"] = [point for point in row["path"] if point[0] < hit_ms + 1000.0 * seconds] + [(hit_ms + 1000.0 * seconds, float(x), float(y), 0.0)]
        rows.append(row)
    return rows


def flight_facts(
    fit: FlightFit, hit_ms: float, hitter: str, court: str = "singles", ends_ms: float | None = None, serve: bool = False
) -> ShotFacts:
    """A shot's facts from its fitted flight. `ends_ms` is when it was played again; None means
    it ended the rally, so it is followed to the floor and called. The hit is meant to be at or
    after the fit's start (a fit started at its first sighting is refitted from the hit first)."""
    x0 = fit.parameters()
    steps = np.eye(len(x0)) * DIFFERENCE_STEP
    rows = _facts(np.vstack([x0, x0 + steps, x0 - steps]), fit, hit_ms, ends_ms)
    nominal = rows[0]

    def vector(row) -> np.ndarray:
        values = [*row["contact"], row["speed"], row["elevation"], row["apex"], *row["velocity"]]
        if nominal["net"] is not None:
            values += [row["net"][1], row["net"][2]] if row["net"] is not None else [np.nan, np.nan]
        if nominal["landing"] is not None:
            values += [*row["landing"][0]] if row["landing"] is not None else [np.nan, np.nan]
        return np.array(values, dtype=float)

    centre = vector(nominal)
    columns = []
    for plus, minus in zip(rows[1 : len(x0) + 1], rows[len(x0) + 1 :]):
        a, b = vector(plus), vector(minus)
        # Central where both sides have the fact, one-sided where only one does (a perturbed run
        # that just misses the net or the floor), zero where neither.
        column = np.where(np.isfinite(a) & np.isfinite(b), (a - b) / (2 * DIFFERENCE_STEP), np.nan)
        column = np.where(np.isnan(column) & np.isfinite(a), (a - centre) / DIFFERENCE_STEP, column)
        column = np.where(np.isnan(column) & np.isfinite(b), (centre - b) / DIFFERENCE_STEP, column)
        columns.append(np.nan_to_num(column))
    jacobian = np.stack(columns, axis=1)
    covariance = jacobian @ np.asarray(fit.covariance) @ jacobian.T
    sigma = np.sqrt(np.maximum(np.diag(covariance), 0.0))

    def estimate(i: int, calibration: float = 0.0) -> Estimate:
        return Estimate(float(centre[i]), float(np.hypot(sigma[i], calibration)))

    net = None
    if nominal["net"] is not None:
        net = NetCrossing(nominal["net"][0], estimate(9, CALIBRATION_SIGMA_M), estimate(10, CALIBRATION_SIGMA_M))
    launch = [0, 1, 2, 6, 7, 8]
    velocity = centre[6:9]
    launch_covariance = covariance[np.ix_(launch, launch)]
    launch_covariance[:3, :3] += np.eye(3) * CALIBRATION_SIGMA_M**2
    launch_covariance[3:, 3:] += CALIBRATION_SCALE**2 * np.outer(velocity, velocity)
    landing = None
    flight_ms = (ends_ms - hit_ms) if ends_ms is not None else MAX_FLIGHT_S * 1000.0
    if nominal["landing"] is not None:
        i = len(centre) - 2
        cov = covariance[i:, i:] + np.eye(2) * CALIBRATION_SIGMA_M**2
        flight_ms = float(nominal["landing"][1] * 1000.0)
        landing = Landing(tuple(float(c) for c in centre[i:]), tuple(tuple(float(c) for c in r) for r in cov), hit_ms + flight_ms, "too close to call", 0.5)
    facts = ShotFacts(
        hit_ms, hitter, serve, tuple(float(c) for c in centre[:3]), tuple(float(s) for s in np.hypot(sigma[:3], CALIBRATION_SIGMA_M)),
        estimate(3, CALIBRATION_SCALE * centre[3]), estimate(4), estimate(5, CALIBRATION_SIGMA_M), net, flight_ms, landing,
        tuple(tuple(round(float(v), 4) for v in point) for point in nominal["path"]),
        velocity=tuple(float(c) for c in velocity), launch_covariance=_rows(launch_covariance),
    )
    return _judged(facts, court)


def _rows(matrix: np.ndarray) -> tuple[tuple[float, ...], ...]:
    return tuple(tuple(float(c) for c in row) for row in matrix)


def _one_flight(pieces, times: np.ndarray, track, cameras) -> tuple[FlightFit, list[int], int]:
    """The pieces of one shot's flight (the shuttle left the view and came back, unhit) refitted as
    one. Pieces join in order, each only if one flight still explains nearly all the detections of
    every piece so far; the first that does not (a false track after the landing, an unseen hit)
    ends the flight. Each try starts from the pieces traced back to the first's start. Returns
    the fit, its detections and how many of the pieces it took."""
    first = pieces[0]
    fit, indices, used = first.fit, list(first.indices), 1
    for n in range(1, len(pieces)):
        if times[pieces[n].indices[0]] - first.fit.start_ms > MAX_FLIGHT_S * 1000.0:
            break  # no shot stays up this long
        members = pieces[: n + 1]
        joined = [i for piece in members for i in piece.indices]
        guesses = []
        for piece in members:
            back = (first.fit.start_ms - piece.fit.start_ms) / 1000.0
            ps, vs = _integrate(piece.fit.p0[None], piece.fit.v0[None], back, STATE_STEP_S, piece.fit.terminal_velocity, piece.fit.gravity)
            guess = np.concatenate([ps[-1, 0], vs[-1, 0]])
            if np.isfinite(guess).all():
                guesses.append(guess)
        trial = fit_flight(
            times[joined], np.array([track[i] for i in joined], dtype=float), [cameras[i] for i in joined],
            start_ms=first.fit.start_ms, terminal_velocity=first.fit.terminal_velocity, initial=guesses,
        )
        if trial is None or trial.rms_px > ONE_FLIGHT_RMS * max(piece.fit.rms_px for piece in members):
            break
        views = _Views([cameras[i] for i in joined])
        misses = np.hypot(*(views.project(trial.positions_at(times[joined])[None])[0] - np.array([track[i] for i in joined], dtype=float)).T)
        bound = INLIER_SIGMAS * 2 * max(piece.fit.rms_px for piece in members)
        at = 0
        explained = True
        for piece in members:
            share = float(np.mean(misses[at : at + len(piece.indices)] <= bound))
            at += len(piece.indices)
            explained = explained and share >= ONE_FLIGHT_SHARE
        if not explained:
            break
        fit, indices, used = trial, joined, n + 1
    return fit, indices, used


def rally_shots(
    analysis, track, times_ms, cameras, court: str = "singles", jitter_px: float | None = None,
    terminal_velocity: tuple[float, float] | None = None, reach_of: Callable[[str, float], Reach | None] | None = None,
) -> list[ShotFacts]:
    """Every shot of a rally (hits.find_hits's analysis of these detections): each hit with its
    flight (every piece seen until the next hit), the flights refitted together so neighbours
    meet at their contact point, then played again at the next hit a racket could have made, or
    at a reply seen with that hit missed, or else followed to the floor. The rally ends at the
    shot that came down (_last_of_rally), so what follows it is left out: the shuttle on the
    floor, picked up or sent back.
    `terminal_velocity` is the shuttle's, with its standard deviation, when known (from a whole
    session's rallies, say); otherwise it is measured from this rally's own flights. `reach_of`
    gives a half's player's reach at a moment (where they stood), when the players are known:
    each contact is then held within reach of its hitter, the player on its side of the net."""
    times = np.asarray(times_ms, dtype=float)
    jitter = jitter_px if jitter_px is not None else max(float(analysis.noise_px), 2.0)
    hits = sorted(analysis.hits, key=lambda h: h.time_ms)
    fitted = [k for k, piece in enumerate(analysis.flights) if piece.fit is not None]
    hit_frames = {hit.frame for hit in hits}

    def leaving(hit) -> int | None:
        """The fitted piece the shuttle was seen leaving a hit in: the one the hit starts, or, when
        that is a scrap too short to fit (a few sightings by the racket), the piece that carries on
        right after it, unless another hit starts there."""
        k = next(k for k, piece in enumerate(analysis.flights) if hit.frame in piece.indices)
        if analysis.flights[k].fit is not None:
            return k
        if k + 1 == len(analysis.flights):
            return None
        scrap, after = analysis.flights[k], analysis.flights[k + 1]
        if after.fit is not None and after.indices[0] - scrap.indices[-1] - 1 <= LINK_GAP_FRAMES and not hit_frames.intersection(after.indices):
            return k + 1
        return None

    outgoing = [leaving(hit) for hit in hits]
    flown = [k is not None for k in outgoing]
    # Hits with nothing seen of their flight, and the sounds that were made no hit: what they end depends on when they came.
    heard_ms = sorted([hit.time_ms for hit, seen_flying in zip(hits, flown) if not seen_flying] + [s - (analysis.audio_offset_ms or 0.0) for s in analysis.rejected_sounds])
    shot_flights = []  # per shot: (hit index, piece numbers, fit, detections)
    for n, hit in enumerate(hits):
        if not flown[n]:
            continue
        first = outgoing[n]
        until = next((hits[m].frame for m in range(n + 1, len(hits)) if flown[m]), None)
        members = [k for k in fitted if k >= first and (until is None or analysis.flights[k].indices[0] < until)]
        fit, indices, used = _one_flight([analysis.flights[k] for k in members], times, track, cameras)
        if hit.time_ms < fit.start_ms - 1.0:
            # Hit before it was first seen (a serve, a hit timed by its sound): the flight is fitted
            # forward from the hit, never traced back through the drag.
            fit = fit_flight(
                times[indices], np.array([track[i] for i in indices], dtype=float), [cameras[i] for i in indices],
                start_ms=hit.time_ms, terminal_velocity=fit.terminal_velocity, jitter_px=jitter,
            )
            if fit is None:
                continue
        shot_flights.append((n, members[:used], fit, indices))
    # A hit hands over from one flight to the next when nothing lies between them.
    links = [
        (j, hits[shot_flights[j + 1][0]].time_ms)
        for j in range(len(shot_flights) - 1)
        if "flights" in hits[shot_flights[j + 1][0]].evidence and shot_flights[j + 1][1][0] - shot_flights[j][1][-1] == 1
    ]
    seen = [Seen(times[indices], np.array([track[i] for i in indices], dtype=float), [cameras[i] for i in indices], fit) for _, _, fit, indices in shot_flights]
    # This shuttle's drag, from the rally's own long flights; one standard deviation of it either
    # way is carried into every fact, so a landing far from its last sighting is not over-sure.
    if terminal_velocity is not None:
        (drag, drag_sigma), drag_flights = terminal_velocity, None
    else:
        drag, drag_sigma, drag_flights = measure_terminal_velocity(seen, jitter)
    alone = at_terminal_velocity(seen, drag, jitter)
    middle = fit_rally(alone, links, jitter, terminal=drag)
    if reach_of is not None:
        reaches = []
        for (n, _, _, _), fit in zip(shot_flights, middle.flights):
            contact = fit.position_at(max(hits[n].time_ms, fit.start_ms))
            reaches.append(reach_of("near" if contact[1] < NET_Y_M else "far", hits[n].time_ms))
        middle = fit_rally(alone, middle.links, jitter, terminal=drag, reaches=reaches)
    shifted_seen = [Seen(s.times_ms, s.pixels, s.cameras, f) for s, f in zip(seen, middle.flights)]
    # At one standard deviation more drag, the rally as it was read: what moves is what the drag moves.
    other = refit_as(at_terminal_velocity(shifted_seen, drag + drag_sigma, jitter), middle, jitter, terminal=drag + drag_sigma)
    meeting_of = {j + 1: middle.meetings[j] for j, _ in middle.links if j in middle.meetings}  # shot j + 1 starts at that meeting

    def facts_of(j: int, fit: FlightFit, shifted: FlightFit, hit_ms: float, timing_sigma: float, hitter: str, serve: bool, ends_ms: float | None) -> ShotFacts:
        facts = flight_facts(fit, hit_ms, hitter, court, ends_ms, serve=serve)
        facts = _with_drag(facts, flight_facts(shifted, hit_ms, hitter, court, ends_ms, serve=serve), court)
        facts = _with_timing(facts, fit, timing_sigma, court)
        if facts.landing is not None and _not_to_be_called(facts.landing, fit.rms_px, jitter):
            facts = replace(facts, landing=None)
        last = shot_flights[j][3][-1]
        past_net = (float(fit.position_at(float(times[last]))[1]) - NET_Y_M) * (1.0 if hitter == "near" else -1.0)
        seen_over = past_net >= SEEN_PAST_NET_M and not _may_be_on_the_net(cameras[last], track[last])
        on_the_net = all(_may_be_on_the_net(cameras[i], track[i]) for i in shot_flights[j][3])
        return _judged(replace(facts, terminal_velocity=Estimate(float(drag), float(drag_sigma)), terminal_flights=drag_flights, seen_over=seen_over, on_the_net=on_the_net), court)

    def replied(j: int, fit: FlightFit, hit_ms: float, hitter: str, before: int | None = None) -> float | None:
        """When, after shot j's own flight and before frame `before` (the next hit's), the shuttle
        is first seen played back in a hit that was missed; None when it is not, within the rally."""
        for k in fitted:
            if k <= shot_flights[j][1][-1]:
                continue
            first = analysis.flights[k].indices[0]
            seen_ms = float(times[first])
            if (before is not None and first >= before) or seen_ms - hit_ms > RALLY_GAP_S * 1000.0:
                break
            if _played_again(fit, hit_ms, hitter, analysis.flights[k].fit, seen_ms):
                return seen_ms
        return None

    def left_flight(j: int, fit: FlightFit, until_ms: float) -> float | None:
        """When, with shot j's flight still up or just down, the shuttle is first found
        elsewhere: at a sound or a hit after its last sighting that was no shot by the look of
        its flight; in several of the flight's own sightings after it came down, on the floor
        far from where it did (the shuttle falling down the net, seen from behind, looks like
        the flight going on beyond it, and then lies at the net's foot); or in several
        sightings of what was seen after it, off the flight or moving before anyone could have
        picked it up. None when it never is."""
        last_seen_ms = float(times[shot_flights[j][3][-1]])
        for time_ms in doubtful_ms:
            if last_seen_ms < time_ms < until_ms:
                return time_ms
        down = fit.position_at(until_ms)[:2]
        elsewhere = [i for i in shot_flights[j][3] if until_ms <= times[i] < until_ms + LYING_MS and _lying_elsewhere(cameras[i], track[i], down)]
        if len(elsewhere) >= OFF_FLIGHT_SIGHTINGS:
            return float(times[elsewhere[0]])
        for piece in analysis.flights[shot_flights[j][1][-1] + 1 :]:
            off = [
                i for i in piece.indices
                if times[i] < until_ms + LYING_MS and cameras[i] is not None and track[i] is not None
                and np.linalg.norm(cameras[i].project(fit.positions_at(np.minimum(times[i : i + 1], until_ms)))[0] - track[i])
                > (OFF_LANDING_JITTERS if times[i] >= until_ms else OFF_FLIGHT_JITTERS) * jitter
            ]
            if len(off) >= OFF_FLIGHT_SIGHTINGS:
                return float(times[off[0]])
        return None

    def followed(
        j: int, fit: FlightFit, shifted: FlightFit, hit_ms: float, timing_sigma: float, hitter: str, serve: bool, ends_ms: float | None, answered_ms: float | None = None
    ) -> ShotFacts:
        """A shot's facts, to where it was played or came down. A flight that surely got over the
        net but was seen elsewhere (left_flight) did not come down where it says; one that may
        have met the net is judged by its clearance, since the shuttle then falls down the net.
        But falling down the net makes no sound: with a racket heard after its last sighting and
        before it came down, it was played (a reply its flight was read too low to reach) and
        did not land, unless it surely met the net. When the other side hit next (at
        `answered_ms`), after this flight was down but before the shuttle could have lain there,
        what was seen off it was no missed hit: that hit would have been answered by this side.
        A hit from the other side later than that answered nothing: the shuttle seen flying in
        between was played by two hits that were missed."""
        facts = facts_of(j, fit, shifted, hit_ms, timing_sigma, hitter, serve, ends_ms)
        if facts.landing is None or answered_ms is not None and answered_ms < facts.landing.time_ms + LYING_MS:
            return facts
        if facts.landing.p_over_net < CALL_CONFIDENCE:
            last_seen_ms = float(times[shot_flights[j][3][-1]])
            heard_up = any(last_seen_ms < t < facts.landing.time_ms for t in heard_hits_ms)
            return replace(facts, landing=None) if heard_up and not _surely_into_the_net(facts) else facts
        off_ms = left_flight(j, fit, facts.landing.time_ms)
        return facts if off_ms is None else facts_of(j, fit, shifted, hit_ms, timing_sigma, hitter, serve, min(off_ms, facts.landing.time_ms))

    racket = []  # the hits a racket could have made: only these end a flight for sure
    doubtful_ms = list(heard_ms)  # with the other hits that have a flight: what they end depends on the flight (left_flight)
    for j, ((n, _, _, _), fit, shifted) in enumerate(zip(shot_flights, middle.flights, other.flights)):
        hit_ms, timing_sigma = meeting_of.get(j, (hits[n].time_ms, _timing_sigma(hits[n], times, analysis.audio_offset_ms is not None)))
        contact = fit.position_at(max(hit_ms, fit.start_ms))
        if not _plausible_contact(contact, _spread(fit, max(hit_ms, fit.start_ms))):
            continue  # no racket can be there: this flight is not what it seems (a missed hit inside it)
        hitter = "near" if contact[1] < NET_Y_M else "far"
        facts = flight_facts(fit, hit_ms, hitter, court)
        if not _a_shot(facts):
            continue
        if racket and _own_shot_still_coming(racket[-1][2], racket[-1][6], hitter, hit_ms) and (
            facts.landing is not None and facts.landing.p_over_net < 0.5
            or hits[racket[-1][1]].heard_ms is not None and hits[n].heard_ms is None
        ):
            # Nobody plays their own shot again before it crosses. This hit is no racket's when its
            # flight more likely stays on its side (the shuttle meeting the net), or when the hit
            # before was heard and this one was not (a kink seen in one flight). Otherwise both
            # are kept: either may be the false one.
            continue
        racket.append((j, n, fit, shifted, hit_ms, timing_sigma, hitter))

    made_shots = {entry[1] for entry in racket}
    doubtful_ms.extend(hits[n].time_ms for n, _, _, _ in shot_flights if n not in made_shots)
    doubtful_ms.sort()
    heard_hits_ms = [hit.time_ms for n, hit in enumerate(hits) if n not in made_shots and hit.heard_ms is not None]  # rackets heard that made no shot

    shots, made = [], []  # made: what each shot's facts were worked out from
    for i, (j, n, fit, shifted, hit_ms, timing_sigma, hitter) in enumerate(racket):
        following = racket[i + 1] if i + 1 < len(racket) else None
        soon = following is not None and following[4] - hit_ms <= RALLY_GAP_S * 1000.0
        # Any hit soon after ends the flight, one that looks like a serve too: a flight still up
        # at that hit was played, and one on the floor by then keeps its landing. So does a hit
        # heard after it was last seen, with nothing seen of what that hit sent off.
        last_seen_ms = float(times[shot_flights[j][3][-1]])
        ending = [
            replied(j, fit, hit_ms, hitter, None if following is None else hits[following[1]].frame),
            next((t for t in heard_ms if last_seen_ms < t <= hit_ms + RALLY_GAP_S * 1000.0), None),
            following[4] if soon else None,
        ]
        ends_ms = min((t for t in ending if t is not None), default=None)
        still_up = bool(shots) and shots[-1].landing is None and hit_ms - shots[-1].hit_ms <= RALLY_GAP_S * 1000.0
        serve = hits[n].evidence.endswith("serve") and not still_up
        shots.append(followed(j, fit, shifted, hit_ms, timing_sigma, hitter, serve, ends_ms, following[4] if soon and following[6] != hitter else None))
        made.append((j, fit, shifted, hit_ms, timing_sigma, hitter, serve))
    hits_ms = [hit.time_ms for hit in hits]
    end = _last_of_rally(shots, hits_ms)
    if end is None:
        return shots
    if shots[end].landing is None:
        # Nothing after it was a reply (a flight that is no shot, or one from beyond a net it
        # never crossed): it is followed on to where it came down, unless it was played back,
        # which one that met the net below the tape was not.
        j, fit, shifted, hit_ms, timing_sigma, hitter, serve = made[end]
        back_ms = None if _surely_into_the_net(shots[end]) else replied(j, fit, hit_ms, hitter)
        shots[end] = followed(j, fit, shifted, hit_ms, timing_sigma, hitter, serve, back_ms)
    # Before the end the shuttle was played on, so none of those shots landed; nor did the last
    # one found when the rally went on without any more shots being made out, or when it may be
    # the shuttle sent back, which says nothing of the rally.
    return [
        replace(shot, landing=None) if i < end or _went_on(shot, hits_ms) or _may_be_sent_back(shots, i, hits_ms) else shot
        for i, shot in enumerate(shots[: end + 1])
    ]


def _not_to_be_called(landing: Landing, rms_px: float, jitter: float) -> bool:
    """Whether a landing says too little for a call: one flight does not explain what was seen,
    or it could be almost anywhere."""
    return rms_px > EXPLAINED_RMS * jitter or max(landing.covariance[0][0], landing.covariance[1][1]) > LOST_LANDING_M**2


def _lying_elsewhere(camera, pixel, down: np.ndarray) -> bool:
    """Whether a sighting after a flight came down at `down` cannot be the shuttle lying there:
    on the floor, it is further from there than any landing is called with, or its ray never
    meets the floor at all."""
    floor = camera.pixel_to_plane(np.asarray(pixel, dtype=float)[None], z=LYING_HEIGHT_M)[0]
    return not np.all(np.isfinite(floor)) or float(np.hypot(*(floor - down))) > LOST_LANDING_M


def _may_be_sent_back(shots: list[ShotFacts], i: int, hits_ms: list[float]) -> bool:
    """Whether shot i may be the shuttle sent back after an end that was not seen: it is no serve
    and nothing ties it to the shot before, there being none, or that one being from the same
    half (a hit, or the end, was missed), or hits that made no shot lying between them."""
    if shots[i].serve:
        return False
    if i == 0 or shots[i - 1].hitter == shots[i].hitter:
        return True
    return any(shots[i - 1].hit_ms + LANDED_BEFORE_NEXT_MS < t < shots[i].hit_ms - LANDED_BEFORE_NEXT_MS for t in hits_ms)


def _went_on(shot: ShotFacts, hits_ms: list[float]) -> bool:
    """Whether hits kept coming after this shot, one soon after another, more of them than a
    rally's end leaves behind."""
    last_ms, count = shot.hit_ms + LANDED_BEFORE_NEXT_MS, 0
    for time_ms in hits_ms:
        if time_ms > last_ms and time_ms - last_ms > RALLY_GAP_S * 1000.0:
            break
        if time_ms > last_ms:
            last_ms, count = time_ms, count + 1
    return count > HITS_AFTER_THE_END


def _last_of_rally(shots: list[ShotFacts], hits_ms: list[float] = ()) -> int | None:
    """The rally's last shot: the first that came down, unless it got over the net and its own
    hitter played again soon after (the other player's hit in between was missed), or the hits
    went on; or the first that the next could not have replied to: it never reached the net, or
    surely met it below the tape, and the next was hit from the other side; it never reached the
    net and the next came from its own side later than any shot takes to reach it (the shuttle
    stayed on this side); or the next came too long after, unless hits found in between, each
    soon after the last, say the rally went on (they made no shots of their own);
    otherwise the last one."""
    for i, shot in enumerate(shots):
        after = shots[i + 1] if i + 1 < len(shots) else None
        if shot.landing is not None:
            played_on = (
                after is not None and not after.serve and after.hitter == shot.hitter
                and after.hit_ms - shot.hit_ms <= RALLY_GAP_S * 1000.0 and shot.landing.p_over_net > 1.0 - CALL_CONFIDENCE
            )
            if not played_on and not _went_on(shot, hits_ms):
                return i
        elif after is not None:
            gap_ms = after.hit_ms - shot.hit_ms
            short = shot.net is None or _surely_into_the_net(shot)
            if (short and after.hitter != shot.hitter) or (shot.net is None and gap_ms > TO_THE_NET_S * 1000.0) or (gap_ms > RALLY_GAP_S * 1000.0 and not _went_on(shot, hits_ms)):
                return i
    return len(shots) - 1 if shots else None


def _surely_into_the_net(shot: ShotFacts) -> bool:
    """Whether the shot met the net below the tape so surely that a hit from the other side, which
    says it crossed, was after the rally: nobody there can have answered it."""
    if shot.net is None or shot.seen_over:
        return False
    clearance = shot.net.clearance_m
    return clearance.value < -INTO_THE_NET_SIGMAS * max(clearance.sigma, 1e-6)


def _played_again(fit: FlightFit, hit_ms: float, hitter: str, seen: FlightFit | None, seen_ms: float) -> bool:
    """Whether a flight first seen at `seen_ms` can be this shot's shuttle played back by the
    other player: this flight had crossed the net by then, and that one starts beyond it, where a
    racket can be, leaving back towards the hitter faster than a soft net shot. The shuttle lying
    on the floor, a player carrying it, or someone in white behind the court is none of these."""
    if seen is None:
        return False
    side = 1.0 if hitter == "near" else -1.0  # towards the receiver
    flown = fit.positions_at(np.linspace(hit_ms, seen_ms, 60))
    at = seen.position_at(seen_ms)
    leaving = (seen.position_at(seen_ms + 20.0) - at) / 0.02
    return bool(
        np.any(side * (flown[:, 1] - NET_Y_M) > 0)
        and side * (at[1] - NET_Y_M) > 0
        and _plausible_contact(at, _spread(seen, seen_ms))
        and side * leaving[1] <= -MIN_BACK_M_S
        and np.linalg.norm(leaving) >= MIN_LAUNCH_M_S
    )


def _own_shot_still_coming(fit: FlightFit, hitter: str, next_hitter: str, next_ms: float) -> bool:
    """Whether a hit from `next_hitter`'s side at `next_ms` comes while `hitter`'s own shot (its
    flight `fit`) is still up and short of the net. A player cannot play their own shot again
    before it has crossed, so one of the two hits is no racket's: the shuttle meeting the net,
    or a kink seen in one flight."""
    if next_hitter != hitter or next_ms - fit.start_ms > TO_THE_NET_S * 1000.0:
        return False
    _, y, z = fit.position_at(next_ms)
    return z > 0.0 and (y - NET_Y_M) * (1.0 if hitter == "near" else -1.0) < 0.0


def _a_shot(facts: ShotFacts) -> bool:
    """Whether a racket could have sent the shuttle off like this: towards the net (every shot
    must cross it) and faster than a soft net shot, staying up long enough, and, when it never
    reached the net, coming down near it and soon. A split in the middle of a flight, a white
    object drifting near the floor, or the shuttle meeting the floor is none of these."""
    if facts.speed_m_s.value < MIN_LAUNCH_M_S or len(facts.path) < 2:
        return False
    if facts.landing is not None and facts.flight_ms < MIN_FLIGHT_MS:
        return False
    if facts.net is None and facts.landing is not None and (abs(facts.landing.point[1] - NET_Y_M) > SHORT_OF_NET_M or facts.flight_ms > TO_THE_NET_S * 1000.0):
        return False
    (_, _, y0, _), (_, _, y1, _) = facts.path[:2]
    return (y1 - y0) * (NET_Y_M - facts.contact[1]) > 0


def _with_drag(facts: ShotFacts, shifted: ShotFacts, court: str) -> ShotFacts:
    """A shot's facts with the change one standard deviation of drag makes added to their spread."""

    def widened(a: Estimate, b: Estimate) -> Estimate:
        return Estimate(a.value, float(np.hypot(a.sigma, b.value - a.value)))

    net = facts.net
    if net is not None and shifted.net is not None:
        net = NetCrossing(net.x_m, widened(net.height_m, shifted.net.height_m), widened(net.clearance_m, shifted.net.clearance_m))
    landing = facts.landing
    if landing is not None and shifted.landing is not None:
        change = np.asarray(shifted.landing.point) - np.asarray(landing.point)
        covariance = np.asarray(landing.covariance) + np.outer(change, change)
        landing = replace(landing, covariance=tuple(tuple(float(c) for c in row) for row in covariance))
    contact_change = np.asarray(shifted.contact) - np.asarray(facts.contact)
    launch_change = np.concatenate([contact_change, np.subtract(shifted.velocity, facts.velocity)])
    widened_facts = replace(
        facts,
        launch_covariance=_rows(np.asarray(facts.launch_covariance) + np.outer(launch_change, launch_change)),
        contact_sigma=tuple(float(s) for s in np.hypot(facts.contact_sigma, contact_change)),
        speed_m_s=widened(facts.speed_m_s, shifted.speed_m_s),
        elevation_deg=widened(facts.elevation_deg, shifted.elevation_deg),
        apex_m=widened(facts.apex_m, shifted.apex_m),
        net=net,
        landing=landing,
    )
    return _judged(widened_facts, court)


def _timing_sigma(hit: Hit, times: np.ndarray, offset_measured: bool) -> float:
    """How surely a hit the rally fit's meetings do not time (a serve, a hit between flights it
    did not join) is timed, one standard deviation: by its sound, as closely as the clip's sounds
    agree on the audio's offset; otherwise only to somewhere in the frame before it was first
    seen, or between its first sighting and the earlier time it was given (by a sound with no
    measured offset, or by where flights that were not joined met)."""
    if hit.heard_ms is not None and offset_measured:
        return OFFSET_AGREEMENT_MS / math.sqrt(12.0)
    frame_ms = float(np.median(np.diff(times))) if len(times) > 1 else 0.0
    return max(frame_ms, float(times[hit.frame]) - hit.time_ms) / math.sqrt(12.0)


def _with_timing(facts: ShotFacts, fit: FlightFit, timing_sigma: float, court: str) -> ShotFacts:
    """A shot's contact and launch speed with the uncertainty of when exactly it was hit: the
    shuttle covers speed x time and sheds speed to drag meanwhile."""
    if timing_sigma <= 0:
        return facts
    seconds = timing_sigma / 1000.0
    speed = facts.speed_m_s.value
    deceleration = GRAVITY * (speed / fit.terminal_velocity) ** 2
    if len(facts.path) >= 2:  # each axis moves by its own speed
        (t0, *a), (t1, *b) = facts.path[:2]
        velocity = np.abs(np.subtract(b, a)) / max((t1 - t0) / 1000.0, 1e-6)
    else:
        velocity = np.full(3, speed)
    # The whole launch moves together: the contact along the flight, the velocity by gravity and drag.
    v = np.asarray(facts.velocity)
    move = np.concatenate([v, -GRAVITY / fit.terminal_velocity**2 * np.linalg.norm(v) * v - [0.0, 0.0, fit.gravity]]) * seconds
    return _judged(replace(
        facts,
        launch_covariance=_rows(np.asarray(facts.launch_covariance) + np.outer(move, move)),
        contact_sigma=tuple(float(s) for s in np.hypot(facts.contact_sigma, velocity * seconds)),
        speed_m_s=Estimate(speed, float(np.hypot(facts.speed_m_s.sigma, deceleration * seconds))),
    ), court)
