"""Evaluation-only gait measurements from the flat-floor MuJoCo model."""

from __future__ import annotations

import math
from typing import Any

import mujoco
import numpy as np

from .trajectories import CRAWL_CENTERS, TROT_CENTERS


LEGS = ("FL", "FR", "RL", "RR")
PEAK_BAND_MM = (10.0, 20.0, 25.0)
PEAK_BAND_M = tuple(mm / 1000.0 for mm in PEAK_BAND_MM)
CLEARANCE_REF_Z_M = 0.0075
LOAD_THRESHOLD_N = 0.05
CHATTER_MAX_S = 0.0185


def _stats(vals: list[float]) -> dict[str, float | None]:
    if not vals:
        return {"min": None, "median": None, "p95": None, "max": None}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "min": round(float(np.min(arr)), 2),
        "median": round(float(np.median(arr)), 2),
        "p95": round(float(np.percentile(arr, 95)), 2),
        "max": round(float(np.max(arr)), 2),
    }


class LegEvents:
    """Tracks swing clearance peaks, loaded contact slip, site slide, and cycle integrity for one leg."""

    def __init__(self, retain: bool = False) -> None:
        self.retain = bool(retain)
        self.events: list[dict[str, Any]] | None = [] if retain else None
        self.samples: list[dict[str, Any]] | None = [] if retain else None
        self.raw_transitions: list[dict[str, Any]] | None = [] if retain else None

        # Cycle tracking (local_phase in [0, 1), 0.0 = mid-stance, 0.5 = mid-swing)
        self.last_phase: float | None = None
        self.full_cycle = False
        self.airborne = False
        self.planted = False
        self._liftoffs_in_cycle = 0
        self.missed = 0
        self.no_stance = 0
        self.repeated_contacts = 0

        # Raw contact state for transition & chatter duration measurement
        self._raw_loaded: bool | None = None
        self._raw_seg_dur = 0.0
        self._raw_started = False
        self.raw_transition_count = 0
        self.chatter_count = 0
        self.chatter_max_ms = 0.0

        # Debounced/chatter-merged segment state
        self._cur_loaded: bool | None = None
        self._cur_started = False
        self._cur_dur = 0.0
        self._cur_peak = 0.0
        self._cur_slip = 0.0
        self._cur_site_slide = 0.0
        self._cur_load_sum = 0.0

        self._pend_active = False
        self._pend_loaded = False
        self._pend_dur = 0.0
        self._pend_peak = 0.0
        self._pend_slip = 0.0
        self._pend_site_slide = 0.0
        self._pend_load_sum = 0.0

        self._prev_loaded_xy: tuple[float, float] | None = None

        # Completed event statistics (incomplete boundary events excluded)
        self.swings = 0
        self.stances = 0
        self.outside = 0
        self.boundary_events = 0
        self.last_peak: float | None = None
        self.last_slip: float | None = None
        self.last_site_slide: float | None = None

        self.swing_peaks_mm: list[float] = []
        self.stance_slips_mm: list[float] = []
        self.stance_site_slides_mm: list[float] = []
        self.stance_durations_s: list[float] = []
        self.stance_loads_n: list[float] = []

    def _emit_completed(
        self,
        time: float,
        was_loaded: bool,
        dur: float,
        peak: float,
        slip: float,
        site_slide: float,
        load_sum: float,
    ) -> None:
        if was_loaded:
            mean_load = load_sum / max(1e-9, dur)
            self.stances += 1
            self.last_slip = round(slip, 3)
            self.last_site_slide = round(site_slide, 3)
            self.stance_slips_mm.append(float(slip))
            self.stance_site_slides_mm.append(float(site_slide))
            self.stance_durations_s.append(float(dur))
            self.stance_loads_n.append(float(mean_load))
            if self.events is not None:
                self.events.append(
                    {
                        "type": "stance",
                        "end_s": time,
                        "duration_s": dur,
                        "stance_slip_mm": slip,
                        "site_slide_mm": site_slide,
                        "mean_load_n": mean_load,
                    }
                )
        else:
            self.swings += 1
            self.last_peak = round(peak, 2)
            self.swing_peaks_mm.append(float(peak))
            self.outside += int(not (PEAK_BAND_MM[0] <= peak <= PEAK_BAND_MM[2]))
            if self.events is not None:
                self.events.append(
                    {
                        "type": "swing",
                        "end_s": time,
                        "duration_s": dur,
                        "swing_peak_mm": peak,
                    }
                )

    def _clear_pending(self) -> None:
        self._pend_active = False
        self._pend_dur = 0.0
        self._pend_peak = 0.0
        self._pend_slip = 0.0
        self._pend_site_slide = 0.0
        self._pend_load_sum = 0.0

    def close_boundary(self) -> None:
        """Close any in-progress segment or pending chatter at start/end/regime boundary."""
        if self._cur_loaded is not None and (self._cur_dur > 0.0 or self._pend_active):
            self.boundary_events += 1
        if self._pend_active and self._pend_dur <= CHATTER_MAX_S:
            # Measure unresolved tail blip without emitting incomplete swing/stance stats
            self._clear_pending()
        self._cur_loaded = None
        self._cur_started = False
        self._cur_dur = 0.0
        self._cur_peak = 0.0
        self._cur_slip = 0.0
        self._cur_site_slide = 0.0
        self._cur_load_sum = 0.0
        self._clear_pending()
        self._raw_loaded = None
        self._raw_seg_dur = 0.0
        self._raw_started = False
        self._prev_loaded_xy = None
        self.last_phase = None
        self.full_cycle = False
        self.airborne = False
        self.planted = False
        self._liftoffs_in_cycle = 0

    def sample(
        self,
        time: float,
        dt: float,
        phase: float,
        loaded: bool,
        clear_mm: float,
        slip_mm: float,
        force: float,
        *,
        foot_xy: tuple[float, float] = (0.0, 0.0),
        touch: float | None = None,
    ) -> None:
        if self.samples is not None:
            self.samples.append(
                {
                    "time_s": float(time),
                    "phase": float(phase),
                    "clear_mm": float(clear_mm),
                    "foot_x": float(foot_xy[0]),
                    "foot_y": float(foot_xy[1]),
                    "touch": float(force if touch is None else touch),
                    "load_n": float(force),
                    "loaded": bool(loaded),
                    "slip_mm": float(slip_mm),
                }
            )

        # Horizontal foot-site travel between consecutive in-contact samples
        site_step_mm = 0.0
        if loaded:
            if self._prev_loaded_xy is not None:
                site_step_mm = math.hypot(
                    foot_xy[0] - self._prev_loaded_xy[0],
                    foot_xy[1] - self._prev_loaded_xy[1],
                ) * 1000.0
            self._prev_loaded_xy = foot_xy
        else:
            self._prev_loaded_xy = None

        # Cycle boundary detection (phase wraps once per gait cycle at mid-stance)
        if self.last_phase is not None and phase < self.last_phase:
            if self.full_cycle:
                self.missed += int(not self.airborne)
                self.no_stance += int(not self.planted)
                if self._liftoffs_in_cycle > 1:
                    self.repeated_contacts += 1
            self.full_cycle = True
            self.airborne = False
            self.planted = False
            self._liftoffs_in_cycle = 0
        self.last_phase = phase

        # Track raw transitions and measure brief chatter durations before merging
        if self._raw_loaded is not None and self._raw_loaded != loaded:
            self.raw_transition_count += 1
            if self._raw_started and self._raw_seg_dur <= CHATTER_MAX_S:
                self.chatter_count += 1
                self.chatter_max_ms = max(self.chatter_max_ms, self._raw_seg_dur * 1000.0)
            if self.raw_transitions is not None:
                self.raw_transitions.append(
                    {
                        "time_s": float(time),
                        "phase": float(phase),
                        "to_loaded": bool(loaded),
                        "prev_duration_s": float(self._raw_seg_dur),
                        "touch": float(force if touch is None else touch),
                    }
                )
            self._raw_started = True
            self._raw_seg_dur = 0.0
        self._raw_loaded = loaded
        self._raw_seg_dur += dt

        # Debounce/merge segments <= CHATTER_MAX_S into the surrounding segment
        if self._cur_loaded is None:
            self._cur_loaded = loaded
            self._cur_started = False

        if loaded == self._cur_loaded:
            if self._pend_active:
                # Pending state reverted within CHATTER_MAX_S -> merge into current segment
                self._cur_dur += self._pend_dur
                self._cur_peak = max(self._cur_peak, self._pend_peak)
                self._cur_slip += self._pend_slip
                self._cur_site_slide += self._pend_site_slide
                self._cur_load_sum += self._pend_load_sum
                self._clear_pending()
            self._cur_dur += dt
            if loaded:
                self._cur_slip += slip_mm
                self._cur_site_slide += site_step_mm
                self._cur_load_sum += force * dt
            else:
                self._cur_peak = max(self._cur_peak, clear_mm)
        else:
            if not self._pend_active:
                self._pend_active = True
                self._pend_loaded = loaded
                self._pend_dur = 0.0
                self._pend_peak = 0.0
                self._pend_slip = 0.0
                self._pend_site_slide = 0.0
                self._pend_load_sum = 0.0
            self._pend_dur += dt
            if loaded:
                self._pend_slip += slip_mm
                self._pend_site_slide += site_step_mm
                self._pend_load_sum += force * dt
            else:
                self._pend_peak = max(self._pend_peak, clear_mm)

            if self._pend_dur > CHATTER_MAX_S:
                # Confirmed real transition
                if self._cur_started:
                    self._emit_completed(
                        time,
                        self._cur_loaded,
                        self._cur_dur,
                        self._cur_peak,
                        self._cur_slip,
                        self._cur_site_slide,
                        self._cur_load_sum,
                    )
                else:
                    self.boundary_events += 1
                if self._cur_loaded and not self._pend_loaded:
                    self._liftoffs_in_cycle += 1
                self._cur_loaded = self._pend_loaded
                self._cur_started = True
                self._cur_dur = self._pend_dur
                self._cur_peak = self._pend_peak
                self._cur_slip = self._pend_slip
                self._cur_site_slide = self._pend_site_slide
                self._cur_load_sum = self._pend_load_sum
                self._clear_pending()

        # Cycle airborne/planted flags track confirmed state (plus raw at first sample)
        eff_loaded = self._cur_loaded
        self.airborne |= not eff_loaded
        self.planted |= eff_loaded

    def snapshot(self) -> dict[str, Any]:
        pk_stats = _stats(self.swing_peaks_mm)
        sl_stats = _stats(self.stance_slips_mm)
        ss_stats = _stats(self.stance_site_slides_mm)
        dur_stats = _stats([d * 1000.0 for d in self.stance_durations_s])
        load_stats = _stats(self.stance_loads_n)
        return {
            "peak_mm": self.last_peak,
            "peak_min_mm": pk_stats["min"],
            "peak_median_mm": pk_stats["median"],
            "peak_max_mm": pk_stats["max"],
            "slip_mm": self.last_slip,
            "slip_median_mm": sl_stats["median"],
            "slip_p95_mm": sl_stats["p95"],
            "slip_worst_mm": sl_stats["max"],
            "site_slide_mm": self.last_site_slide,
            "site_slide_median_mm": ss_stats["median"],
            "site_slide_p95_mm": ss_stats["p95"],
            "site_slide_worst_mm": ss_stats["max"],
            "stance_dur_median_ms": dur_stats["median"],
            "stance_load_median_n": load_stats["median"],
            "swings": self.swings,
            "stances": self.stances,
            "outside": self.outside,
            "missed": self.missed,
            "no_stance": self.no_stance,
            "repeated_contacts": self.repeated_contacts,
            "chatter_count": self.chatter_count,
            "chatter_max_ms": round(self.chatter_max_ms, 2),
            "raw_transitions": self.raw_transition_count,
            "boundary_events": self.boundary_events,
        }


class GaitMonitor:
    """Physics-substep MuJoCo observer computing per-leg swing peaks and contact slip."""

    def __init__(self, env: Any, retain: bool = False) -> None:
        self.retain = bool(retain)
        self.geom_leg = {env.model.geom(name + "_foot").id: i for i, name in enumerate(LEGS)}
        self.jac = np.zeros((3, env.model.nv), dtype=np.float64)
        self.force = np.zeros(6, dtype=np.float64)
        self.legs = [LegEvents(self.retain) for _ in LEGS]
        self.regime: str | None = None
        self.reset()

    def reset(self) -> None:
        self.legs = [LegEvents(self.retain) for _ in LEGS]
        self.regime = None

    def finalize(self) -> None:
        """Close any trailing boundary events at the end of a run."""
        for leg in self.legs:
            leg.close_boundary()

    def __call__(self, env: Any, substep: int) -> None:
        hz = float(env._eff_gait_hz)
        regime = "rest" if hz == 0.0 else ("crawl" if hz < 0.80 else "trot")
        if regime != self.regime:
            # An interrupted swing/stance at a gait transition is a boundary event.
            for leg in self.legs:
                leg.close_boundary()
            self.regime = regime
        if hz == 0.0:
            return

        model, data = env.model, env.data
        dt = float(model.opt.timestep)
        loads = [0.0] * 4
        slip = [0.0] * 4
        for j in range(data.ncon):
            contact = data.contact[j]
            if env._floor_geom_id not in (contact.geom1, contact.geom2):
                continue
            geom = contact.geom2 if contact.geom1 == env._floor_geom_id else contact.geom1
            leg = self.geom_leg.get(geom)
            if leg is None:
                continue
            mujoco.mj_contactForce(model, data, j, self.force)
            fn = float(self.force[0])
            if fn <= LOAD_THRESHOLD_N:
                continue
            loads[leg] += fn
            mujoco.mj_jac(model, data, self.jac, None, contact.pos, model.geom_bodyid[geom])
            velocity = self.jac @ data.qvel
            tangent = contact.frame.reshape(3, 3)[1:] @ velocity
            slip[leg] += math.hypot(float(tangent[0]), float(tangent[1])) * dt * 1000.0

        centers = CRAWL_CENTERS if hz < 0.80 else TROT_CENTERS
        phase = env._gait_phase / math.tau + (substep + 1) * dt * hz
        for i, leg in enumerate(self.legs):
            spos = data.site_xpos[env._foot_site_ids[i]]
            touch_val = float(data.sensordata[env._touch_adrs[i]])
            in_contact = touch_val > LOAD_THRESHOLD_N or loads[i] > LOAD_THRESHOLD_N
            clear_mm = max(0.0, float(spos[2]) - CLEARANCE_REF_Z_M) * 1000.0
            eff_force = max(loads[i], touch_val) if in_contact else 0.0
            leg.sample(
                float(data.time),
                dt,
                (phase - float(centers[i]) + 0.5) % 1.0,
                in_contact,
                clear_mm,
                slip[i] if in_contact else 0.0,
                eff_force,
                foot_xy=(float(spos[0]), float(spos[1])),
                touch=touch_val,
            )

    def snapshot(self) -> list[dict[str, Any]]:
        return [leg.snapshot() for leg in self.legs]

    def summary(self, *, moving: bool = True, fell: bool = False) -> dict[str, Any]:
        """Return aggregate pass/fail and per-leg swing & stance metrics."""
        per_leg = self.snapshot()
        total_swings = sum(l["swings"] for l in per_leg)
        total_outside = sum(l["outside"] for l in per_leg)
        total_missed = sum(l["missed"] for l in per_leg)
        total_no_stance = sum(l["no_stance"] for l in per_leg)
        total_repeated = sum(l["repeated_contacts"] for l in per_leg)
        total_chatter = sum(l["chatter_count"] for l in per_leg)
        total_boundary = sum(l["boundary_events"] for l in per_leg)

        slip_medians = [l["slip_median_mm"] for l in per_leg if l["slip_median_mm"] is not None]
        slip_worsts = [l["slip_worst_mm"] for l in per_leg if l["slip_worst_mm"] is not None]
        site_worsts = [l["site_slide_worst_mm"] for l in per_leg if l["site_slide_worst_mm"] is not None]
        peak_mins = [l["peak_min_mm"] for l in per_leg if l["peak_min_mm"] is not None]
        peak_maxs = [l["peak_max_mm"] for l in per_leg if l["peak_max_mm"] is not None]

        if moving:
            passes = (
                not fell
                and all(l["swings"] > 0 for l in per_leg)
                and total_outside == 0
                and total_missed == 0
                and total_no_stance == 0
            )
        else:
            passes = not fell

        return {
            "passes": passes,
            "fell": fell,
            "total_swings": total_swings,
            "outside_band": total_outside,
            "missed_swings": total_missed,
            "no_stance": total_no_stance,
            "repeated_contacts": total_repeated,
            "chatter_count": total_chatter,
            "boundary_events": total_boundary,
            "peak_min_mm": min(peak_mins) if peak_mins else None,
            "peak_max_mm": max(peak_maxs) if peak_maxs else None,
            "slip_median_mm": round(float(np.median(slip_medians)), 2) if slip_medians else None,
            "slip_worst_mm": max(slip_worsts) if slip_worsts else None,
            "site_slide_worst_mm": max(site_worsts) if site_worsts else None,
            "legs": per_leg,
        }
