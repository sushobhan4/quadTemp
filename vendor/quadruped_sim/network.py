"""Safe NEAT feed-forward network builder that prevents dangling dead nodes from dropping outputs."""

from __future__ import annotations

import math
from pathlib import Path
import neat
from neat.graphs import required_for_output
import numpy as np

from quadruped_sim.stance import REST_DEADBAND, planted_rest_action


_OBS_MIRROR_PERM_BASE = np.array(
    [
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9,
        13, 14, 15,  # FR -> FL
        10, 11, 12,  # FL -> FR
        19, 20, 21,  # RR -> RL
        16, 17, 18,  # RL -> RR
        22, 23,
        24, 25, 26, 27, 28, 29,
        30,  # cmd_z -> cmd_z
        31,  # norm_gait_hz -> norm_gait_hz
    ],
    dtype=np.intp,
)
_OBS_MIRROR_SIGN_BASE = np.array(
    [
        +1.0,  # cmd_vx
        -1.0,  # cmd_vy
        -1.0,  # cmd_yaw
        -1.0,  # roll
        +1.0,  # pitch
        -1.0,  # gyro_x
        +1.0,  # gyro_y
        -1.0,  # gyro_z
        -1.0,  # sin_clk (half-cycle gait shift)
        -1.0,  # cos_clk (half-cycle gait shift)
        -1.0, +1.0, +1.0,  # prev_FL <- mirrored FR (coxa flips sign)
        -1.0, +1.0, +1.0,  # prev_FR <- mirrored FL (coxa flips sign)
        -1.0, +1.0, +1.0,  # prev_RL <- mirrored RR (coxa flips sign)
        -1.0, +1.0, +1.0,  # prev_RR <- mirrored RL (coxa flips sign)
        -1.0,  # yaw_err
        -1.0,  # int_yaw_err
        -1.0, -1.0,  # vx_sin, vx_cos (+1 * -1)
        +1.0, +1.0,  # vy_sin, vy_cos (-1 * -1)
        +1.0, +1.0,  # yaw_sin, yaw_cos (-1 * -1)
        +1.0,  # cmd_z (bilateral-symmetric chassis height command)
        +1.0,  # norm_gait_hz (bilateral-symmetric normalized gait frequency)
    ],
    dtype=np.float64,
)

_ACT_MIRROR_PERM = np.array([3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8], dtype=np.intp)
_ACT_MIRROR_SIGN = np.array(
    [-1.0, +1.0, +1.0, -1.0, +1.0, +1.0, -1.0, +1.0, +1.0, -1.0, +1.0, +1.0],
    dtype=np.float64,
)


def mirror_obs(obs: np.ndarray) -> np.ndarray:
    """Reflect an observation across the sagittal XZ plane and advance clock by pi."""
    arr = np.asarray(obs, dtype=np.float64)
    n = len(arr)
    perm = _OBS_MIRROR_PERM_BASE[:n]
    sign = _OBS_MIRROR_SIGN_BASE[:n]
    return arr[perm] * sign


def mirror_action(action: np.ndarray) -> np.ndarray:
    """Reflect a 12-DOF action vector across the sagittal XZ plane (swaps L/R, flips coxa)."""
    arr = np.asarray(action, dtype=np.float64)
    return arr[_ACT_MIRROR_PERM] * _ACT_MIRROR_SIGN


def mirror_nano_payload(payload: dict) -> dict:
    """Reflect an asymmetric NanoCpgMlpPolicy payload across the sagittal XZ plane.

    Permutes/flips input weights (obs_dim) and output weights/biases (12-DOF) so
    a policy trained on e.g. `right` executes identically on `left` with zero overhead.
    """
    mir = dict(payload)
    weights = [np.array(w, dtype=np.float32, copy=True) for w in payload["weights"]]
    biases = [np.array(b, dtype=np.float32, copy=True) for b in payload["biases"]]
    obs_dim = int(payload.get("obs_dim", weights[0].shape[0]))
    perm = _OBS_MIRROR_PERM_BASE[:obs_dim]
    sign = _OBS_MIRROR_SIGN_BASE[:obs_dim].astype(np.float32)
    weights[0] = (weights[0][perm, :] * sign[:, None]).astype(np.float32)
    act_sign = _ACT_MIRROR_SIGN.astype(np.float32)
    weights[-1] = (weights[-1][:, _ACT_MIRROR_PERM] * act_sign[None, :]).astype(np.float32)
    biases[-1] = (biases[-1][_ACT_MIRROR_PERM] * act_sign).astype(np.float32)
    mir["weights"] = weights
    mir["biases"] = biases
    return mir


class FastFeedForwardNetwork:
    """NumPy-compiled topological layer evaluator equivalent to neat-python FeedForwardNetwork."""

    def __init__(
        self,
        input_keys: list[int],
        output_keys: list[int],
        total_nodes: int,
        layers: list[tuple[int, int, np.ndarray, np.ndarray, np.ndarray]],
        output_indices: np.ndarray,
        direct_only: bool = False,
    ):
        self.input_nodes = input_keys
        self.output_nodes = output_keys
        self._n_in = len(input_keys)
        self._n_out = len(output_keys)
        self._layers = layers
        self._out_idx = output_indices
        self._direct_only = direct_only
        self._state1 = np.zeros((1, total_nodes), dtype=np.float64)
        self._state2 = np.zeros((2, total_nodes), dtype=np.float64)
        self._sym_out = np.empty(self._n_out, dtype=np.float64)
        self._direct_out2 = np.empty((2, self._n_out), dtype=np.float64)
        self._x64 = np.empty(self._n_in, dtype=np.float64)
        if direct_only:
            _, _, _src_idx, w_t, b_eff = layers[0]
            perm = _OBS_MIRROR_PERM_BASE[: self._n_in]
            sign = _OBS_MIRROR_SIGN_BASE[: self._n_in]
            w_mir = np.zeros_like(w_t)
            np.add.at(w_mir, perm, w_t * sign[:, None])
            self._direct_w_both = np.ascontiguousarray(np.hstack([w_t, w_mir]))
            self._direct_b_both = np.ascontiguousarray(np.concatenate([b_eff, b_eff]))
            self._direct_buf24 = np.empty(2 * self._n_out, dtype=np.float64)
        else:
            self._direct_w_both = None
            self._direct_b_both = None
            self._direct_buf24 = None

    def _eval_batch(self, state: np.ndarray) -> np.ndarray:
        if self._direct_only:
            _, _, _src_idx, w_t, b_eff = self._layers[0]
            if state.shape[0] == 2:
                out = self._direct_out2
                np.matmul(state[:, : self._n_in], w_t, out=out)
            else:
                out = state[:, : self._n_in] @ w_t
            out += b_eff
            np.tanh(out, out=out)
            return out
        for dst_start, dst_end, src_idx, w_t, b_eff in self._layers:
            buf = state[:, src_idx] @ w_t
            buf += b_eff
            np.tanh(buf, out=buf)
            state[:, dst_start:dst_end] = buf
        return state[:, self._out_idx]

    def activate(self, inputs) -> list[float]:
        arr = np.asarray(inputs, dtype=np.float64)
        self._state1[0, : self._n_in] = arr[: self._n_in]
        out = self._eval_batch(self._state1)
        return out[0].tolist()

    def activate_symmetric(self, x, perm: np.ndarray, sign: np.ndarray) -> np.ndarray:
        n_in = self._n_in
        if self._direct_only and len(perm) == n_in:
            x64 = self._x64
            x64[:] = x[:n_in]
            buf = self._direct_buf24
            np.dot(x64, self._direct_w_both, out=buf)
            buf += self._direct_b_both
            np.tanh(buf, out=buf)
            n_out = self._n_out
            sym = self._sym_out
            buf[n_out:].take(_ACT_MIRROR_PERM, out=sym)
            sym *= _ACT_MIRROR_SIGN
            sym += buf[:n_out]
            sym *= 0.5
            return sym
        s = self._state2
        x64 = self._x64
        x64[:] = x[:n_in]
        s[0, :n_in] = x64
        x64.take(perm, out=s[1, :n_in])
        s[1, :n_in] *= sign
        out = self._eval_batch(s)
        y0 = out[0]
        y1 = out[1]
        sym = self._sym_out
        y1.take(_ACT_MIRROR_PERM, out=sym)
        sym *= _ACT_MIRROR_SIGN
        sym += y0
        sym *= 0.5
        return sym


class SymmetricQuadrupedPolicy:
    """Enforces exact left/right half-period spatio-temporal gait equivariance.

    Evaluates 0.5 * (net(s) + mirror_action(net(mirror_obs(s)))) so zero-error
    walking is guaranteed left/right balanced without sideways crabbing, while
    preserving full antisymmetric response to yaw_err, int_yaw_err, roll, and steering.
    """

    def __init__(self, net: neat.nn.FeedForwardNetwork | FastFeedForwardNetwork):
        self.net = net
        self.input_nodes = net.input_nodes
        self.output_nodes = net.output_nodes
        self._n_in = len(net.input_nodes)
        self._perm = _OBS_MIRROR_PERM_BASE[: self._n_in]
        self._sign = _OBS_MIRROR_SIGN_BASE[: self._n_in]
        self._is_fast = isinstance(net, FastFeedForwardNetwork)

    def activate(self, inputs) -> np.ndarray | list[float]:
        if self._is_fast:
            return self.net.activate_symmetric(inputs, self._perm, self._sign)
        arr = np.asarray(inputs, dtype=np.float64)
        x = arr[: self._n_in]
        y_direct = np.asarray(self.net.activate(x), dtype=np.float64)
        y_mirror = mirror_action(self.net.activate(mirror_obs(x)))
        return (0.5 * (y_direct + y_mirror)).tolist()


def _extract_dag_layers(genome: neat.DefaultGenome, config: neat.Config):
    """Prune unreachable edges and break accidental cycles into topological node layers."""
    input_keys = list(config.genome_config.input_keys)
    output_keys = list(config.genome_config.output_keys)
    output_set = set(output_keys)
    enabled = [cg.key for cg in genome.connections.values() if cg.enabled and cg.key[0] not in output_set]

    reachable = set(input_keys)
    changed = True
    while changed:
        changed = False
        for src, dst in enabled:
            if src in reachable and dst not in reachable:
                reachable.add(dst)
                changed = True

    valid_conns = [(src, dst) for (src, dst) in enabled if src in reachable]
    required = required_for_output(input_keys, output_keys, valid_conns)
    layers: list[set[int]] = []
    seen = set(input_keys)
    while True:
        cand = {dst for (src, dst) in valid_conns if src in seen and dst not in seen}
        layer = {
            n for n in cand
            if n in required and all(src in seen for (src, dst) in valid_conns if dst == n)
        }
        if not layer:
            break
        layers.append(layer)
        seen |= layer

    evaluated_outputs = seen & output_set
    missing_outputs = [o for o in output_keys if o not in evaluated_outputs]
    if missing_outputs:
        layers.append(set(missing_outputs))

    return input_keys, output_keys, valid_conns, layers, seen


def build_fast_ffnn(genome: neat.DefaultGenome, config: neat.Config) -> FastFeedForwardNetwork | None:
    """Compile a sum+tanh NEAT feed-forward genome into dense NumPy layer matrices."""
    input_keys, output_keys, valid_conns, layers, seen = _extract_dag_layers(genome, config)
    eval_nodes = [n for layer in layers for n in sorted(layer)]
    for node in eval_nodes:
        ng = genome.nodes[node]
        if ng.aggregation != "sum" or ng.activation != "tanh":
            return None

    node_order = list(input_keys) + eval_nodes
    node_to_idx = {nid: idx for idx, nid in enumerate(node_order)}
    incoming_by_dst: dict[int, list[tuple[int, float]]] = {}
    for src, dst in valid_conns:
        if src in seen:
            incoming_by_dst.setdefault(dst, []).append((src, genome.connections[(src, dst)].weight))

    compiled_layers: list[tuple[int, int, np.ndarray, np.ndarray, np.ndarray]] = []
    direct_only = len(layers) == 1 and set(eval_nodes) == set(output_keys)
    for layer in layers:
        layer_nodes = list(output_keys) if direct_only else sorted(layer)
        dst_start = node_to_idx[layer_nodes[0]]
        dst_end = dst_start + len(layer_nodes)
        if direct_only:
            src_nodes = input_keys
        else:
            src_set = {src for dst in layer_nodes for (src, _) in incoming_by_dst.get(dst, ())}
            src_nodes = sorted(src_set, key=lambda nid: node_to_idx[nid])
        src_idx = np.array([node_to_idx[s] for s in src_nodes], dtype=np.intp)
        src_pos = {s: i for i, s in enumerate(src_nodes)}
        w_t = np.zeros((len(src_nodes), len(layer_nodes)), dtype=np.float64)
        b_eff = np.zeros(len(layer_nodes), dtype=np.float64)
        for col, dst in enumerate(layer_nodes):
            ng = genome.nodes[dst]
            # neat-python tanh_activation computes tanh(clip(2.5 * z, -60, 60))
            resp = float(ng.response) * 2.5
            b_eff[col] = float(ng.bias) * resp
            for src, weight in incoming_by_dst.get(dst, ()):
                w_t[src_pos[src], col] = float(weight) * resp
        compiled_layers.append((dst_start, dst_end, src_idx, w_t, b_eff))

    output_indices = np.array([node_to_idx[o] for o in output_keys], dtype=np.intp)
    return FastFeedForwardNetwork(
        input_keys=input_keys,
        output_keys=output_keys,
        total_nodes=len(node_order),
        layers=compiled_layers,
        output_indices=output_indices,
        direct_only=direct_only,
    )


def build_safe_ffnn(genome: neat.DefaultGenome, config: neat.Config) -> neat.nn.FeedForwardNetwork:
    """Build a FeedForwardNetwork after pruning connections from unreachable sources.

    In neat-python, disabling an incoming edge to a hidden node leaves any outgoing edge
    from that hidden node enabled; neat.graphs.feed_forward_layers then sees an unsatisfied
    input and silently drops downstream output nodes (freezing those joints at 0.0).
    """
    input_keys, output_keys, valid_conns, layers, seen = _extract_dag_layers(genome, config)

    node_evals = []
    for layer in layers:
        for node in layer:
            inputs = [
                (src, genome.connections[(src, dst)].weight)
                for (src, dst) in valid_conns
                if dst == node and src in seen
            ]
            ng = genome.nodes[node]
            agg_fn = config.genome_config.aggregation_function_defs.get(ng.aggregation)
            act_fn = config.genome_config.activation_defs.get(ng.activation)
            node_evals.append((node, act_fn, agg_fn, ng.bias, ng.response, inputs))

    return neat.nn.FeedForwardNetwork(input_keys, output_keys, node_evals)


def build_policy(
    genome: neat.DefaultGenome,
    config: neat.Config,
    symmetric: bool = True,
) -> SymmetricQuadrupedPolicy | FastFeedForwardNetwork | neat.nn.FeedForwardNetwork:
    """Build the executable quadruped policy from a NEAT genome."""
    net = build_fast_ffnn(genome, config) or build_safe_ffnn(genome, config)
    return SymmetricQuadrupedPolicy(net) if symmetric else net


# ---------------------------------------------------------------------------
# Compact Nano-ready Command-Gated CPG + Residual MLP Policy
# ---------------------------------------------------------------------------

# Precomputed 257-entry Q15 int16 tanh lookup table for x in [0, 4.0] (1/64 step), odd-symmetric.
_TANH_LUT_N = 256
_TANH_LUT_XMAX = 4.0
_TANH_LUT_Q15 = np.round(
    np.tanh(np.linspace(0.0, _TANH_LUT_XMAX, _TANH_LUT_N + 1)) * 32767.0
).astype(np.int32)


def _lut_tanh_q15(z_float: np.ndarray) -> np.ndarray:
    """Bit-accurate simulation of the Arduino PROGMEM linear-interpolated int16 tanh LUT."""
    sign = np.where(z_float < 0.0, -1.0, 1.0)
    az = np.abs(z_float)
    pos = np.minimum(az * (_TANH_LUT_N / _TANH_LUT_XMAX), float(_TANH_LUT_N))
    idx = pos.astype(np.int32)
    idx_c = np.minimum(idx, _TANH_LUT_N - 1)
    frac_q8 = np.where(idx >= _TANH_LUT_N, 256, np.round((pos - idx_c) * 256.0).astype(np.int32))
    v0 = _TANH_LUT_Q15[idx_c]
    v1 = _TANH_LUT_Q15[idx_c + 1]
    interp = v0 + (((v1 - v0) * frac_q8) >> 8)
    return sign * (interp.astype(np.float64) / 32767.0)


# Linearized inverse foot kinematics at the standing pose. Rows are FL, FR,
# RL, RR. Each column maps a metre of foot travel to normalized joint action.
# Opposite diagonals sweep fore/aft half a cycle apart.
_DIAGONAL = np.array([1., -1., -1., 1.])
_FORWARD_IK = np.array([[-14., -2.47, 14.28], [14., -2.47, 14.28],
                        [-14.,  2.67, -15.44], [14.,  2.67, -15.44]])
_LIFT_IK = np.array([0., 24.08, -19.55])
SWEEP_ACTION = (-0.040 * _DIAGONAL[:, None] * _FORWARD_IK).ravel()
LIFT_ACTION = 0.028 * _LIFT_IK
# Rows correspond to the cosine sweep, each diagonal's swing, and tibia trim.
TROT_COEFFICIENTS = np.stack([
    SWEEP_ACTION,
    (np.maximum(_DIAGONAL[:, None], 0) * LIFT_ACTION).ravel(),
    (np.maximum(-_DIAGONAL[:, None], 0) * LIFT_ACTION).ravel(),
    np.tile([0., 0., 1.], 4),
])
GUIDE_SHARE = 0.30
# Delay the guide by 32 ms at 2 Hz to match the learned swing/stance handoff.
GUIDE_COS = math.cos(0.40)
GUIDE_SIN = math.sin(0.40)
TIBIA_TRIM = 1.0 - 0.40 / 0.70


def apply_forward_trot(action, obs, coeffs=TROT_COEFFICIENTS):
    """Blend the foot path before servo filtering. Supports NumPy and batched Torch."""
    forward = obs[..., 0:1]
    side = obs[..., 1:2]
    yaw = obs[..., 2:3]
    direction = (1 - 2 * abs(side)).clip(0, 1) * (1 - 2 * abs(yaw)).clip(0, 1)
    if obs.shape[-1] > 30:
        direction = direction * (1 - 2 * abs(obs[..., 30:31])).clip(0, 1)
    trim = direction * ((forward - 0.25) / 0.30).clip(0, 1)
    share = GUIDE_SHARE * direction * ((forward - 0.45) / 0.55).clip(0, 1)
    sine, cosine = obs[..., 8:9], obs[..., 9:10]
    swing = GUIDE_COS * sine - GUIDE_SIN * cosine
    sweep = GUIDE_COS * cosine + GUIDE_SIN * sine
    path = (sweep * coeffs[0] + swing.clip(0, 1)**2 * coeffs[1]
            + (-swing).clip(0, 1)**2 * coeffs[2])
    return (1 - share) * action * (1 - TIBIA_TRIM * trim * coeffs[3]) + share * path


# Lateral inverse kinematics and yaw tangents at the same standing pose.
# Yaw moves the feet around the trunk, with the coxa providing most of the sweep.
_SIDE_IK = np.array([[14., -2.67, 15.44], [14., 2.67, -15.44],
                     [-14., -2.47, 14.28], [-14., 2.47, -14.28]])
_YAW_IK = np.array([[2.81, 0., .04], [2.81, 0., -.04],
                    [2.81, 0., .04], [2.81, 0., -.04]])
SIDE_SWEEP = (-.040 * _DIAGONAL[:, None] * _SIDE_IK).ravel()
YAW_SWEEP = (-.22 * _DIAGONAL[:, None] * _YAW_IK).ravel()
OMNI_COEFFICIENTS = np.vstack((TROT_COEFFICIENTS, SIDE_SWEEP, YAW_SWEEP))
CROSS_COS = math.cos(-0.6)
CROSS_SIN = math.sin(-0.6)
REVERSE_COS = math.cos(-1.15)
REVERSE_SIN = math.sin(-1.15)


def apply_omni_trot(action, obs, coeffs=OMNI_COEFFICIENTS):
    """Guide translating feet along the command, fading into the learned pivot."""
    x, y, yaw = obs[..., 0:1], obs[..., 1:2], obs[..., 2:3]
    magnitude = (x*x + y*y + yaw*yaw).clip(1e-12, None)**0.5
    x, y, yaw = x / magnitude, y / magnitude, yaw / magnitude
    reverse = (-x / 0.6).clip(0, 1)
    front = x.clip(0, 1)**4
    back = (-x).clip(0, 1)**4
    side = y**4
    translating = (1 - yaw*yaw).clip(0, 1)
    if obs.shape[-1] > 30:
        translating = translating * (1 - 2 * abs(obs[..., 30:31])).clip(0, 1)
    trim = (1 - 0.65 * reverse) * translating * ((magnitude - 0.25) / 0.30).clip(0, 1)
    share = translating * ((magnitude - 0.45) / 0.55).clip(0, 1)
    share = share * (GUIDE_SHARE - 0.10 * back - 0.08 * side)

    # Axial forward and lateral steps use a later handoff than crossed steps.
    axial = front + side
    cross_cos = CROSS_COS + reverse * (REVERSE_COS - CROSS_COS)
    cross_sin = CROSS_SIN + reverse * (REVERSE_SIN - CROSS_SIN)
    phase_cos = cross_cos + axial * (GUIDE_COS - cross_cos)
    phase_sin = cross_sin + axial * (GUIDE_SIN - cross_sin)
    sine, cosine = obs[..., 8:9], obs[..., 9:10]
    swing = phase_cos * sine - phase_sin * cosine
    sweep = phase_cos * cosine + phase_sin * sine
    stroke = (0.70 + 0.30 * front) * (x*coeffs[0] + y*coeffs[4] + yaw*coeffs[5])
    path = (sweep * stroke + swing.clip(0, 1)**2 * coeffs[1]
            + (-swing).clip(0, 1)**2 * coeffs[2])
    return (1 - share) * action * (1 - TIBIA_TRIM * trim * coeffs[3]) + share * path


def compute_motion_pose_gates(
    vx: float,
    vy: float,
    vyaw: float,
    cz: float,
    cpg_femur_amp: float = 0.36,
) -> tuple[float, float, float]:
    """Return (out_gate, cpg_gate, eff_cpg_amp) for proportional speed & height pose control."""
    motion_mag = math.sqrt(vx * vx + vy * vy + vyaw * vyaw)
    speed_scale = min(1.0, motion_mag)
    cpg_gate = min(1.0, max(0.0, motion_mag - 0.04) / 0.16)
    pose_gate = min(1.0, max(0.0, abs(cz) - 0.02) / 0.10)
    out_gate = max(cpg_gate, pose_gate)
    eff_amp = float(cpg_femur_amp) * (0.30 + 0.70 * speed_scale) * cpg_gate
    return out_gate, cpg_gate, eff_amp


GAIT_MAX_HZ = 2.0
GAIT_MIN_HZ = 0.60
FREQ_NORM_MIN_HZ = 0.60
FREQ_NORM_MAX_HZ = 3.50
ACTION_ALPHA_MAX = 0.40


def normalize_gait_hz(
    hz: float,
    min_hz: float = FREQ_NORM_MIN_HZ,
    max_hz: float = FREQ_NORM_MAX_HZ,
) -> float:
    """Map physical gait frequency [min_hz, max_hz] linearly into [-1.0, +1.0]."""
    lo = float(min_hz)
    hi = max(lo + 1e-6, float(max_hz))
    val = 2.0 * (float(hz) - lo) / (hi - lo) - 1.0
    return float(max(-1.0, min(1.0, val)))


def denormalize_gait_hz(
    norm_hz: float,
    min_hz: float = FREQ_NORM_MIN_HZ,
    max_hz: float = FREQ_NORM_MAX_HZ,
) -> float:
    """Recover physical gait frequency [min_hz, max_hz] from normalized [-1.0, +1.0]."""
    lo = float(min_hz)
    hi = max(lo + 1e-6, float(max_hz))
    clamped = max(-1.0, min(1.0, float(norm_hz)))
    return lo + 0.5 * (clamped + 1.0) * (hi - lo)


def snap_discrete_cmd(
    vx: float,
    vy: float,
    vyaw: float,
    deadband: float = REST_DEADBAND,
) -> tuple[float, float, float]:
    """Quantize each direction axis independently to {-1.0, 0.0, +1.0}."""
    db = float(deadband)
    return (
        1.0 if vx > db else (-1.0 if vx < -db else 0.0),
        1.0 if vy > db else (-1.0 if vy < -db else 0.0),
        1.0 if vyaw > db else (-1.0 if vyaw < -db else 0.0),
    )


def compute_gait_cadence_and_dir(
    vx: float,
    vy: float,
    vyaw: float,
    *,
    max_hz: float = GAIT_MAX_HZ,
    min_hz: float = GAIT_MIN_HZ,
    base_alpha: float = ACTION_ALPHA_MAX,
    full_stride: bool = True,
    ramp_low: float = REST_DEADBAND,
    explicit_hz: float | None = None,
    discrete_cmd: bool = False,
    alpha_ref_hz: float | None = None,
) -> tuple[bool, float, float, float, float, float]:
    """Return (moving, eff_hz, eff_alpha, dir_vx, dir_vy, dir_yaw) from command input.

    In legacy continuous mode (explicit_hz=None, discrete_cmd=False), throttle scales
    both CPG cadence (min_hz..max_hz) and alpha proportionally. When explicit_hz is
    given (32nd-input speed mode) or discrete_cmd=True, direction axes stay quantized in
    {-1, 0, +1} while cadence is taken directly from explicit_hz and alpha scales
    relative to alpha_ref_hz (default 2.0 Hz when explicit_hz is active).
    """
    if discrete_cmd:
        dvx, dvy, dyaw = snap_discrete_cmd(vx, vy, vyaw)
        moving = (dvx != 0.0) or (dvy != 0.0) or (dyaw != 0.0)
        if not moving:
            return False, 0.0, float(base_alpha), 0.0, 0.0, 0.0
        lo_hz = min(float(max_hz), max(0.1, float(min_hz)))
        hi_hz = max(lo_hz, float(max_hz))
        eff_hz = hi_hz if explicit_hz is None else max(lo_hz, min(hi_hz, float(explicit_hz)))
        ref_hz = float(alpha_ref_hz) if alpha_ref_hz is not None else (2.0 if explicit_hz is not None else hi_hz)
        ratio = eff_hz / max(1e-6, ref_hz)
        eff_alpha = float(max(0.12, min(0.72, float(base_alpha) * ratio)))
        return True, eff_hz, eff_alpha, dvx, dvy, dyaw

    lin_mag = math.hypot(vx, vy)
    throttle = min(1.0, max(lin_mag, abs(vyaw)))
    if throttle <= REST_DEADBAND:
        return False, 0.0, float(base_alpha), 0.0, 0.0, 0.0

    lo_hz = min(float(max_hz), max(0.1, float(min_hz)))
    hi_hz = max(lo_hz, float(max_hz))
    if explicit_hz is not None:
        eff_hz = max(lo_hz, min(hi_hz, float(explicit_hz)))
        ref_hz = float(alpha_ref_hz) if alpha_ref_hz is not None else 2.0
        eff_alpha = float(max(0.12, min(0.72, float(base_alpha) * (eff_hz / max(1e-6, ref_hz)))))
    else:
        lo_thr = min(0.95, max(float(REST_DEADBAND), float(ramp_low)))
        ramp = min(1.0, max(0.0, (throttle - lo_thr) / (1.0 - lo_thr)))
        eff_hz = lo_hz + (hi_hz - lo_hz) * ramp
        ratio = eff_hz / max(1e-6, float(alpha_ref_hz) if alpha_ref_hz is not None else hi_hz)
        eff_alpha = float(base_alpha) * ratio

    if full_stride:
        inv_t = 1.0 / throttle
        dvx = vx * inv_t
        dvy = vy * inv_t
        dlin = math.hypot(dvx, dvy)
        if dlin > 1.0:
            dvx /= dlin
            dvy /= dlin
        dyaw = max(-1.0, min(1.0, vyaw * inv_t))
        return True, eff_hz, eff_alpha, dvx, dvy, dyaw
    return True, eff_hz, eff_alpha, vx, vy, vyaw


def compute_pose_prior_scalars(cz: float) -> tuple[float, float]:
    """Return bilateral-symmetric pre-tanh (femur, tibia) prior offsets for compact sit / tall standup."""
    if cz < 0.0:
        s = -cz
        return 1.68 * s, -1.06 * s
    return -0.78 * cz, 0.86 * cz


def _add_cpg_and_pose_prior(
    net_pre: np.ndarray,
    sin_clk: float,
    eff_amp: float,
    cz: float,
    cpg_tibia_ratio: float = 0.0,
) -> None:
    if eff_amp != 0.0:
        lift_a = (sin_clk if sin_clk > 0.0 else 0.0) * eff_amp
        lift_b = (-sin_clk if sin_clk < 0.0 else 0.0) * eff_amp
        net_pre[1] += lift_a
        net_pre[10] += lift_a
        net_pre[4] += lift_b
        net_pre[7] += lift_b
        if cpg_tibia_ratio != 0.0:
            net_pre[2] += cpg_tibia_ratio * lift_a
            net_pre[11] += cpg_tibia_ratio * lift_a
            net_pre[5] += cpg_tibia_ratio * lift_b
            net_pre[8] += cpg_tibia_ratio * lift_b
    if abs(cz) > 1e-6:
        fp, tp = compute_pose_prior_scalars(cz)
        net_pre[1::3] += fp
        net_pre[2::3] += tp


def compute_cpg_prior(
    obs: np.ndarray,
    cpg_femur_amp: float = 0.36,
    cpg_tibia_ratio: float = 0.0,
) -> tuple[float, np.ndarray]:
    """Compute (out_gate, pre-tanh 12-DOF diagonal-trot CPG + pose prior) from obs."""
    vx = float(obs[0])
    vy = float(obs[1])
    vyaw = float(obs[2])
    cz = float(obs[30]) if len(obs) > 30 else 0.0
    sin_clk = float(obs[8])
    out_gate, _, eff_amp = compute_motion_pose_gates(vx, vy, vyaw, cz, cpg_femur_amp)
    prior = np.zeros(12, dtype=np.float64)
    if out_gate > 0.0:
        _add_cpg_and_pose_prior(prior, sin_clk, eff_amp, cz, cpg_tibia_ratio=cpg_tibia_ratio)
    return out_gate, prior


class NanoCpgMlpPolicy:
    """Compact tanh MLP + Command-Gated Diagonal-Trot CPG prior exportable to Arduino Nano.

    Architecture matches ATmega328P constraints cleanly (e.g. [31 -> 24 -> 16 -> 12] = 1,372 params,
    ~2.25 KB PROGMEM Flash with LUTs, <350 bytes SRAM scratch, <5 ms inference at 50 Hz).
    """

    FORMAT_ID = "nano_cpg_mlp_v1"

    def __init__(
        self,
        weights: list[np.ndarray],
        biases: list[np.ndarray],
        obs_dim: int = 31,
        cpg_femur_amp: float = 0.36,
        cpg_tibia_ratio: float = 0.0,
        residual_scale: float = 1.0,
        symmetric: bool = True,
        forward_trot: bool = True,
        omni_trot: bool = False,
        planted_rest: bool = False,
        full_stride_cmd: bool = True,
        gait_min_hz: float = GAIT_MIN_HZ,
        gait_max_hz: float = GAIT_MAX_HZ,
        action_alpha: float = ACTION_ALPHA_MAX,
        heuristic_ik: bool = False,
        prior_mode: str = "none",
        action_scale: tuple[float, ...] | list[float] | np.ndarray | None = None,
        discrete_cmd: bool = False,
        alpha_ref_hz: float | None = None,
        cpg_fade_low_hz: float = 0.0,
        cpg_fade_high_hz: float = 0.0,
    ):
        self.weights = [np.ascontiguousarray(w, dtype=np.float64) for w in weights]
        self.biases = [np.ascontiguousarray(b, dtype=np.float64) for b in biases]
        self.obs_dim = int(obs_dim)
        self.cpg_femur_amp = float(cpg_femur_amp)
        self.cpg_tibia_ratio = float(cpg_tibia_ratio)
        self.residual_scale = float(residual_scale)
        self.symmetric = bool(symmetric)
        self.forward_trot = bool(forward_trot)
        self.omni_trot = bool(omni_trot)
        self.planted_rest = bool(planted_rest)
        self.full_stride_cmd = bool(full_stride_cmd)
        self.gait_min_hz = float(gait_min_hz)
        self.gait_max_hz = float(gait_max_hz)
        self.action_alpha = float(action_alpha)
        self.heuristic_ik = bool(heuristic_ik)
        self.prior_mode = str(prior_mode or ("heuristic_ik" if self.heuristic_ik else "none"))
        if action_scale is not None:
            arr_scale = np.asarray(action_scale, dtype=np.float64).reshape(-1)
            if len(arr_scale) == 3:
                arr_scale = np.tile(arr_scale, 4)
            self.action_scale = [float(v) for v in arr_scale[:12]]
        else:
            self.action_scale = None
        self.discrete_cmd = bool(discrete_cmd)
        self.alpha_ref_hz = None if alpha_ref_hz is None else float(alpha_ref_hz)
        self.cpg_fade_low_hz = float(cpg_fade_low_hz)
        self.cpg_fade_high_hz = float(cpg_fade_high_hz)
        if self.prior_mode == "spider_prior":
            from quadruped_sim.spider_priors import compute_spider_prior_action_np

            self._heuristic_fn = compute_spider_prior_action_np
        elif self.heuristic_ik or self.prior_mode == "heuristic_ik":
            from quadruped_sim.heuristic_ik import compute_heuristic_ik_action_np

            self._heuristic_fn = compute_heuristic_ik_action_np
        else:
            self._heuristic_fn = None
        self.layer_dims = [int(self.weights[0].shape[0])] + [int(w.shape[1]) for w in self.weights]
        self.param_count = int(sum(w.size + b.size for w, b in zip(self.weights, self.biases)))
        self.input_nodes = list(range(-self.obs_dim, 0))
        self.output_nodes = list(range(12))

        self._perm = _OBS_MIRROR_PERM_BASE[: self.obs_dim]
        self._sign = _OBS_MIRROR_SIGN_BASE[: self.obs_dim]
        self._x2 = np.empty((2, self.obs_dim), dtype=np.float64)
        self._x64 = np.empty(self.obs_dim, dtype=np.float64)
        self._cpg_buf = np.zeros(12, dtype=np.float64)
        self._out_buf = np.empty(12, dtype=np.float64)
        self._quant_layers: list[tuple[np.ndarray, float, np.ndarray]] | None = None

    def _forward_mlp(self, h: np.ndarray) -> np.ndarray:
        n_layers = len(self.weights)
        for idx, (w, b) in enumerate(zip(self.weights, self.biases)):
            h = h @ w + b
            if idx < n_layers - 1:
                h = np.tanh(h)
        return h

    def _fade_cpg_amp(self, obs: np.ndarray, eff_amp: float) -> float:
        if (
            eff_amp != 0.0
            and self.obs_dim > 31
            and len(obs) > 31
            and self.cpg_fade_high_hz > self.cpg_fade_low_hz >= 0.0
        ):
            hz = denormalize_gait_hz(float(obs[31]), self.gait_min_hz, self.gait_max_hz)
            fade = (hz - self.cpg_fade_low_hz) / (self.cpg_fade_high_hz - self.cpg_fade_low_hz)
            eff_amp *= max(0.0, min(1.0, fade))
        return eff_amp

    def activate(self, inputs) -> np.ndarray:
        x64 = self._x64
        x64[:] = inputs[: self.obs_dim]
        vx, vy, vyaw = float(x64[0]), float(x64[1]), float(x64[2])
        cz = float(x64[30]) if self.obs_dim > 30 else 0.0
        if self.planted_rest and vx*vx + vy*vy + vyaw*vyaw <= REST_DEADBAND**2:
            return planted_rest_action(x64)
        out_gate, _, eff_amp = compute_motion_pose_gates(vx, vy, vyaw, cz, self.cpg_femur_amp)
        if out_gate <= 1e-6:
            self._out_buf.fill(0.0)
            return self._out_buf
        eff_amp = self._fade_cpg_amp(x64, eff_amp)

        res_scale_pre = 1.0 if (self._heuristic_fn is not None) else self.residual_scale
        if self.symmetric:
            s = self._x2
            s[0, :] = x64
            x64.take(self._perm, out=s[1, :])
            s[1, :] *= self._sign
            raw = self._forward_mlp(s)
            y0 = raw[0]
            y1_mir = raw[1].take(_ACT_MIRROR_PERM) * _ACT_MIRROR_SIGN
            net_pre = (0.5 * res_scale_pre) * (y0 + y1_mir)
        else:
            net_pre = res_scale_pre * self._forward_mlp(x64)

        if self._heuristic_fn is not None:
            base_act = self._heuristic_fn(x64)
            np.tanh(net_pre, out=self._out_buf)
            self._out_buf *= self.residual_scale * out_gate
            self._out_buf += base_act
            np.clip(self._out_buf, -1.0, 1.0, out=self._out_buf)
            return self._out_buf

        _add_cpg_and_pose_prior(net_pre, float(x64[8]), eff_amp, cz, cpg_tibia_ratio=self.cpg_tibia_ratio)

        np.tanh(net_pre, out=self._out_buf)
        if out_gate < 1.0:
            self._out_buf *= out_gate
        if self.omni_trot:
            self._out_buf[:] = apply_omni_trot(self._out_buf, x64)
        elif self.forward_trot and vx > 0.25:
            self._out_buf[:] = apply_forward_trot(self._out_buf, x64)
        return self._out_buf

    def build_int8_quantized(self) -> list[tuple[np.ndarray, float, np.ndarray]]:
        """Quantize each linear layer symmetrically to int8 weights for Arduino ATmega328P PROGMEM."""
        q_layers: list[tuple[np.ndarray, float, np.ndarray]] = []
        for w, b in zip(self.weights, self.biases):
            w_scale = max(1e-7, float(np.max(np.abs(w))) / 127.0)
            w_q = np.clip(np.round(w / w_scale), -127, 127).astype(np.int8)
            q_layers.append((w_q, w_scale, b.astype(np.float32)))
        self._quant_layers = q_layers
        return q_layers

    def activate_int8(self, inputs) -> np.ndarray:
        """Exact bit-faithful simulation of Arduino Nano int8 fixed-point + Q15 LUT inference."""
        if self._quant_layers is None:
            self.build_int8_quantized()
        assert self._quant_layers is not None
        x = np.asarray(inputs[: self.obs_dim], dtype=np.float64)
        vx, vy, vyaw = float(x[0]), float(x[1]), float(x[2])
        cz = float(x[30]) if self.obs_dim > 30 else 0.0
        if self.planted_rest and vx*vx + vy*vy + vyaw*vyaw <= REST_DEADBAND**2:
            return planted_rest_action(x)
        out_gate, _, eff_amp = compute_motion_pose_gates(vx, vy, vyaw, cz, self.cpg_femur_amp)
        if out_gate <= 1e-6:
            return np.zeros(12, dtype=np.float64)
        eff_amp = self._fade_cpg_amp(x, eff_amp)

        def _run_one_q(vec: np.ndarray) -> np.ndarray:
            # Quantize inputs/hidden to Q10 int16 [-32768..32767] matching AVR fixed-point accumulator
            n_l = len(self._quant_layers)
            cur = np.clip(np.round(vec * 1024.0), -32767, 32767).astype(np.int64)
            for li, (w_q, w_scale, b_f) in enumerate(self._quant_layers):
                acc = cur @ w_q.astype(np.int64)  # exact int32 dot on Nano (Q10 * int8 * w_scale)
                z = (acc.astype(np.float64) * (w_scale / 1024.0)) + b_f.astype(np.float64)
                if li < n_l - 1:
                    h_out = _lut_tanh_q15(z)
                    cur = np.clip(np.round(h_out * 1024.0), -1024, 1024).astype(np.int64)
                else:
                    return z
            raise RuntimeError("Unreachable")

        if self.symmetric:
            y0 = _run_one_q(x)
            y1_mir = _run_one_q(mirror_obs(x))[_ACT_MIRROR_PERM] * _ACT_MIRROR_SIGN
            net_pre = (0.5 * self.residual_scale) * (y0 + y1_mir)
        else:
            net_pre = self.residual_scale * _run_one_q(x)

        _add_cpg_and_pose_prior(net_pre, float(x[8]), eff_amp, cz, cpg_tibia_ratio=self.cpg_tibia_ratio)

        out = _lut_tanh_q15(net_pre)
        if out_gate < 1.0:
            out *= out_gate
        if self.omni_trot:
            out = apply_omni_trot(out, x)
        elif self.forward_trot and vx > 0.25:
            out = apply_forward_trot(out, x)
        return out

    def to_payload(self) -> dict:
        return {
            "format": self.FORMAT_ID,
            "obs_dim": self.obs_dim,
            "layer_dims": self.layer_dims,
            "param_count": self.param_count,
            "cpg_femur_amp": self.cpg_femur_amp,
            "cpg_tibia_ratio": self.cpg_tibia_ratio,
            "residual_scale": self.residual_scale,
            "symmetric": self.symmetric,
            "forward_trot": self.forward_trot,
            "omni_trot": self.omni_trot,
            "planted_rest": self.planted_rest,
            "full_stride_cmd": self.full_stride_cmd,
            "gait_min_hz": self.gait_min_hz,
            "gait_max_hz": self.gait_max_hz,
            "action_alpha": self.action_alpha,
            "heuristic_ik": self.heuristic_ik,
            "prior_mode": self.prior_mode,
            "action_scale": self.action_scale,
            "discrete_cmd": self.discrete_cmd,
            "alpha_ref_hz": self.alpha_ref_hz,
            "cpg_fade_low_hz": self.cpg_fade_low_hz,
            "cpg_fade_high_hz": self.cpg_fade_high_hz,
            "weights": [w.astype(np.float32) for w in self.weights],
            "biases": [b.astype(np.float32) for b in self.biases],
        }

    @classmethod
    def from_payload(cls, payload: dict) -> NanoCpgMlpPolicy:
        return cls(
            weights=payload["weights"],
            biases=payload["biases"],
            obs_dim=int(payload.get("obs_dim", 30)),
            cpg_femur_amp=float(payload.get("cpg_femur_amp", 0.55)),
            cpg_tibia_ratio=float(payload.get("cpg_tibia_ratio", 0.0)),
            residual_scale=float(payload.get("residual_scale", 1.0)),
            symmetric=bool(payload.get("symmetric", True)),
            forward_trot=bool(payload.get("forward_trot", False)),
            omni_trot=bool(payload.get("omni_trot", False)),
            planted_rest=bool(payload.get("planted_rest", False)),
            full_stride_cmd=bool(payload.get("full_stride_cmd", True)),
            gait_min_hz=float(payload.get("gait_min_hz", GAIT_MIN_HZ)),
            gait_max_hz=float(payload.get("gait_max_hz", GAIT_MAX_HZ)),
            action_alpha=float(payload.get("action_alpha", ACTION_ALPHA_MAX)),
            heuristic_ik=bool(payload.get("heuristic_ik", False)),
            prior_mode=str(payload.get("prior_mode", "heuristic_ik" if payload.get("heuristic_ik", False) else "none")),
            action_scale=payload.get("action_scale", None),
            discrete_cmd=bool(payload.get("discrete_cmd", False)),
            alpha_ref_hz=payload.get("alpha_ref_hz", None),
            cpg_fade_low_hz=float(payload.get("cpg_fade_low_hz", 0.0)),
            cpg_fade_high_hz=float(payload.get("cpg_fade_high_hz", 0.0)),
        )


def is_nano_policy_payload(obj) -> bool:
    return isinstance(obj, dict) and obj.get("format") == NanoCpgMlpPolicy.FORMAT_ID
