"""Phase error actor and optional learned residual. Only 14 axes, lip timing is separate."""

import numpy as np
import onnxruntime as ort

ORDER = (0, 1, 2, 3, 4, 10, 11, 12, 13, 5, 6, 7, 8, 9)


def load_actor(file, width, kind, metadata):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    net = ort.InferenceSession(str(file), opts, providers=["CPUExecutionProvider"])
    args = net.get_inputs()
    if len(args) != 1 or args[0].name != "x" or args[0].shape[-1] != width:
        raise ValueError(f"Unexpected {kind} input")
    meta = net.get_modelmeta().custom_metadata_map
    if (
        meta.get("role") != kind
        or meta.get("joint_names") != metadata["joint_names"]
        or meta.get("default_joint_pos") != metadata["default_joint_pos"]
    ):
        raise ValueError(f"Invalid {kind} joint frame")
    out = net.run(None, {"x": np.zeros((1, width), np.float32)})[0]
    if out.shape != (1, 14) or not np.isfinite(out).all():
        raise ValueError(f"Invalid {kind} output")
    return net


class Expert:
    def __init__(self, folder, stage, metadata):
        with np.load(folder / "motion" / f"{stage}.npz", allow_pickle=False) as db:
            for name in (
                "ref",
                "phase",
                "gain",
                "std",
                "gates",
                "teacher",
                "weight",
                "params",
                "offset",
                "scale",
                "tune",
            ):
                setattr(self, name, db[name])
            self.first = int(db["first"])
        if (
            self.ref.shape[1] != 48
            or self.phase.shape != (len(self.ref), 28)
            or self.tune.shape != (len(self.ref), 14)
            or self.params.shape != (58,)
            or not np.all(self.std > 0)
        ):
            raise ValueError(f"Invalid {stage} data")
        self.net = load_actor(folder / "models" / f"{stage}.onnx", 62, "motion_error", metadata)
        self.actor = (
            load_actor(folder / "models" / f"{stage}_ppo.onnx", 110, "step_residual", metadata)
            if self.scale.size
            else None
        )
        self.reset()

    def reset(self):
        self.slow = np.zeros(14, "f")
        self.prev = self.slow.copy()
        self.trend = np.zeros(6, "f")

    def act(self, i, g, w, q, v):
        k = i - self.first
        beta = self.weight[k]
        if beta <= 0.0:
            return 0.0, 0.0
        now = np.empty(34, "f")
        now[:3] = g
        now[3:6] = w
        now[6:20] = np.radians(np.asarray(q, dtype="f")[list(ORDER)])
        now[20:34] = np.radians(np.asarray(v, dtype="f")[list(ORDER)])
        ref = self.ref[k]
        seen = np.clip((now - ref[:34]) / self.std, -5.0, 5.0)
        x = np.concatenate((seen, self.phase[k]))[None]
        y = self.net.run(None, {"x": x})[0][0]
        corr = correct(self.params, self.teacher[k], self.gates[k], *now[:2], *now[3:5], now[6:20])
        goal = (
            ref[34:]
            + np.clip(y * self.gain, -0.4, 0.4)
            + self.offset[k]
            + np.clip(np.asarray(corr, "f"), -0.19635, 0.19635)
        )
        if self.actor is not None:
            if k % 2 == 0:
                extra = np.clip((goal - now[6:20]) / 0.22, -4.0, 4.0)
                f = np.concatenate((x[0], extra, self.prev, self.slow, self.trend))[None]
                self.prev = np.tanh(self.actor.run(None, {"x": f})[0][0])
            self.trend = 0.8 * self.trend + 0.2 * seen[:6]
            self.slow = 0.63 * self.slow + 0.37 * self.prev
            goal += self.scale * self.slow
        return beta, goal


def correct(v, ref, gate, gx, gy, wx, wy, q):
    # Support and swing corrections relative to the low-lag teacher. Uses degrees converted to radians once by caller.
    _, sn, cs, on, rev = gate
    p = gx - ref[14]
    r = gy - ref[15]
    pw = 0.10 * (wy - ref[17])
    rw = -0.10 * (wx - ref[16])
    lean = p + 0.82 * pw
    roll = r + 0.82 * rw
    hp = p * v[30] + pw * v[34]
    a = p * v[31] + pw * v[35]
    neck = p * v[32] + pw * v[36]
    side = r * v[33] + rw * v[37]
    shift = (v[42] * lean + v[43] * sn * roll) * on
    bank = (v[44] * roll + v[45] * sn * lean) * on
    out = [0.0] * 14
    for k in [0, 9]:
        s = 1 if k == 0 else -1
        support = (0.5 - 0.5 * s * sn) * on
        height = (1.0 - support) * on * (v[46] * lean + v[47] * s * roll)
        stride = shift * (1.0 - support) + v[48] * lean * support
        dq1 = ref[k + 19] - q[k + 1]
        dq2 = s * (ref[k + 20] - q[k + 2])
        dq3 = s * (ref[k + 21] - q[k + 3])
        dq4 = s * (ref[k + 22] - q[k + 4])
        reach = 0.5 * (dq2 - dq4)
        stride += on * (v[50] * reach + v[51] * dq3 + v[52] * dq1 * s + v[53] * (rev - 0.5) * lean)
        out[k] = v[49] * roll * on
        out[k + 1] = side + bank * support + v[38] * dq1
        out[k + 2] = s * (hp + v[39] * dq2 + 0.69 * height - stride + v[54] * lean * rev * on)
        out[k + 3] = s * (v[40] * dq3 + height + 0.35 * stride + v[55] * lean * rev * on)
        out[k + 4] = s * (a + v[41] * dq4 + 0.31 * height + 1.17 * stride + v[56] * lean * rev * on)
    out[5] = neck + v[57] * lean * rev * on
    return out
