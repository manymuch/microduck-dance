"""Restrict cue-time yaw bias correction after pre-song Walk. Keep the raw idle estimate available for logging."""

import math


def bind(policy, limit):
    if not math.isfinite(limit) or not 0.0 <= limit <= 0.05:
        raise ValueError("Invalid YMCA yaw bias bound")
    if limit == 0.05:
        return
    reset = policy.reset_action_filter

    def begin():
        reset()
        bias = policy.gyro_bias_z
        if not math.isfinite(bias):
            raise ValueError("Invalid YMCA idle yaw rate")
        policy.gyro_bias_z = max(-limit, min(limit, bias))

    policy.reset_action_filter = begin
