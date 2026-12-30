"""Keeping PD targets from pushing a joint into its limit.

A policy that controls position targets asks for torque by moving the target away from the joint: with an
ankle's stiffness of 28.5 N m/rad, 30 N m take a target about 1 rad off. Such a target is often beyond the
joint's limit while the joint itself is nowhere near it, and the policies were trained with that.

  "clamp"     the target is cut to the joint's range. Never pushes into the limit, but also takes away torque the
              policy counts on: in the first robot session's dodges and walks 5-70 % of the ticks lost ankle torque
              this way, 4-12 N m on average where it happened, up to 45 of the ankle's 50, with the joints away from
              their limits (docs/results.md)
  "approach"  the target may lie beyond the limit by ``APPROACH`` times the room the joint still has to it, so
              the pull towards the limit fades out on the way and is gone where the joint reaches it
  "free"      the target as the policy gives it (simulation only)
"""

import numpy as np

RULES = ("clamp", "approach", "free")
APPROACH = 4.0
AHEAD = 0.02  # s: the room is what is left after one control tick at the present speed


def limit_targets(rule, targets, limits, joint_pos, joint_vel):
    """``targets`` (joints,) under ``rule``; ``limits`` (joints, 2)."""
    if rule == "free":
        return targets
    low, high = limits[:, 0], limits[:, 1]
    if rule == "approach":
        ahead = joint_pos + AHEAD * joint_vel
        low = low - APPROACH * np.maximum(np.minimum(joint_pos, ahead) - low, 0.0)
        high = high + APPROACH * np.maximum(high - np.maximum(joint_pos, ahead), 0.0)
    elif rule != "clamp":
        raise ValueError(f"unknown rule for joint targets {rule!r}; known: {RULES}")
    return np.clip(targets, low, high)
