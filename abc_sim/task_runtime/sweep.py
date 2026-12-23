"""Detect a gripper pinching a paper scrap during sweeping."""

from __future__ import annotations

import re
from typing import Any

import mujoco
import numpy as np

# Ignore brief contact as a hand passes a scrap. The window is shorter than one
# control frame, so inspect physics steps rather than sampled observations.
_PINCH_DURATION_S = 0.010


class SweepRuntime:
    """Track sustained contact between both fingers of a gripper and a scrap."""

    def bind(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        fingers_by_body = np.zeros(model.nbody, dtype=np.uint8)
        for arm_index, arm in enumerate(("left", "right")):
            for finger_index, side in enumerate(("left", "right")):
                body_id = mujoco.mj_name2id(
                    model, mujoco.mjtObj.mjOBJ_BODY, f"{arm}_link_{side}_finger"
                )
                if body_id >= 0:
                    fingers_by_body[body_id] = 1 << (2 * arm_index + finger_index)
        for body_id in range(1, model.nbody):
            fingers_by_body[body_id] |= fingers_by_body[model.body_parentid[body_id]]
        self._finger_by_geom = fingers_by_body[model.geom_bodyid]
        self._scrap_names_by_body = {
            int(model.jnt_bodyid[joint_id]): name
            for joint_id in range(model.njnt)
            if (name := model.joint(joint_id).name) and re.fullmatch(r"trash_\d+_jnt", name)
        }
        self.after_reset(model, data)

    def after_reset(
        self, model: mujoco.MjModel, data: mujoco.MjData, *, randomization: Any = None
    ) -> None:
        metadata = getattr(randomization, "metadata", {})
        active = set(metadata.get("trash_joints", self._scrap_names_by_body.values()))
        self._scrap_by_geom = {
            geom_id: name
            for geom_id, body_id in enumerate(model.geom_bodyid)
            if (name := self._scrap_names_by_body.get(int(body_id))) in active
        }
        self._pinch_started: dict[tuple[str, int], float] = {}
        self.grasped_scraps: set[str] = set()

    def before_step(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        pass

    def after_step(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        contacts = data.contact
        self.track_contacts(data.time, contacts.geom, contacts.efc_address >= 0)

    def track_contacts(
        self, time_s: float, geom_pairs: np.ndarray, active: np.ndarray
    ) -> None:
        """Record one physics step from MuJoCo or MJWarp contact arrays."""
        if self.grasped_scraps:
            return
        masks: dict[str, int] = {}
        for scrap_geoms, other_geoms in (geom_pairs.T, geom_pairs.T[::-1]):
            candidates = np.flatnonzero(
                active
                & (other_geoms >= 0)
                & (self._finger_by_geom[other_geoms] != 0)
            )
            for index in candidates:
                scrap = self._scrap_by_geom.get(int(scrap_geoms[index]))
                if scrap is not None:
                    masks[scrap] = masks.get(scrap, 0) | int(self._finger_by_geom[other_geoms[index]])

        now = float(time_s)
        self._pinch_started = {
            (scrap, pair): self._pinch_started.get((scrap, pair), now)
            for scrap, mask in masks.items()
            for pair in (0b0011, 0b1100)
            if mask & pair == pair
        }
        self.grasped_scraps.update(
            scrap for (scrap, _), started in self._pinch_started.items()
            if now - started + 1e-9 >= _PINCH_DURATION_S
        )

    def debug_state(self) -> dict[str, list[str]]:
        return {"directly_grasped_scraps": sorted(self.grasped_scraps)}
