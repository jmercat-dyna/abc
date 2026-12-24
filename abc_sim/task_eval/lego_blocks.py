"""LEGO block color-sorting task evaluator.

A block is sorted when its centre lies inside its own bin: inside the inner
faces of the walls and between the bin's base and the top of its walls.
The inside is measured once from each bin's collision geometry in the
compiled (scaled) model, so it follows the bin style and scale of the episode.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import mujoco
import numpy as np

from abc_sim.task_eval.base import TaskEvalResult
from abc_sim.task_eval.bottles import _quat_to_rotmat_batch
from abc_sim.task_specs import SimTaskSpec

_LEGO_COLORS = ("red", "yellow", "blue")
# Vertical spacing of the horizontal probe rays that measure a bin's walls.
_WALL_PROBE_STEP_M = 0.002
# Probe directions in the bin frame: +x, -x, +y, -y.
_WALL_PROBE_DIRECTIONS = np.array(
    [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0]]
)


@dataclass(frozen=True)
class BinInterior:
    """The inside of one bin, in its body frame, measured from collision geometry.

    ``wall_distances[k]`` holds the distances from the probe axis
    (``axis_xy``) to the inner wall faces along +x, -x, +y and -y at height
    ``levels_z[k]``. Where a side is open at some height (the stackable bin's
    low front), the wall below it bounds that side, like a door sill.
    ``bottom_z`` and ``top_z`` are the bottom and top (the rim) of the bin's
    collision geometry. A block centre cannot sit lower than the floor top
    plus half the block, so the base is a safe lower bound.
    """

    axis_xy: np.ndarray
    bottom_z: float
    top_z: float
    levels_z: np.ndarray
    wall_distances: np.ndarray

    def contains(self, points_local: np.ndarray) -> np.ndarray:
        """Whether points given in the bin frame (..., 3) lie inside."""

        x = points_local[..., 0] - self.axis_xy[0]
        y = points_local[..., 1] - self.axis_xy[1]
        z = points_local[..., 2]
        # np.interp holds the end values outside the probed heights; the
        # explicit bottom/top test bounds the height.
        plus_x, minus_x, plus_y, minus_y = (
            np.interp(z, self.levels_z, self.wall_distances[:, side]) for side in range(4)
        )
        return (
            (z >= self.bottom_z)
            & (z <= self.top_z)
            & (x <= plus_x)
            & (-x <= minus_x)
            & (y <= plus_y)
            & (-y <= minus_y)
        )


def _body_collision_geoms(model: mujoco.MjModel, body_id: int) -> list[int]:
    return [
        geom_id
        for geom_id in range(model.ngeom)
        if int(model.geom_bodyid[geom_id]) == body_id
        and (int(model.geom_contype[geom_id]) or int(model.geom_conaffinity[geom_id]))
    ]


def _body_frame_aabb(model: mujoco.MjModel, geom_ids: list[int]) -> tuple[np.ndarray, np.ndarray]:
    corners = np.array(np.meshgrid([-1.0, 1.0], [-1.0, 1.0], [-1.0, 1.0])).reshape(3, -1).T
    points = []
    for geom_id in geom_ids:
        mesh_id = int(model.geom_dataid[geom_id])
        if int(model.geom_type[geom_id]) == int(mujoco.mjtGeom.mjGEOM_MESH) and mesh_id >= 0:
            # Mesh vertices, not geom_aabb: a mesh geom's frame is its inertia
            # frame, and its rotated box would overstate the extent.
            start = int(model.mesh_vertadr[mesh_id])
            local = model.mesh_vert[start : start + int(model.mesh_vertnum[mesh_id])]
        else:
            center, half = model.geom_aabb[geom_id, :3], model.geom_aabb[geom_id, 3:]
            local = center + corners * half
        rot = np.zeros(9)
        mujoco.mju_quat2Mat(rot, model.geom_quat[geom_id])
        points.append(local @ rot.reshape(3, 3).T + model.geom_pos[geom_id])
    stacked = np.concatenate(points, axis=0)
    return stacked.min(axis=0), stacked.max(axis=0)


def _ray_distance(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    geom_ids: list[int],
    origin: np.ndarray,
    direction: np.ndarray,
) -> float:
    """Distance to the nearest of ``geom_ids`` along a world-frame ray, inf on a miss."""

    nearest = np.inf
    for geom_id in geom_ids:
        if int(model.geom_type[geom_id]) == int(mujoco.mjtGeom.mjGEOM_MESH):
            distance = mujoco.mj_rayMesh(model, data, geom_id, origin, direction)
        else:
            distance = mujoco.mju_rayGeom(
                data.geom_xpos[geom_id],
                data.geom_xmat[geom_id],
                model.geom_size[geom_id],
                origin,
                direction,
                int(model.geom_type[geom_id]),
            )
        if distance >= 0.0:
            nearest = min(nearest, float(distance))
    return nearest


def measure_bin_interior(model: mujoco.MjModel, body_name: str) -> BinInterior:
    """Measure a bin's inside by casting rays at its collision geometry.

    The probe axis is the vertical line through the centre of the bin's
    collision bounding box. A ray cast down it finds the floor top. Every
    ``_WALL_PROBE_STEP_M`` above the floor, four horizontal rays find the
    inner wall faces, up to the rim (the top of the collision geometry).
    """

    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    if body_id < 0:
        raise ValueError(f"Body {body_name!r} not found in model")
    geom_ids = _body_collision_geoms(model, body_id)
    if not geom_ids:
        raise ValueError(f"Body {body_name!r} has no collision geoms")

    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    body_pos = np.array(data.xpos[body_id])
    body_rot = np.array(data.xmat[body_id]).reshape(3, 3)

    aabb_min, aabb_max = _body_frame_aabb(model, geom_ids)
    axis_xy = 0.5 * (aabb_min[:2] + aabb_max[:2])
    above = float(aabb_max[2]) + _WALL_PROBE_STEP_M
    floor_drop = _ray_distance(
        model,
        data,
        geom_ids,
        body_pos + body_rot @ np.array([axis_xy[0], axis_xy[1], above]),
        body_rot @ np.array([0.0, 0.0, -1.0]),
    )
    if not np.isfinite(floor_drop):
        raise ValueError(f"Bin {body_name!r} has no floor under its centre")
    floor_z = above - floor_drop

    levels: list[float] = []
    distances: list[np.ndarray] = []
    for z in np.arange(floor_z + 0.5 * _WALL_PROBE_STEP_M, above, _WALL_PROBE_STEP_M):
        origin = body_pos + body_rot @ np.array([axis_xy[0], axis_xy[1], z])
        hits = np.array(
            [
                _ray_distance(model, data, geom_ids, origin, body_rot @ direction)
                for direction in _WALL_PROBE_DIRECTIONS
            ]
        )
        if not np.isfinite(hits).any():
            break
        levels.append(float(z))
        distances.append(hits)
    if not levels or not np.isfinite(distances[0]).all():
        raise ValueError(f"Bin {body_name!r} is not walled on all four sides at its floor")

    wall_distances = np.array(distances)
    for k in range(1, len(wall_distances)):
        open_sides = ~np.isfinite(wall_distances[k])
        wall_distances[k, open_sides] = wall_distances[k - 1, open_sides]
    return BinInterior(
        axis_xy=np.asarray(axis_xy, dtype=np.float64),
        bottom_z=float(aabb_min[2]),
        top_z=float(aabb_max[2]),
        levels_z=np.asarray(levels, dtype=np.float64),
        wall_distances=wall_distances,
    )


class LegoBlocksSortingEvaluator:
    """Score success when every active block is inside its own color's bin.

    Sorted means the block centre is inside the bin's measured inside (see
    ``BinInterior``). A centre above the top of the walls does not count, so a
    block lying on a rim or perched on a pile above the rim is not sorted;
    blocks stacked inside the bin below the rim are. The ``*_goal_region``
    sites in the scene are a smaller hand-set box from before 3.3.0 and are
    only a visual aid now.
    """

    def __init__(
        self,
        *,
        model: mujoco.MjModel,
        spec: SimTaskSpec,
    ) -> None:
        self.model = model
        self.spec = spec
        self._block_qpos_addrs: dict[str, np.ndarray] = {}
        self._bin_qpos_addrs: dict[str, int] = {}
        self.bin_interiors: dict[str, BinInterior] = {}
        self.block_names: dict[str, list[str]] = {}
        for color in _LEGO_COLORS:
            names, addrs = self._resolve_block_qpos_addrs(model, color)
            self.block_names[color] = names
            self._block_qpos_addrs[color] = addrs
            self._bin_qpos_addrs[color] = self._resolve_joint_qpos_addr(
                model,
                f"{color}_lego_sorting_bin_joint",
            )
            self.bin_interiors[color] = measure_bin_interior(
                model,
                f"{color}_lego_sorting_bin",
            )
        self.reset(nworld=1)

    def reset(self, *, nworld: int = 1) -> None:
        self._nworld = int(nworld)
        self._ever_success = np.zeros((self._nworld,), dtype=bool)
        self._active = {
            color: np.ones((self._nworld, len(names)), dtype=bool)
            for color, names in self.block_names.items()
        }

    def set_active_object_joints(self, active_joints_by_world: Any) -> None:
        """Score only each world's active blocks; the rest sit parked off the table."""
        if self._nworld == 1 and active_joints_by_world and isinstance(active_joints_by_world[0], str):
            active_joints_by_world = [active_joints_by_world]
        for world, joints in enumerate(active_joints_by_world):
            active = set(joints)
            for color, names in self.block_names.items():
                self._active[color][world] = [f"{name}_joint" in active for name in names]

    @staticmethod
    def _resolve_block_qpos_addrs(
        model: mujoco.MjModel,
        color: str,
    ) -> tuple[list[str], np.ndarray]:
        entries: list[tuple[int, str, int]] = []
        pattern = re.compile(rf"{re.escape(color)}_lego_(\d+)_joint")
        for joint_id in range(model.njnt):
            joint_name = model.jnt(joint_id).name
            if not joint_name:
                continue
            match = pattern.fullmatch(joint_name)
            if match is None:
                continue
            index = int(match.group(1))
            entries.append((index, f"{color}_lego_{index}", int(model.jnt_qposadr[joint_id])))

        if not entries:
            raise ValueError(f"No {color}_lego_*_joint freejoints found in model")

        entries.sort(key=lambda item: item[0])
        names = [name for _, name, _ in entries]
        addrs = np.asarray([addr for _, _, addr in entries], dtype=np.int32)
        return names, addrs

    @staticmethod
    def _resolve_joint_qpos_addr(model: mujoco.MjModel, joint_name: str) -> int:
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        if joint_id < 0:
            raise ValueError(f"Joint {joint_name!r} not found in model")
        if model.jnt_type[joint_id] != mujoco.mjtJoint.mjJNT_FREE:
            raise ValueError(f"Joint {joint_name!r} must be a free joint")
        return int(model.jnt_qposadr[joint_id])

    def _inside_bin(
        self,
        positions: np.ndarray,
        qpos_batch: np.ndarray,
        color: str,
    ) -> np.ndarray:
        bin_qpos_addr = self._bin_qpos_addrs[color]
        bin_pos = qpos_batch[:, bin_qpos_addr: bin_qpos_addr + 3]
        bin_quat = qpos_batch[:, bin_qpos_addr + 3: bin_qpos_addr + 7]
        rel_world = positions - bin_pos[:, None, :]
        rot_world_from_bin = _quat_to_rotmat_batch(bin_quat)
        rel_bin = np.einsum("bij,bnj->bni", np.swapaxes(rot_world_from_bin, 1, 2), rel_world)
        return self.bin_interiors[color].contains(rel_bin)

    def evaluate_qpos_batch(self, qpos_batch: np.ndarray) -> TaskEvalResult:
        qpos_batch = np.asarray(qpos_batch, dtype=np.float32)
        if qpos_batch.ndim != 2 or qpos_batch.shape[1] != self.model.nq:
            raise ValueError(
                f"Expected qpos batch shape (B, {self.model.nq}), got {qpos_batch.shape}"
            )
        if qpos_batch.shape[0] != self._nworld:
            self.reset(nworld=qpos_batch.shape[0])

        num_correct = np.zeros((qpos_batch.shape[0],), dtype=np.int32)
        num_wrong_bin = np.zeros((qpos_batch.shape[0],), dtype=np.int32)
        metrics: dict[str, np.ndarray] = {}
        total_blocks = np.zeros((qpos_batch.shape[0],), dtype=np.int32)
        for color in _LEGO_COLORS:
            positions = np.stack(
                [qpos_batch[:, addr : addr + 3] for addr in self._block_qpos_addrs[color]],
                axis=1,
            )
            active = self._active[color]
            in_matching_bin = active & self._inside_bin(positions, qpos_batch, color)
            color_sorted = in_matching_bin.sum(axis=1).astype(np.int32)
            metrics[f"num_{color}_sorted"] = color_sorted
            num_correct += color_sorted
            total_blocks += active.sum(axis=1)

            for other_color in _LEGO_COLORS:
                if other_color == color:
                    continue
                num_wrong_bin += (active & self._inside_bin(positions, qpos_batch, other_color)).sum(
                    axis=1
                ).astype(np.int32)

        success = (num_correct == total_blocks) & (num_wrong_bin == 0)
        self._ever_success |= success
        metrics.update(
            {
                "num_correct": num_correct,
                "num_wrong_bin": num_wrong_bin,
                "ever_success": self._ever_success.copy(),
            }
        )
        return TaskEvalResult(
            reward=(num_correct / np.maximum(total_blocks, 1)).astype(np.float32),
            success=success,
            metrics=metrics,
        )
