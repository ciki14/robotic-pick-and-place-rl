"""Panda mesh contacts and swept clearance for moving wrists and fingers."""

from functools import lru_cache
from threading import Lock

import numpy as np
import pybullet as bullet
import pybullet_data
from panda_gym.envs.robots.panda import Panda
from panda_gym.pybullet import PyBullet
from pybullet_utils.bullet_client import BulletClient
from scipy.spatial.transform import Rotation

if __package__:
    from .action_bounds import GRIPPER_STEP_METERS, MAX_APERTURE
    from .reward_rules import FINGERS, classify_contact, grasp_alignment, inner_pad_links
else:
    from action_bounds import GRIPPER_STEP_METERS, MAX_APERTURE
    from reward_rules import FINGERS, classify_contact, grasp_alignment, inner_pad_links


_HAND_LINKS = (8, 9, 10)
_FINGER_JOINTS = (9, 10)
_PHYSICS_DT = 0.002
OPEN_WIDTH = MAX_APERTURE
_OPEN_JOINTS = (OPEN_WIDTH / 2, OPEN_WIDTH / 2)
# The unloaded Panda finger position controller reduces its error by 10% at
# each 2 ms Bullet step. Interpolate through those substep positions in time.
FINGER_SERVO_RATE = np.log(0.9) / _PHYSICS_DT
_CLEARANCE = 0.00025  # Numerical guard, in addition to Bullet's collision margins.
_RESOLUTION = 0.0005  # Ambiguous motion below this bound is conservatively rejected.
_WITNESS_RESOLUTION = 0.0001  # Stop looking for a witness once the motion bound is 0.1 mm.


def opening_width(initial_width, elapsed_s):
    """Unloaded total aperture after a full-open command held for elapsed_s."""
    return initial_width + (OPEN_WIDTH - initial_width) * -np.expm1(FINGER_SERVO_RATE * elapsed_s)


def gripper_target_command(width, *, opening):
    """Normalized Panda width increment to the selected physical stop."""
    target = np.float32(OPEN_WIDTH if opening else 0)
    return (target - np.float32(width)) / np.float32(GRIPPER_STEP_METERS)


class _HandGeometry:
    """Keep the wrist fixed; pose its URDF fingers and transform the cuboid relative to it."""

    def __init__(self, size):
        self.lock = Lock()
        self.client = client = BulletClient(connection_mode=bullet.DIRECT)
        client.setAdditionalSearchPath(pybullet_data.getDataPath())
        self.robot = client.loadURDF("franka_panda/panda.urdf", useFixedBase=True)
        self.joints = None
        self.set_aperture(_OPEN_JOINTS)
        ref = client.getLinkState(self.robot, 11, computeForwardKinematics=True)
        self.center = np.array(ref[0])
        self.rotation = Rotation.from_quat(ref[1])
        # World-space AABB corners bound the distance of every point of the
        # palm and fingers to link 11, including the native collision margins.
        radius = 0.0
        # A finger mesh translates along its prismatic joint. Its maximum
        # radius over the full travel is attained at one of the endpoints.
        for joints in ((0.0, 0.0), _OPEN_JOINTS):
            self.set_aperture(joints)
            for link in _HAND_LINKS:
                low, high = np.asarray(client.getAABB(self.robot, link))
                extent = np.maximum(abs(low - self.center), abs(high - self.center))
                radius = max(radius, np.linalg.norm(extent))
        self.radius = radius
        shape = client.createCollisionShape(bullet.GEOM_BOX, halfExtents=np.asarray(size) / 2)
        self.box = client.createMultiBody(baseMass=0, baseCollisionShapeIndex=shape)

    def set_aperture(self, joints):
        if self.joints != joints:
            for link, position in zip((9, 10), joints):
                self.client.resetJointState(self.robot, link, position)
            self.joints = joints

    def place_box(self, position, quat, cube, cube_rotation):
        transform = self.rotation * Rotation.from_quat(quat).inv()
        center = self.center + transform.apply(cube - position)
        rotation = (transform * cube_rotation).as_quat()
        self.client.resetBasePositionAndOrientation(self.box, center, rotation)
        return center, rotation

    def closest_points(self, position, quat, cube, cube_rotation, limit):
        self.place_box(position, quat, cube, cube_rotation)
        return self.client.getClosestPoints(self.robot, self.box, distance=limit)

    def separation(self, position, quat, width, cube, cube_rotation, limit):
        joint = 0.5 * width
        self.set_aperture((joint, joint))
        contacts = self.closest_points(position, quat, cube, cube_rotation, limit)
        return min((p[8] for p in contacts if p[3] in _HAND_LINKS), default=np.inf)


@lru_cache(maxsize=2)
def _hand_for_size(size):
    return _HandGeometry(size)


@lru_cache(maxsize=1)
def _loaded_simulator():
    return PyBullet(render_mode="rgb_array", renderer="Tiny"), Lock()


def loaded_finger_positions(hand, quat, cube, cube_rotation, object_size, start_width, durations,
                            *, failure=None, bounded_actions=False):
    """Return each loaded (left, right) joint pair after a full-close control action.

    The first action starts at start_width. Later actions continue the same
    pinch. Only the prefix with opposing positive pad forces at each action
    endpoint and a box that stays within the rigid carry tolerance is returned.
    A forbidden contact adds its rejecting phase to the optional failure dict.
    """
    positions, quats, cube, size = _validated_poses([hand], [quat], cube, cube_rotation, object_size)
    durations = np.asarray(durations, dtype=float)
    if durations.ndim != 1 or not np.isfinite(durations).all() or np.any(durations < 0):
        raise ValueError("Closing durations must be a sequence of finite nonnegative times.")
    if not np.isfinite(start_width) or not -1e-6 <= start_width <= OPEN_WIDTH + 1e-6:
        raise ValueError("Starting aperture must be a finite total finger width in [0, 0.08].")
    sim, lock = _loaded_simulator()
    client = sim.physics_client
    result = []
    with lock:
        # RestoreState retains some motor/solver history. Recreate both bodies
        # so the previous donor cannot change this trajectory's measurements.
        client.resetSimulation()
        client.setAdditionalSearchPath(pybullet_data.getDataPath())
        client.setTimeStep(_PHYSICS_DT)
        # A suspended synthetic box stays at its assigned pose until the jaws load.
        client.setGravity(0, 0, 0)
        # Actual Cartesian control permits the small wrist motions that determine
        # how many inner-pad contacts share the load during a pinch.
        panda = Panda(sim, base_position=np.array([-0.6, 0.0, 0.0]))
        panda.reset()
        robot = sim._bodies_idx[panda.body_name]
        wrist_position, wrist_quat = client.getLinkState(robot, panda.ee_link, computeForwardKinematics=True)[:2]
        transform = Rotation.from_quat(wrist_quat) * Rotation.from_quat(quats[0]).inv()
        start_center = wrist_position + transform.apply(cube - positions[0])
        start_rotation = (transform * cube_rotation).as_quat()
        shape = client.createCollisionShape(bullet.GEOM_BOX, halfExtents=size / 2)
        box = client.createMultiBody(baseMass=1.0, baseCollisionShapeIndex=shape,
                                     basePosition=start_center, baseOrientation=start_rotation)
        box_radius = np.linalg.norm(size) / 2
        width = float(np.clip(start_width, 0, OPEN_WIDTH))
        for joint in _FINGER_JOINTS:
            client.resetJointState(robot, joint, width / 2)
        for duration in durations:
            close = gripper_target_command(panda.get_fingers_width(), opening=False) if bounded_actions else -1.
            panda.set_action(np.array([0., 0., 0., close], dtype=np.float32))
            nearest = round(duration / _PHYSICS_DT)
            if np.isclose(duration, nearest * _PHYSICS_DT, rtol=1e-7, atol=1e-12):
                steps, remainder = nearest, 0.0
            else:
                steps = int(duration / _PHYSICS_DT)
                remainder = duration - steps * _PHYSICS_DT
            partial = remainder > 0
            num_steps = steps + int(partial)
            if not num_steps:
                if not result:
                    break
                result.append(result[-1])
                continue
            for i in range(num_steps):
                if i == steps:
                    client.setTimeStep(remainder)
                client.stepSimulation()
                center, rotation = client.getBasePositionAndOrientation(box)
                # Bound the motion of every corner by translation plus the
                # rotation chord. A 3 mm shove also invalidates a native close.
                dot = np.clip(np.dot(start_rotation, rotation), -1.0, 1.0)
                drift = np.linalg.norm(center - start_center) + 2 * box_radius * np.sqrt(1 - dot * dot)
                geometry = [p for p in client.getClosestPoints(robot, box, distance=1e-8)
                            if p[3] in _HAND_LINKS and p[8] <= 0]
                links = {p[3] for p in geometry}
                loaded = set()
                if links:
                    manifold = client.getContactPoints(robot, box)
                    loaded = {p[3] for p in manifold if p[3] in links and p[8] <= 0 and p[9] > 0}
                    wrist, wrist_quat = client.getLinkState(robot, panda.ee_link, computeForwardKinematics=True)[:2]
                    aligned, matches = grasp_alignment(wrist, wrist_quat, panda.get_fingers_width(), center,
                                                       rotation, size)
                    pads = inner_pad_links(geometry, wrist_quat)
                    contact = classify_contact(links, pad_links=pads, closing=True, holding=bool(result),
                                               aligned=aligned, width_matches=matches, loaded_links=loaded)
                    if contact == "collision":
                        if failure is not None:
                            failure["reason"] = "carry_collision" if result else "close_collision"
                        return np.asarray(result, dtype=float).reshape(-1, 2)
                    loaded.intersection_update(pads)
                if drift > 0.003:
                    return np.asarray(result, dtype=float).reshape(-1, 2)
            if loaded != FINGERS:
                break
            joints = tuple(s[0] for s in client.getJointStates(robot, _FINGER_JOINTS))
            if not all(-1e-6 <= joint <= OPEN_WIDTH / 2 + 1e-6 for joint in joints):
                break
            result.append(joints)
            if partial:
                client.setTimeStep(_PHYSICS_DT)
    return np.asarray(result, dtype=float).reshape(-1, 2)


def _validated_poses(hand_positions, hand_quats, cube_position, cube_rotation, object_size):
    positions = np.asarray(hand_positions, dtype=float)
    if positions.ndim != 2 or positions.shape[1] != 3 or len(positions) == 0:
        raise ValueError("Expected at least one 3-D link-11 position")
    quats = np.asarray(hand_quats, dtype=float)
    cube = np.asarray(cube_position, dtype=float)
    size = np.asarray(object_size, dtype=float)
    if quats.shape != (len(positions), 4) or cube.shape != (3,) or size.shape != (3,):
        raise ValueError("Expected matching xyzw quaternions and 3-D cube position and size")
    if (not all(np.isfinite(v).all() for v in (positions, quats, cube, size))
            or np.any(size <= 0) or not cube_rotation.single):
        raise ValueError("Expected finite poses, positive edge lengths and a single cube rotation")
    return positions, Rotation.from_quat(quats).as_quat(), cube, size


def forbidden_contacts(hand_position, hand_quat, aperture, cube_position, cube_rotation, object_size):
    """Return Bullet closest-point records with signed distance <= 0 (robot A, cube B).

    A scalar aperture is the total width, split equally between the jaws.
    A pair supplies the measured positions of joints 9 and 10 respectively.
    Contact positions, contact normal on B and tangent directions are expressed
    in the caller's world frame. Body IDs belong to the geometry client. Force
    fields from a geometric nearest-point query are not measured contact forces.
    """
    positions, quats, cube, size = _validated_poses(
        [hand_position], [hand_quat], cube_position, cube_rotation, object_size)
    opening = np.asarray(aperture, dtype=float)
    if opening.ndim == 0:
        opening = np.repeat(opening / 2.0, 2)
    if opening.shape != (2,) or not np.isfinite(opening).all():
        raise ValueError("Expected finite total width or a pair of measured finger joint positions")
    hand = _hand_for_size(tuple(size))
    with hand.lock:
        hand.set_aperture(tuple(opening))
        contacts = hand.closest_points(positions[0], quats[0], cube, cube_rotation, _CLEARANCE)
        world_rotation = Rotation.from_quat(quats[0]) * hand.rotation.inv()
        records = []
        for contact in contacts:
            if contact[3] not in _HAND_LINKS or contact[8] > 0.0:
                continue
            row = list(contact)
            for idx in (5, 6):
                row[idx] = tuple(positions[0] + world_rotation.apply(np.asarray(row[idx]) - hand.center))
            for idx in (7, 11, 13):
                row[idx] = tuple(world_rotation.apply(row[idx]))
            records.append(tuple(row))
        return tuple(records)


def forbidden_links(hand_position, hand_quat, aperture, cube_position, cube_rotation, object_size):
    """Return the IDs of all confirmed palm/finger contacts."""
    contacts = forbidden_contacts(hand_position, hand_quat, aperture, cube_position, cube_rotation, object_size)
    return frozenset(row[3] for row in contacts)


def _first_blocked(hand_positions, hand_quats, cube_position, cube_rotation, object_size,
                   witnessed, apertures, durations):
    positions, quats, cube, size = _validated_poses(
        hand_positions, hand_quats, cube_position, cube_rotation, object_size)
    n = len(positions)
    widths = np.full(n, OPEN_WIDTH) if apertures is None else np.asarray(apertures, dtype=float)
    if (widths.shape != (n,) or not np.isfinite(widths).all()
            or np.any(widths < -1e-6) or np.any(widths > OPEN_WIDTH + 1e-6)):
        raise ValueError("Expected one finite Panda aperture in [0, 0.08] per pose")
    widths = np.clip(widths, 0.0, OPEN_WIDTH)
    times = np.full(n - 1, 0.04) if durations is None else np.asarray(durations, dtype=float)
    if (times.shape != (n - 1,) or not np.isfinite(times).all() or np.any(times < 0)
            or np.any((times == 0) & (np.diff(widths) != 0))):
        raise ValueError("Expected nonnegative segment durations and a positive duration for finger movement")
    hand = _hand_for_size(tuple(size))
    cube_radius = np.linalg.norm(size) / 2
    with hand.lock:
        if len(positions) == 1:
            if not witnessed and hand.separation(positions[0], quats[0], widths[0], cube, cube_rotation, _CLEARANCE) <= _CLEARANCE:
                return (0, 0.0)
            return None
        if witnessed and hand.separation(positions[0], quats[0], widths[0], cube, cube_rotation, _CLEARANCE) <= 0:
            return (0, 0.0)
        for i in range(len(positions) - 1):
            right_hit = witnessed and hand.separation(
                positions[i + 1], quats[i + 1], widths[i + 1], cube, cube_rotation, _CLEARANCE) <= 0
            pending = [(positions[i], quats[i], widths[i], 0.0,
                        positions[i + 1], quats[i + 1], widths[i + 1], 1.0, right_hit)]
            while pending:
                p0, q0, w0, t0, p1, q1, w1, t1, right_hit = pending.pop()
                mid = (p0 + p1) * 0.5
                tm = (t0 + t1) * 0.5
                dot = float(q0 @ q1)
                if dot < 0:
                    q1 = -q1
                mid_q = q0 + q1
                mid_q /= np.linalg.norm(mid_q)
                angle_term = np.sqrt(max(0.0, (1.0 - min(1.0, abs(dot))) * 0.5))
                bound = 0.5 * np.linalg.norm(p1 - p0) + 2.0 * hand.radius * angle_term
                mid_width = w0
                if w0 != w1:
                    # Interpolate the servo response through both measured endpoints.
                    # At half time, (1 - exp(kT/2))/(1 - exp(kT)) = 1/(1+exp(kT/2)).
                    half_decay = np.exp(FINGER_SERVO_RATE * times[i] * (tm - t0))
                    mid_width += (w1 - w0) / (1.0 + half_decay)
                    bound += 0.5 * max(abs(mid_width - w0), abs(w1 - mid_width))
                limit = bound + _CLEARANCE
                if not right_hit and np.linalg.norm(mid - cube) > hand.radius + cube_radius + limit:
                    continue
                distance = hand.separation(mid, mid_q, mid_width, cube, cube_rotation, limit)
                if not right_hit and distance > limit:
                    continue
                if witnessed:
                    mid_hit = distance <= 0
                    if bound <= _WITNESS_RESOLUTION:
                        if mid_hit:
                            return (i, tm)
                        if right_hit:
                            return (i, t1)
                        continue
                    if not right_hit and distance > bound:
                        continue
                    # Traverse earlier times first. Once the midpoint is known
                    # to intersect, no later pose can improve the first witness.
                    if not mid_hit:
                        pending.append((mid, mid_q, mid_width, tm, p1, q1, w1, t1, right_hit))
                    pending.append((p0, q0, w0, t0, mid, mid_q, mid_width, tm, mid_hit))
                elif distance <= _CLEARANCE or bound <= _RESOLUTION:
                    return (i, tm)
                else:
                    pending.extend(((mid, mid_q, mid_width, tm, p1, q1, w1, t1, False),
                                    (p0, q0, w0, t0, mid, mid_q, mid_width, tm, False)))
    return None


def open_sweep_is_clear(hand_positions, hand_quats, cube_position, cube_rotation, object_size,
                        *, apertures=None, durations=None):
    """Certify swept clearance for linear wrist translation, shortest-arc rotation and moving fingers.

    Positions are world link-11 centers, quaternions are xyzw, and object_size
    contains full local edge lengths in meters. Unresolved intervals are rejected.
    Apertures are total widths at each pose, defaulting to fully open. Finger
    motion follows the Panda servo between endpoints over each duration (default 40 ms).
    """
    return _first_blocked(hand_positions, hand_quats, cube_position, cube_rotation, object_size,
                          witnessed=False, apertures=apertures, durations=durations) is None


def first_open_collision_hit(hand_positions, hand_quats, cube_position, cube_rotation, object_size,
                             *, apertures=None, durations=None):
    """Return (0-based segment, fraction of elapsed time) for the first witnessed contact.

    Tests both endpoints and adaptively subdivides uncertain intervals. A narrow
    grazing contact below the witness search resolution can remain unresolved;
    None does not certify clearance. One pose has no transition.
    """
    return _first_blocked(hand_positions, hand_quats, cube_position, cube_rotation, object_size,
                          witnessed=True, apertures=apertures, durations=durations)


def first_open_collision(hand_positions, hand_quats, cube_position, cube_rotation, object_size,
                         *, apertures=None, durations=None):
    """Return the first witnessed segment index, or None if no contact was observed."""
    hit = first_open_collision_hit(hand_positions, hand_quats, cube_position, cube_rotation, object_size,
                                   apertures=apertures, durations=durations)
    return None if hit is None else hit[0]
