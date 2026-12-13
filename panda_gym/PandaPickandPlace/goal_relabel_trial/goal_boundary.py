"""Visualize the complete volume available to the held box at the goal."""

import numpy as np
import pybullet as p


def boundary_mesh(box_size, tolerance):
    """Trace the six seams of a box expanded by a Euclidean tolerance ball.

    A translated box fits in this rounded box iff its center displacement is
    at most the tolerance, provided both have the same orientation. The task
    uses a strict inequality. Thin mesh tubes also render in Bullet DIRECT.
    """
    half = np.asarray(box_size, dtype=float) / 2
    if half.shape != (3,) or not np.isfinite(half).all() or np.any(half <= 0):
        raise ValueError("Expected three positive finite box dimensions.")
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("Expected a positive finite goal tolerance.")

    # Each ring runs along four straight sections and four quarter circles.
    # Ring planes pass through the original box's two faces on each axis.
    angle = np.linspace(0, np.pi / 2, 13)
    corners = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]])
    phi = (angle[None, :] + np.arange(4)[:, None] * np.pi / 2).ravel()
    radial = np.column_stack((np.cos(phi), np.sin(phi)))
    signs = np.repeat(corners, len(angle), axis=0)
    tube_radius = min(0.00135, tolerance / 10)
    theta = np.arange(8) * (2 * np.pi / 8)
    rings = []
    for axis in range(3):
        plane = [(axis + 1) % 3, (axis + 2) % 3]
        center = signs * half[plane] + tolerance * radial
        for sign in (-1, 1):
            ring = np.empty((len(phi), len(theta), 3))
            ring[:, :, axis] = sign * half[axis] + tube_radius * np.sin(theta)
            ring[:, :, plane] = center[:, None, :] + tube_radius * np.cos(theta)[None, :, None] * radial[:, None, :]
            rings.append(ring)
    vertices = np.asarray(rings).reshape(-1, 3)
    a = np.arange(len(vertices)).reshape(len(rings), len(phi), len(theta))
    b = np.roll(a, -1, axis=1)
    c = np.roll(b, -1, axis=2)
    d = np.roll(a, -1, axis=2)
    indices = np.stack((a, b, c, a, c, d), axis=-1).ravel()
    return vertices, indices


class GoalBoundary:
    """One collision-free wireframe per rendered environment."""

    def __init__(self, task, box_size):
        self.task = task
        sim = task.sim
        self.client = sim.physics_client
        self.box_id = sim._bodies_idx["object"]
        vertices, indices = boundary_mesh(box_size, task.distance_threshold)
        shape = self.client.createVisualShape(
            p.GEOM_MESH, vertices=vertices.tolist(), indices=indices.tolist(),
            rgbaColor=(1.0, 0.53, 0.025, 1.0), specularColor=(0.12, 0.12, 0.12),
        )
        self.body_id = self.client.createMultiBody(
            baseMass=0, baseCollisionShapeIndex=-1, baseVisualShapeIndex=shape,
            basePosition=task.get_goal(),
        )
        # Keep the native target pose and the task's goal unchanged.
        self.client.changeVisualShape(sim._bodies_idx["target"], -1, rgbaColor=(0, 0, 0, 0))
        self.sync()

    def sync(self):
        """Keep the center at the goal and follow the actual object's rotation."""
        _, orientation = self.client.getBasePositionAndOrientation(self.box_id)
        self.client.resetBasePositionAndOrientation(self.body_id, self.task.get_goal(), orientation)
