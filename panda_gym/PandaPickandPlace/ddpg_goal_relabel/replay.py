"""FIFO replay with uniform and proportional sampling of real and verified HER data."""

import numpy as np
import torch

from goal_relabel_trial.train import ACTION_DIM, STATE_DIM, encode_hindsight
from goal_relabel_trial.relative_geometry import HEAD_GEOMETRY_DIMS


class ReplayBuffer:
    def __init__(self, capacity, rng, *, alpha=0.6, epsilon=1e-6, head_geometry="none"):
        if capacity < 1:
            raise ValueError("Replay capacity must be positive.")
        self.capacity = capacity
        self.rng = rng
        self.head_geometry = head_geometry
        state_dim = STATE_DIM + HEAD_GEOMETRY_DIMS[head_geometry]
        if not 0 <= alpha <= 1 or not 0 < epsilon < np.inf:
            raise ValueError("PER alpha must be in [0, 1] and epsilon must be positive and finite.")
        self.alpha = alpha
        self.epsilon = epsilon
        # A sum tree gives prefix-mass sampling; the minimum tree normalizes importance
        # weights against the least likely populated slot. Unused leaves have zero mass.
        self._leaf_start = 1 << (capacity - 1).bit_length()
        self._mass = np.zeros(2 * self._leaf_start, dtype=np.float64)
        self._minimum = np.full_like(self._mass, np.inf)
        self._max_mass_seen = 1.0
        self._data = (
            np.empty((capacity, state_dim), dtype=np.float32),
            np.empty((capacity, ACTION_DIM), dtype=np.float32),
            np.empty(capacity, dtype=np.float32),
            np.empty((capacity, state_dim), dtype=np.float32),
            np.empty(capacity, dtype=bool),
        )
        self._is_her = np.empty(capacity, dtype=bool)
        self._size = 0
        self._next = 0

    def __len__(self):
        return self._size

    @property
    def her_size(self):
        return int(np.count_nonzero(self._is_her[:self._size]))

    @property
    def real_size(self):
        return self._size - self.her_size

    def _append(self, transition, is_her):
        slot = self._next
        for column, value in zip(self._data, transition):
            column[slot] = value
        self._is_her[slot] = is_her
        self._set_masses(np.array([slot]), self._max_mass_seen)
        self._next = (slot + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def _set_masses(self, slots, masses):
        nodes = slots + self._leaf_start
        self._mass[nodes] = masses
        self._minimum[nodes] = masses
        while nodes[0] > 1:
            nodes = np.unique(nodes // 2)
            left = 2 * nodes
            self._mass[nodes] = self._mass[left] + self._mass[left + 1]
            self._minimum[nodes] = np.minimum(self._minimum[left], self._minimum[left + 1])

    def add_real(self, state, action, reward, next_state, terminal):
        """Store one real transition or a batch, including failures."""
        columns = []
        for value, storage in zip((state, action, reward, next_state, terminal), self._data):
            if isinstance(value, torch.Tensor):
                value = value.detach().cpu().numpy()
            array = np.asarray(value, dtype=storage.dtype)
            columns.append(array.reshape(-1, *storage.shape[1:]))
        if any(len(column) != len(columns[0]) for column in columns):
            raise ValueError("Real transition columns have different batch sizes.")
        for transition in zip(*columns):
            self._append(transition, is_her=False)

    def add_hindsight(self, paths):
        """Store complete paths admitted at generation time."""
        if not paths:
            return 0
        (states, next_states, rewards, terminals, _), actions = encode_hindsight(
            paths, "cpu", bounded_actions=True, head_geometry=self.head_geometry)
        columns = (states, actions, rewards, next_states, terminals)
        # A confirmed grasp switches phase. Only a true task terminal stops bootstrapping.
        transitions = zip(*(column.squeeze(1).numpy() for column in columns))
        for transition in transitions:
            self._append(transition, is_her=True)
        return len(states)

    def sample(self, batch_size, device):
        """Draw uniformly with replacement, including past HER until it is overwritten."""
        if batch_size < 1 or self._size == 0:
            raise ValueError("Sampling requires a positive batch size and a nonempty buffer.")
        slots = self.rng.integers(self._size, size=batch_size)
        return self._batch(slots, device)

    def _batch(self, slots, device):
        her_draws = int(np.count_nonzero(self._is_her[slots]))
        batch = tuple(torch.as_tensor(column[slots], device=device) for column in self._data)
        return batch, her_draws

    def sample_prioritized(self, batch_size, beta, device):
        if batch_size < 1 or self._size == 0 or not 0 <= beta <= 1:
            raise ValueError("PER sampling requires a positive batch size, data, and beta in [0, 1].")
        # Sample prefix sums in parallel, one level of the tree at a time.
        residual = self.rng.random(batch_size) * self._mass[1]
        nodes = np.ones(batch_size, dtype=np.intp)
        while nodes[0] < self._leaf_start:
            left = nodes * 2
            left_mass = self._mass[left]
            right = residual >= left_mass
            residual -= np.where(right, left_mass, 0.0)
            nodes = left + right
        slots = nodes - self._leaf_start
        weights = (self._minimum[1] / self._mass[nodes]) ** beta
        batch, her_draws = self._batch(slots, device)
        return batch, her_draws, slots, torch.as_tensor(weights, dtype=torch.float32, device=device)

    def update_priorities(self, indices, td_errors):
        """Use the largest absolute TD error for repeated draws of the same slot."""
        slots = np.asarray(indices)
        if isinstance(td_errors, torch.Tensor):
            td_errors = td_errors.detach().cpu().numpy()
        errors = np.asarray(td_errors, dtype=np.float64).reshape(-1)
        if (slots.ndim != 1 or not np.issubdtype(slots.dtype, np.integer) or len(slots) != len(errors)
                or np.any(slots < 0) or np.any(slots >= self._size) or not np.isfinite(errors).all()):
            raise ValueError("PER updates require one finite TD error for each valid buffer index.")
        if not len(slots):
            return
        unique_slots, groups = np.unique(slots, return_inverse=True)
        maximum_errors = np.zeros(len(unique_slots), dtype=np.float64)
        np.maximum.at(maximum_errors, groups, np.abs(errors))
        masses = (maximum_errors + self.epsilon) ** self.alpha
        self._max_mass_seen = max(self._max_mass_seen, float(masses.max()))
        self._set_masses(unique_slots, masses)
