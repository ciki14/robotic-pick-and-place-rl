"""DDPG replay of real and verified hindsight transitions under the episode schedule."""

import numpy as np
import torch

from goal_relabel_trial.train import ACTION_DIM, STATE_DIM, encode_hindsight


class ReplayBuffer:
    def __init__(self, capacity, rng):
        if capacity < 1:
            raise ValueError("Replay capacity must be positive.")
        self.capacity = capacity
        self.rng = rng
        self._data = (
            np.empty((capacity, STATE_DIM), dtype=np.float32),
            np.empty((capacity, ACTION_DIM), dtype=np.float32),
            np.empty(capacity, dtype=np.float32),
            np.empty((capacity, STATE_DIM), dtype=np.float32),
            np.empty(capacity, dtype=bool),
        )
        # A zero admission probability marks a real transition.
        self._admission = np.empty(capacity, dtype=np.float64)
        self._real_slots = np.empty(capacity, dtype=np.intp)
        self._real_positions = np.empty(capacity, dtype=np.intp)
        self.real_size = 0
        self._size = 0
        self._next = 0

    def __len__(self):
        return self._size

    @property
    def her_size(self):
        return self._size - self.real_size

    def _append(self, transition, admission):
        slot = self._next
        if self._size == self.capacity and self._admission[slot] == 0 and self.real_size == 1 and admission > 0:
            # Keep one real example available even if a single HER path fills the buffer.
            if self.capacity == 1:
                return False
            slot = (slot + 1) % self.capacity
        if self._size == self.capacity and self._admission[slot] == 0:
            self.real_size -= 1
            position = self._real_positions[slot]
            moved = self._real_slots[self.real_size]
            self._real_slots[position] = moved
            self._real_positions[moved] = position
        if admission == 0:
            self._real_positions[slot] = self.real_size
            self._real_slots[self.real_size] = slot
            self.real_size += 1
        for column, value in zip(self._data, transition):
            column[slot] = value
        self._admission[slot] = admission
        self._next = (slot + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)
        return True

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
            self._append(transition, admission=0.0)

    def add_hindsight(self, paths, keep_probability):
        """Store paths already admitted by the per-episode cosine schedule."""
        if not 0 <= keep_probability <= 1:
            raise ValueError("HER keep probability must be between zero and one.")
        if not paths or keep_probability == 0:
            return 0
        (states, next_states, rewards, terminals, _), actions = encode_hindsight(paths, "cpu", bounded_actions=True)
        columns = (states, actions, rewards, next_states, terminals)
        # A confirmed grasp switches phase. Only a true task terminal stops bootstrapping.
        transitions = zip(*(column.squeeze(1).numpy() for column in columns))
        return sum(self._append(transition, keep_probability) for transition in transitions)

    def sample(self, batch_size, keep_probability, device):
        """Sample with replacement. Real transitions fill draws lost to HER annealing."""
        if batch_size < 1 or self.real_size == 0:
            raise ValueError("Sampling requires a positive batch size and at least one real transition.")
        if not 0 <= keep_probability <= 1:
            raise ValueError("HER keep probability must be between zero and one.")
        her_draws = 0
        if keep_probability == 0:
            slots = self._real_slots[self.rng.integers(self.real_size, size=batch_size)]
        else:
            slots = self.rng.integers(self._size, size=batch_size)
            admission = self._admission[slots]
            candidates = np.flatnonzero(admission > 0)
            # Admission already applied p_then to the full trajectory. Thin old draws
            # only by p_now / p_then, so fresh hindsight is not annealed twice.
            previous = admission[candidates]
            chances = np.minimum(keep_probability, previous) / previous
            rejected = candidates[self.rng.random(len(candidates)) >= chances]
            slots[rejected] = self._real_slots[self.rng.integers(self.real_size, size=len(rejected))]
            her_draws = len(candidates) - len(rejected)
        batch = tuple(torch.as_tensor(column[slots], device=device) for column in self._data)
        return batch, her_draws
