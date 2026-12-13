"""Uniform and prioritized DDPG replay with a capped share of HER paths."""

from collections import deque
from fractions import Fraction

import numpy as np
import torch

from ddpg_goal_relabel.hindsight import MIN_CARRY_DISTANCE
from goal_relabel_trial.synthetic import GOAL_RADIUS
from goal_relabel_trial.train import ACTION_DIM, STATE_DIM, _actions_in_support, encode, encode_hindsight
from goal_relabel_trial.relative_geometry import HEAD_GEOMETRY_DIMS


DEFAULT_MAX_HER_FRACTION = 0.25


class ReplayBuffer:
    def __init__(self, capacity, rng, *, alpha=0.6, epsilon=1e-6, head_geometry="none",
                 max_her_fraction=DEFAULT_MAX_HER_FRACTION, protect_her=True, protect_demo=True,
                 goal_tolerance=GOAL_RADIUS):
        if capacity < 1:
            raise ValueError("Replay capacity must be positive.")
        if not 0 < goal_tolerance < np.inf:
            raise ValueError("Goal tolerance must be positive and finite.")
        self.goal_tolerance = goal_tolerance
        self.capacity = capacity
        self.rng = rng
        if not 0 <= max_her_fraction <= 1:
            raise ValueError("The maximum HER fraction must be in [0, 1].")
        # Decimal fractions such as 0.58 must admit exactly 58 out of 100.
        self._fraction = Fraction(str(max_her_fraction))
        self.her_paths_evicted = 0
        self.real_grasp_evictions = 0
        self.her_paths_rejected_by_cap = 0
        self.demo_evictions = 0
        self.demo_replaced_by_real_grasp = 0
        self.demo_replaced_by_her = 0
        self.real_rejected_by_protection = 0
        self.demo_rejected_by_protection = 0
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
        self._is_demo = np.zeros(capacity, dtype=bool)
        self._ordinary_fifo = deque()
        self._demo_fifo = deque()
        self._her_fifo = deque()  # Each entry owns every physical slot of a single successful path.
        self.protect_her = protect_her
        self.protect_demo = protect_demo
        self._insertion_order = np.empty(capacity, dtype=np.int64)
        self._next_order = 0
        self._free = list(reversed(range(capacity)))
        # A dense list of occupied slots supports uniform sampling even after
        # an entire HER path is removed to admit a single successful real step.
        self._active_slots = np.empty(capacity, dtype=np.intp)
        self._active_positions = np.full(capacity, -1, dtype=np.intp)
        self._size = 0

    def __len__(self):
        return self._size

    def state_dict(self):
        """Snapshot occupied transitions, slot ownership, priorities, and sampling order."""
        active = self._active_slots[:self._size].copy()
        real = active[~self._is_her[active]]
        real_fifo = real[np.argsort(self._insertion_order[real])]
        return {
            "active": active, "columns": [column[active] for column in self._data],
            "priorities": self._mass[self._leaf_start + active], "max_priority": self._max_mass_seen,
            "free": np.asarray(self._free, dtype=np.intp), "real_fifo": real_fifo,
            "her_fifo": list(self._her_fifo), "rng": self.rng.bit_generator.state,
            "demo_slots": active[self._is_demo[active]],
            "insertion_order": self._insertion_order[active],
            "her_paths_evicted": self.her_paths_evicted, "real_grasp_evictions": self.real_grasp_evictions,
            "her_paths_rejected_by_cap": self.her_paths_rejected_by_cap,
            "demo_evictions": self.demo_evictions, "demo_replaced_by_real_grasp": self.demo_replaced_by_real_grasp,
            "demo_replaced_by_her": self.demo_replaced_by_her,
            "real_rejected_by_protection": self.real_rejected_by_protection,
            "demo_rejected_by_protection": self.demo_rejected_by_protection,
        }

    def load_state_dict(self, state):
        active = state["active"]
        if len(active) + len(state["free"]) != self.capacity:
            raise ValueError("Saved replay buffer capacity differs from the training configuration.")
        real_fifo = np.asarray(state["real_fifo"], dtype=np.intp)
        self._her_fifo = deque(state["her_fifo"])
        order = state.get("insertion_order")
        if order is None:
            # Old protected-HER checkpoints recorded the two FIFO orders separately.
            # Keep each order and give those historical HER paths precedence across sources.
            for age, path in enumerate(self._her_fifo):
                self._insertion_order[path] = age
            self._insertion_order[real_fifo] = len(self._her_fifo) + np.arange(len(real_fifo))
        else:
            if len(order) != len(active):
                raise ValueError("Saved insertion order does not match the occupied replay slots.")
            self._insertion_order[active] = order
        self._next_order = int(np.max(self._insertion_order[active], initial=-1)) + 1
        self._size = len(active)
        self._active_slots[:self._size] = active
        self._active_positions.fill(-1)
        self._active_positions[active] = np.arange(self._size)
        for column, saved in zip(self._data, state["columns"]):
            column[active] = saved
        self._is_her[active] = True
        self._is_her[real_fifo] = False
        self._is_demo.fill(False)
        self._is_demo[state.get("demo_slots", [])] = True
        self._demo_fifo = deque(real_fifo[self._is_demo[real_fifo]])
        self._ordinary_fifo = deque(real_fifo[~self._is_demo[real_fifo]])
        self._free = state["free"].tolist()
        self._mass.fill(0.)
        self._minimum.fill(np.inf)
        if len(active):
            self._set_masses(active, state["priorities"])
        self._max_mass_seen = state["max_priority"]
        self.rng.bit_generator.state = state["rng"]
        self.her_paths_evicted = state["her_paths_evicted"]
        self.real_grasp_evictions = state["real_grasp_evictions"]
        self.her_paths_rejected_by_cap = state["her_paths_rejected_by_cap"]
        self.demo_evictions = state.get("demo_evictions", 0)
        self.demo_replaced_by_real_grasp = state.get("demo_replaced_by_real_grasp", 0)
        self.demo_replaced_by_her = state.get("demo_replaced_by_her", 0)
        self.real_rejected_by_protection = state.get("real_rejected_by_protection", 0)
        self.demo_rejected_by_protection = state.get("demo_rejected_by_protection", 0)

    @property
    def her_size(self):
        return self._size - self.real_size

    @property
    def real_size(self):
        return len(self._ordinary_fifo) + len(self._demo_fifo)

    @property
    def demo_size(self):
        """Number of real transitions whose action came from the pick controller."""
        return len(self._demo_fifo)

    def count_demo_draws(self, slots):
        """Count scripted actions in a sampled batch, including repeated draws."""
        return int(np.count_nonzero(self._is_demo[slots]))

    def _store(self, columns, count, is_her, *, demo=False):
        slots = np.fromiter((self._free.pop() for _ in range(count)), dtype=np.intp, count=count)
        for storage, values in zip(self._data, columns):
            storage[slots] = values
        self._is_her[slots] = is_her
        self._is_demo[slots] = demo
        self._insertion_order[slots] = self._next_order
        self._next_order += 1
        self._active_slots[self._size:self._size + count] = slots
        self._active_positions[slots] = np.arange(self._size, self._size + count)
        self._size += count
        self._set_masses(slots, self._max_mass_seen)
        return slots

    def _release(self, slots):
        for slot in slots:
            self._size -= 1
            position = self._active_positions[slot]
            last_slot = self._active_slots[self._size]
            self._active_slots[position] = last_slot
            self._active_positions[last_slot] = position
            self._active_positions[slot] = -1
            self._is_demo[slot] = False
            self._free.append(slot)
        self._set_masses(np.asarray(slots), 0.0)

    def _evict_her_path(self):
        self._release(self._her_fifo.popleft())
        self.her_paths_evicted += 1

    def _oldest_victim(self, real_grasp, incoming_her):
        her = self._her_fifo[0][0] if self._her_fifo else None
        demo = self._demo_fifo[0] if self._demo_fifo else None
        if self.protect_demo and demo is not None and (real_grasp or incoming_her):
            if self.protect_her and her is not None and self._insertion_order[her] < self._insertion_order[demo]:
                return "her"
            return "demo"
        if real_grasp and self.protect_her and her is not None:
            return "her"
        # With protection disabled, both real sources rejoin the ordinary global FIFO.
        eligible = []
        if self._ordinary_fifo:
            eligible.append((self._insertion_order[self._ordinary_fifo[0]], "ordinary"))
        if not self.protect_demo and demo is not None:
            eligible.append((self._insertion_order[demo], "demo"))
        if not self.protect_her and her is not None:
            eligible.append((self._insertion_order[her], "her"))
        return min(eligible)[1] if eligible else None

    def _make_room(self, count, *, real_grasp=False, incoming_her=False):
        excess = self._size + count - self.capacity
        real_slots = []
        while excess > 0:
            source = self._oldest_victim(real_grasp, incoming_her)
            if source is None:
                # Only a single unconfirmed real step can be blocked: verified HER has
                # already passed its entire-path quota and may replace protected demos.
                return False
            if source == "her":
                excess -= len(self._her_fifo[0])
                self._evict_her_path()
                self.real_grasp_evictions += int(real_grasp)
            else:
                if source == "demo":
                    real_slots.append(self._demo_fifo.popleft())
                    self.demo_evictions += 1
                    self.demo_replaced_by_real_grasp += int(real_grasp)
                    self.demo_replaced_by_her += int(incoming_her)
                else:
                    real_slots.append(self._ordinary_fifo.popleft())
                excess -= 1
        if real_slots:
            self._release(real_slots)
        return True

    def _set_masses(self, slots, masses):
        nodes = slots + self._leaf_start
        self._mass[nodes] = masses
        self._minimum[nodes] = np.where(np.asarray(masses) > 0, masses, np.inf)
        while nodes[0] > 1:
            nodes = np.unique(nodes // 2)
            left = 2 * nodes
            self._mass[nodes] = self._mass[left] + self._mass[left + 1]
            self._minimum[nodes] = np.minimum(self._minimum[left], self._minimum[left + 1])

    def add_real(self, state, action, reward, next_state, terminal, *, grasp_success=False, demo=False):
        """Store real transitions and return the number admitted, including failed scripted attempts."""
        columns = []
        for value, storage in zip((state, action, reward, next_state, terminal), self._data):
            if isinstance(value, torch.Tensor):
                value = value.detach().cpu().numpy()
            array = np.asarray(value, dtype=storage.dtype)
            columns.append(array.reshape(-1, *storage.shape[1:]))
        if any(len(column) != len(columns[0]) for column in columns):
            raise ValueError("Real transition columns have different batch sizes.")
        if isinstance(grasp_success, torch.Tensor):
            grasp_success = grasp_success.detach().cpu().numpy()
        successes = np.broadcast_to(np.asarray(grasp_success, dtype=bool).reshape(-1), (len(columns[0]),))
        if isinstance(demo, torch.Tensor):
            demo = demo.detach().cpu().numpy()
        demonstrations = np.broadcast_to(np.asarray(demo, dtype=bool).reshape(-1), (len(columns[0]),))
        admitted = 0
        for transition, confirmed, scripted in zip(zip(*columns), successes, demonstrations):
            if not self._make_room(1, real_grasp=confirmed):
                self.real_rejected_by_protection += 1
                self.demo_rejected_by_protection += int(scripted)
                continue
            slots = self._store(transition, 1, is_her=False, demo=scripted)
            (self._demo_fifo if scripted else self._ordinary_fifo).append(slots[0])
            admitted += 1
        return admitted

    def _her_budget(self):
        num, den = self._fraction.as_integer_ratio()
        # At least one real slot stays available even if the configured cap is 100%.
        limit = min(self.capacity - 1, self.capacity * num // den)
        if num < den:
            limit = min(limit, self.real_size * num // (den - num))
        return limit

    def add_hindsight_path(self, path):
        """Return the number of stored transitions. Admit and evict complete verified paths."""
        if not path:
            return 0
        if any(item.starts_trajectory or item.episode_step != previous.episode_step + 1
               for previous, item in zip(path, path[1:])):
            return 0
        (states, next_states, rewards, terminals, _), actions = encode_hindsight(
            [path], "cpu", bounded_actions=True, head_geometry=self.head_geometry)
        columns = tuple(column.squeeze(1).numpy() for column in (states, actions, rewards, next_states, terminals))
        count = len(path)
        if len(states) != count or terminals[:-1].any():
            return 0
        return self._admit_her(columns)

    def add_future_place_path(self, path, *, measured_place_goal=True):
        """Store a measured, continuously held transport segment with its relabelled goal."""
        if not path or path[-1].event != "place":
            return 0
        goal = path[0].obs["desired_goal"]
        start = path[0].obs["achieved_goal"]
        hit = path[-1].next_obs["achieved_goal"]
        if (not np.isfinite(goal).all() or
                not np.linalg.norm(start - goal) > max(MIN_CARRY_DISTANCE, self.goal_tolerance) or
                not np.linalg.norm(hit - goal) < self.goal_tolerance or
                (measured_place_goal and np.linalg.norm(hit - start) < MIN_CARRY_DISTANCE)):
            return 0
        states, next_states = [], []
        for i, item in enumerate(path):
            last = i == len(path) - 1
            if (item.mode != "place" or item.event != ("place" if last else "move")
                    or item.terminated != last or item.timed_out or item.collision_phase is not None
                    or not all(np.array_equal(obs["holding"], [True]) and np.array_equal(obs["desired_goal"], goal)
                               for obs in (item.obs, item.next_obs))
                    or (i and (item.starts_trajectory or item.episode_step != path[i - 1].episode_step + 1))):
                return 0
            state = encode(item.obs, head_geometry=self.head_geometry)
            if i and not np.array_equal(state, next_states[-1]):
                return 0
            states.append(state)
            next_states.append(encode(item.next_obs, head_geometry=self.head_geometry))
        if not _actions_in_support(path):
            return 0
        # Use the exact executed actions, including a forced close when the episode used it.
        return self._admit_her((np.stack(states), np.stack([t.action for t in path]),
                                np.asarray([t.reward for t in path]), np.stack(next_states),
                                np.asarray([t.terminated for t in path])))

    def _admit_her(self, columns):
        if not all(np.isfinite(col).all() for col in columns):
            return 0
        count = len(columns[0])
        budget = self._her_budget()
        if count > budget:
            self.her_paths_rejected_by_cap += 1
            return 0
        while self.her_size + count > budget:
            self._evict_her_path()
        self._make_room(count, incoming_her=True)
        self._her_fifo.append(self._store(columns, count, is_her=True))
        return count

    def add_hindsight(self, paths):
        return sum(self.add_hindsight_path(path) for path in paths)

    def sample(self, batch_size, device):
        """Draw uniformly with replacement from occupied real and HER slots."""
        if batch_size < 1 or self._size == 0:
            raise ValueError("Sampling requires a positive batch size and a nonempty buffer.")
        slots = self._active_slots[self.rng.integers(self._size, size=batch_size)]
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
                or np.any(slots < 0) or np.any(slots >= self.capacity) or np.any(self._active_positions[slots] < 0)
                or not np.isfinite(errors).all()):
            raise ValueError("PER updates require one finite TD error for each valid buffer index.")
        if not len(slots):
            return
        unique_slots, groups = np.unique(slots, return_inverse=True)
        maximum_errors = np.zeros(len(unique_slots), dtype=np.float64)
        np.maximum.at(maximum_errors, groups, np.abs(errors))
        masses = (maximum_errors + self.epsilon) ** self.alpha
        self._max_mass_seen = max(self._max_mass_seen, float(masses.max()))
        self._set_masses(unique_slots, masses)
