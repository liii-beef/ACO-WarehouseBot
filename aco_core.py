"""ACO-WarehouseBot -- core algorithms.

Ant Colony Optimization (Tutorial 5, Swarm Intelligence) adapted to autonomous
warehouse order-picking route planning.  Baseline solvers reuse the ideas of
Tutorial 3 (Simulated Annealing) and Tutorial 4 (Genetic Algorithm).

A tour is a closed walk: depot -> pick locations -> depot.  Node 0 is always
the depot/packing station.  Lower tour length is better.
"""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Warehouse model
# ---------------------------------------------------------------------------
@dataclass
class Warehouse:
    """A warehouse floor modelled as a metric graph of aisle travel distances."""

    name: str
    coords: np.ndarray          # shape (n, 2); row 0 = depot
    metric: str = "manhattan"   # orthogonal aisle travel

    def __post_init__(self) -> None:
        c = np.asarray(self.coords, dtype=float)
        diff = c[:, None, :] - c[None, :, :]
        if self.metric == "manhattan":
            self.dist = np.abs(diff).sum(axis=2)
        elif self.metric == "euclidean":
            self.dist = np.linalg.norm(diff, axis=2)
        else:
            raise ValueError(f"Unknown metric: {self.metric}")
        self.n = len(c)

    @property
    def picks(self) -> list[int]:
        return list(range(1, self.n))


def make_layouts() -> dict[str, Warehouse]:
    """Three nested orders drawn from a 42-shelf warehouse (metres).

    Picks are scattered rather than a perfect grid: a realistic order is a
    random subset of shelf locations, so greedy routes are not trivially
    optimal.  The same seeded sample is reused for every method.
    """
    xs = [8, 18, 28, 38, 48, 58, 68]
    ys = [5, 12, 19, 26, 33, 40]
    shelves = [(x, y) for x in xs for y in ys]
    selected = np.random.default_rng(7).choice(len(shelves), 30, replace=False)

    def layout(name: str, k: int) -> Warehouse:
        coords = np.array([(2, 2)] + [shelves[i] for i in selected[:k]],
                          dtype=float)
        return Warehouse(name, coords, metric="manhattan")

    return {
        "Small": layout("Small order (10 picks)", 10),
        "Medium": layout("Medium order (20 picks)", 20),
        "Large": layout("Large order (30 picks)", 30),
    }


# ---------------------------------------------------------------------------
# Shared tour utilities
# ---------------------------------------------------------------------------
def tour_length(tour: Sequence[int], dist: np.ndarray) -> float:
    """Closed-tour length, including the final edge back to the depot."""
    t = np.asarray(tour, dtype=int)
    return float(dist[t, np.roll(t, -1)].sum())


def two_opt_improve(tour: Sequence[int], dist: np.ndarray,
                    max_passes: int = 40,
                    counter: dict | None = None) -> list[int]:
    """Classic 2-opt segment reversal; depot stays at position 0.

    ``counter`` optionally records the number of improving reversals and
    passes, so local-search work is visible instead of being hidden inside a
    single tour evaluation.
    """
    p = list(tour)
    n = len(p)
    for passes in range(1, max_passes + 1):
        improved = False
        for i in range(1, n - 1):
            for j in range(i + 1, n):
                a, b = p[i - 1], p[i]
                c, d = p[j], p[(j + 1) % n]
                if dist[a, c] + dist[b, d] < dist[a, b] + dist[c, d] - 1e-12:
                    p[i:j + 1] = reversed(p[i:j + 1])
                    improved = True
                    if counter is not None:
                        counter["reversals"] += 1
        if counter is not None:
            counter["passes"] = passes
        if not improved:
            break
    return p


# ---------------------------------------------------------------------------
# 1. Ant Colony Optimization -- adapted from Tutorial 5
# ---------------------------------------------------------------------------
def _choose_next(current: int, unvisited: Sequence[int], pheromone: np.ndarray,
                 dist: np.ndarray, alpha: float, beta: float,
                 rng: np.random.Generator) -> int:
    """p(next = j) proportional to tau_ij^alpha * (1/d_ij)^beta."""
    u = np.asarray(list(unvisited), dtype=int)
    tau = np.power(np.maximum(pheromone[current, u], 1e-12), alpha)
    eta = np.power(1.0 / np.maximum(dist[current, u], 1e-12), beta)
    weights = tau * eta
    total = weights.sum()
    if not np.isfinite(total) or total <= 0:      # numerical fallback
        return int(rng.choice(u))
    return int(rng.choice(u, p=weights / total))


def run_aco(wh: Warehouse, num_ants: int = 10, num_iterations: int = 50,
            alpha: float = 1.0, beta: float = 5.0, evaporation: float = 0.5,
            Q: float = 100.0, seed: int = 42, use_2opt: bool = False) -> dict:
    """Ant System tour construction, evaporation and deposit (Tutorial 5).

    ``evaluations`` counts constructed candidate tours only.  With
    ``use_2opt=True`` each candidate additionally receives up to
    ``max_passes`` local-search sweeps; those reversals are reported
    separately in ``twoopt_reversals`` so the extra work is not hidden.
    """
    rng = np.random.default_rng(seed)
    dist = wh.dist
    pheromone = np.full((wh.n, wh.n), 0.1)
    best_tour, best_score = None, float("inf")
    best_history: list[float] = []
    iteration_best: list[float] = []
    evaluations = 0
    local_search = {"reversals": 0, "passes": 0}
    t0 = time.perf_counter()

    for _ in range(num_iterations):
        this_best, this_best_tour = float("inf"), None
        tours: list[tuple[list[int], float]] = []

        for _ant in range(num_ants):
            path = [0]
            unvisited = set(wh.picks)
            while unvisited and len(path) < wh.n:
                nxt = _choose_next(path[-1], list(unvisited), pheromone,
                                   dist, alpha, beta, rng)
                path.append(nxt)
                unvisited.discard(nxt)
            if use_2opt:
                path = two_opt_improve(path, dist, counter=local_search)
            score = tour_length(path, dist)
            evaluations += 1
            tours.append((path, score))
            if score < this_best:
                this_best, this_best_tour = score, path
            if score < best_score:
                best_score, best_tour = score, list(path)

        iteration_best.append(this_best)
        best_history.append(best_score)

        pheromone *= (1.0 - evaporation)          # evaporate on every edge
        for path, score in tours:                 # every ant deposits Q / L
            deposit = Q / max(score, 1e-12)
            for i in range(wh.n):
                a, b = path[i], path[(i + 1) % wh.n]
                pheromone[a, b] += deposit
                pheromone[b, a] += deposit

    return {
        "path": best_tour, "score": best_score, "evaluations": evaluations,
        "best_history": best_history, "iteration_best": iteration_best,
        "twoopt_reversals": local_search["reversals"],
        "twoopt_passes": local_search["passes"],
        "runtime_s": time.perf_counter() - t0,
    }


# ---------------------------------------------------------------------------
# 2. Baselines
# ---------------------------------------------------------------------------
def run_random(wh: Warehouse, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    path = [0] + rng.permutation(wh.picks).tolist()
    return {"path": path, "score": tour_length(path, wh.dist),
            "evaluations": 1, "runtime_s": 0.0}


def run_nearest_neighbor(wh: Warehouse, seed: int = 42) -> dict:
    t0 = time.perf_counter()
    unvisited = set(wh.picks)
    path = [0]
    while unvisited:
        cur = path[-1]
        nxt = min(unvisited, key=lambda j: wh.dist[cur, j])
        path.append(nxt)
        unvisited.discard(nxt)
    return {"path": path, "score": tour_length(path, wh.dist),
            "evaluations": 1, "runtime_s": time.perf_counter() - t0}


def run_nn_2opt(wh: Warehouse, seed: int = 42) -> dict:
    t0 = time.perf_counter()
    nn = run_nearest_neighbor(wh, seed)
    path = two_opt_improve(nn["path"], wh.dist)
    return {"path": path, "score": tour_length(path, wh.dist),
            "evaluations": 1, "runtime_s": time.perf_counter() - t0}


def run_sa(wh: Warehouse, budget: int = 500, seed: int = 42,
           T0: float = 50.0, cooling: float = 0.995) -> dict:
    """Simulated Annealing (Tutorial 3) on the permutation of pick locations.

    Neighbour move: reverse a random segment (a 2-opt style move).
    """
    rng = np.random.default_rng(seed)
    dist = wh.dist
    current = np.array(run_nearest_neighbor(wh, seed)["path"][1:], dtype=int)
    current_score = tour_length(np.r_[0, current], dist)
    best, best_score = current.copy(), current_score
    best_history: list[float] = []
    T = T0
    t0 = time.perf_counter()
    k = len(current)

    for step in range(budget):
        i, j = sorted(rng.choice(k, 2, replace=False))
        candidate = current.copy()
        candidate[i:j + 1] = candidate[i:j + 1][::-1]
        cand_score = tour_length(np.r_[0, candidate], dist)
        delta = cand_score - current_score
        if delta <= 0 or rng.random() < math.exp(-delta / max(T, 1e-9)):
            current, current_score = candidate, cand_score
            if cand_score < best_score:
                best, best_score = candidate.copy(), cand_score
        best_history.append(best_score)
        T = max(T * cooling, 1e-3)

    return {"path": [0] + best.tolist(), "score": best_score,
            "evaluations": budget, "best_history": best_history,
            "runtime_s": time.perf_counter() - t0}


def _order_crossover(p1: Sequence[int], p2: Sequence[int],
                     rng: np.random.Generator) -> list[int]:
    n = len(p1)
    a, b = sorted(rng.choice(n, 2, replace=False).tolist())
    child: list[int | None] = [None] * n
    child[a:b + 1] = list(p1[a:b + 1])           # type: ignore[list-item]
    pool = [g for g in p2 if g not in child[a:b + 1]]
    it = iter(pool)
    for i in range(n):
        if child[i] is None:
            child[i] = next(it)
    return [int(g) for g in child]


def run_ga(wh: Warehouse, pop_size: int = 20, generations: int = 25,
           mutation_rate: float = 0.2, seed: int = 42) -> dict:
    """Permutation GA (Tutorial 4): tournament, OX, swap mutation, elitism."""
    rng = np.random.default_rng(seed)
    dist = wh.dist
    picks = wh.picks
    t0 = time.perf_counter()

    def score(p: Sequence[int]) -> float:
        return tour_length(np.r_[0, np.asarray(p, dtype=int)], dist)

    population = [rng.permutation(picks).tolist() for _ in range(pop_size)]
    best, best_score = None, float("inf")
    best_history: list[float] = []
    evaluations = 0

    for _ in range(generations):
        scores = [score(ind) for ind in population]         # one eval each
        evaluations += len(population)
        order = sorted(range(pop_size), key=lambda i: scores[i])
        if scores[order[0]] < best_score:
            best_score, best = scores[order[0]], list(population[order[0]])
        best_history.append(best_score)

        nxt = [list(population[i]) for i in order[:2]]       # elitism
        while len(nxt) < pop_size:
            parents = []
            for _ in range(2):
                pool = rng.choice(pop_size, 3, replace=False).tolist()
                parents.append(min(pool, key=lambda i: scores[i]))
            c1 = _order_crossover(population[parents[0]], population[parents[1]], rng)
            c2 = _order_crossover(population[parents[1]], population[parents[0]], rng)
            for child in (c1, c2):
                if rng.random() < mutation_rate:
                    a, b = rng.choice(len(child), 2, replace=False)
                    child[a], child[b] = child[b], child[a]
                nxt.append(child)
        population = nxt[:pop_size]

    return {"path": [0] + list(best), "score": best_score,
            "evaluations": evaluations, "best_history": best_history,
            "runtime_s": time.perf_counter() - t0}


# ---------------------------------------------------------------------------
# Operational impact model (illustrative industrial assumptions)
# ---------------------------------------------------------------------------
def operational_impact(distance_m: float, n_picks: int,
                       speed_m_s: float = 1.2, pick_s: float = 12.0,
                       orders_per_day: int = 400, days: int = 300,
                       cost_per_hour: float = 30.0) -> dict:
    """Illustrative AGV operation: 1.2 m/s, 12 s per pick, 400 orders/day.

    These are planning assumptions, not measured warehouse data; they are used
    only to translate route length into an order-of-magnitude business impact.
    """
    travel_s = distance_m / speed_m_s
    total_s = travel_s + n_picks * pick_s
    return {
        "travel_min": travel_s / 60.0,
        "order_min": total_s / 60.0,
        "orders_per_8h_shift": int(8 * 3600 / total_s),
        "annual_travel_hours": orders_per_day * days * travel_s / 3600.0,
        "annual_cost": orders_per_day * days * (total_s / 3600.0) * cost_per_hour,
    }
