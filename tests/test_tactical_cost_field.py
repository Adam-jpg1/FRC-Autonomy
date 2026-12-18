"""Compare the padded relaxation to independent shortest paths, including row edges."""
import heapq
import math

import numpy as np

from frc_perception.tactical import CostToGo


def test_costs_match_dijkstra_at_edges_and_around_dynamic_obstacles():
    rng = np.random.default_rng(7447)
    for shape in [(1, 1), (2, 1), (3, 17), (20, 3), (19, 21)]:
        field = CostToGo(rng.random(shape), .1, .27)
        field.free[0, 0] = True
        for _ in range(10):
            blocked = rng.random(shape) < .2
            blocked[0, 0] = False
            expected = np.full(shape, np.inf)
            expected[0, 0] = 0.
            queue = [(0., 0, 0)]
            while queue:
                cost, x, y = heapq.heappop(queue)
                if cost > expected[x, y]:
                    continue
                for i in range(max(0, x-1), min(x+2, shape[0])):
                    for j in range(max(0, y-1), min(y+2, shape[1])):
                        if blocked[i, j] or not field.free[i, j]:
                            continue
                        candidate = cost + .1 * math.hypot(i-x, j-y)
                        if candidate < expected[i, j]:
                            expected[i, j] = candidate
                            heapq.heappush(queue, (candidate, i, j))
            np.testing.assert_array_equal(field.field(0., 0., blocked), expected)
