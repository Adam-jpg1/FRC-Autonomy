"""Desktop-only initial positions. Never imported by perception or the bridge."""


def rectangle(x, y, nx, ny, dx=0.23, dy=0.23):
    return [(x + i * dx, y + j * dy) for i in range(nx) for j in range(ny)]


FUEL = {
    "line": rectangle(7.45, 3.8, 6, 1, 0.48),
    "small": rectangle(7.8, 3.56, 3, 3),
    "dense": rectangle(7.6, 3.24, 7, 6),
    "wide": rectangle(7.7, 2.8, 3, 6, 0.4, 0.4),
    "competing": [(7.5, 3.45)] + rectangle(8.3, 4.1, 3, 3),
    "separated": [(7.4, 3.65), (8.65, 3.85), (10.0, 4.05)],
    "corner": [(0.16, 0.16)],
    "structure": [(10.56, 4.0)],
    "depleted": [(7.65, 3.6), (8.25, 4.0), (8.5, 4.2)],
    "capacity": rectangle(7.5, 3.0, 9, 8, 0.21, 0.21),
}

FUEL.update(
    {
        "concentrations": rectangle(7.3, 3.4, 5, 5)
        + rectangle(9.3, 4.6, 5, 5)
        + [(8.6, 4.1), (8.9, 4.3), (9.1, 4.5)],
        "irregular": [
            (7.6 + 0.29 * i, 2.25 + 0.32 * j + 0.06 * (i % 2))
            for i in range(5)
            for j in range(10)
            if (3 * i + j) % 5
        ],
        "regions": rectangle(7.4, 3.0, 2, 3)
        + rectangle(8.1, 4.1, 5, 4)
        + rectangle(9.5, 3.2, 4, 4),
        "distraction": [(8.0, 0.16), (7.3, 1.2), (7.85, 1.65), (8.3, 2.0)]
        + rectangle(8.65, 2.3, 5, 4)
        + rectangle(7.3, 4.3, 5, 4),
        "recovery": rectangle(8.0, 2.0, 5, 4) + rectangle(8.2, 5.7, 4, 4),
        "transition": rectangle(7.4, 3.6, 2, 3)
        + rectangle(9.0, 3.55, 6, 4)
        + rectangle(8.0, 5.3, 4, 4),
    }
)

# Reflected about the starting heading at (6, 3.8), with matched spacing.
FUEL.update(
    {
        "mirror_left": rectangle(7.7, 4.10, 5, 3),
        "mirror_right": rectangle(7.7, 3.04, 5, 3),
        "diagonal": [(7.3 + 0.23 * i, 3.15 + 0.16 * i) for i in range(12)],
        "wall_line": rectangle(7.5, 0.16, 6, 1, 0.37),
        "wall_group": rectangle(7.5, 0.16, 4, 3),
        "isolated": [(9.9, 2.7)] + rectangle(7.5, 3.86, 5, 4),
        "terrain_pair": rectangle(9.4, 1.4, 3, 3) + rectangle(13.2, 1.4, 3, 3),
    }
)

FUEL.update({
    **{name: rectangle(7.7, 3.57 + dy, 5, 3) for name, dy in (
        ("ahead", 0.), ("left25", .25), ("right25", -.25),
        ("left75", .75), ("right75", -.75))},
    "beside": rectangle(5.75, 5.6, 4, 3),
    "behind": rectangle(4.45, 3.55, 3, 3),
    "parallel": rectangle(7.4, 3.6, 8, 1) + rectangle(7.4, 4.55, 8, 1),
    "adjacent": rectangle(7.5, 3.45, 4, 3) + rectangle(8.6, 4.25, 4, 3),
    "staggered": rectangle(7.4, 3.25, 3, 3) + rectangle(8.45, 4., 3, 3) + rectangle(9.5, 3.4, 3, 3),
    "circle": [(8.5 + i*.24, 3.8 + j*.24) for i in range(-4, 5) for j in range(-4, 5) if i*i + j*j <= 16],
    "waves": rectangle(7.6, 3.55, 3, 3),
})

# Synthetic insertions at elapsed 4 ms physics ticks. Nine initial plus
# five waves of nine stays below the unchanged 60-piece hopper limit.
WAVES = [(second*250, x, y) for second, px, py in
         [(7, 8., 5.1), (17, 7.5, 2.1), (27, 9., 4.5),
          (37, 8., 3.1), (48, 7.6, 5.2)]
         for x, y in rectangle(px, py, 3, 3)]
