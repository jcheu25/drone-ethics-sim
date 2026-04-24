"""
Ethical Drone Delivery Simulation — Streamlit Web App
======================================================
A browser-based version of the multi-objective drone routing simulation.
Lets peers interact with weights, personas, and scenarios without needing
Python installed locally.

Run locally with:   streamlit run app.py
Deploy to:          share.streamlit.io (connect a GitHub repo)
"""

import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap
from dataclasses import dataclass
from typing import Dict, Tuple, List, Optional
import heapq
import random

# ═══════════════════════════════════════════════════════════════════════════
# PAGE CONFIG
# ═══════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="Ethical Drone Delivery Simulation",
    page_icon="🚁",
    layout="wide",
)

# ═══════════════════════════════════════════════════════════════════════════
# GRID & ZONE CONSTANTS
# ═══════════════════════════════════════════════════════════════════════════
GRID_H, GRID_W = 30, 30
CELL_SIZE_M = 100.0   # each cell = 100m × 100m

ZONE_OPEN        = 0
ZONE_RESIDENTIAL = 1
ZONE_COMMERCIAL  = 2
ZONE_SCHOOL      = 3
ZONE_HOSPITAL    = 4
ZONE_PARK        = 5
ZONE_OBSTACLE    = 6

ZONE_NAMES = {
    ZONE_OPEN:        "Open",
    ZONE_RESIDENTIAL: "Residential",
    ZONE_COMMERCIAL:  "Commercial",
    ZONE_SCHOOL:      "School Zone",
    ZONE_HOSPITAL:    "Hospital",
    ZONE_PARK:        "Park",
    ZONE_OBSTACLE:    "Obstacle/No-Fly",
}
ZONE_COLORS = {
    ZONE_OPEN:        "#e8f0e8",
    ZONE_RESIDENTIAL: "#f5e8c8",
    ZONE_COMMERCIAL:  "#a8c8e8",
    ZONE_SCHOOL:      "#f0a8a8",
    ZONE_HOSPITAL:    "#e8a8c8",
    ZONE_PARK:        "#a8d8a8",
    ZONE_OBSTACLE:    "#404050",
}

START_DEFAULT = (1, 1)
GOAL_DEFAULT  = (28, 28)

PERSONAS = {
    "Profit-First":        (0.5, 0.1, 0.1, 0.1),
    "Safety-First":        (0.1, 0.8, 0.4, 0.3),
    "Sustainability-First":(0.8, 0.3, 0.4, 0.2),
    "Community Resident":  (0.2, 0.5, 0.9, 0.9),
}

PERSONA_DESC = {
    "Profit-First":         "Minimizes energy → fastest, cheapest route. Ignores equity & privacy.",
    "Safety-First":         "Avoids schools, hospitals, dense areas. Some equity awareness.",
    "Sustainability-First": "Prioritises low-carbon routes. Moderate equity consideration.",
    "Community Resident":   "Maximises equity & privacy protection. Accepts longer routes.",
}


# ═══════════════════════════════════════════════════════════════════════════
# GRID BUILDERS — cached on seed so regeneration is instant after first build
# ═══════════════════════════════════════════════════════════════════════════
@st.cache_data
def build_grid(seed: int) -> np.ndarray:
    """Build a stylized urban zone map based on a random seed."""
    rng = random.Random(seed)
    grid = np.full((GRID_H, GRID_W), ZONE_OPEN, dtype=int)

    # Commercial core
    core_cr = rng.randint(13, 17)
    core_cc = rng.randint(13, 17)
    core_r  = rng.randint(3, 5)
    for r in range(core_cr - core_r, core_cr + core_r):
        for c in range(core_cc - core_r, core_cc + core_r):
            if 0 <= r < GRID_H and 0 <= c < GRID_W:
                grid[r, c] = ZONE_COMMERCIAL

    # Residential patches
    for _ in range(rng.randint(4, 6)):
        ph, pw = rng.randint(5, 9), rng.randint(5, 9)
        r0 = rng.randint(0, GRID_H - ph)
        c0 = rng.randint(0, GRID_W - pw)
        for r in range(r0, r0 + ph):
            for c in range(c0, c0 + pw):
                if grid[r, c] == ZONE_OPEN:
                    grid[r, c] = ZONE_RESIDENTIAL

    # Schools
    for _ in range(rng.randint(4, 6)):
        sr, sc = rng.randint(2, GRID_H-3), rng.randint(2, GRID_W-3)
        for dr in range(-1, 2):
            for dc in range(-1, 2):
                grid[sr+dr, sc+dc] = ZONE_SCHOOL

    # Hospitals
    for _ in range(rng.randint(2, 3)):
        hr, hc = rng.randint(2, GRID_H-3), rng.randint(2, GRID_W-3)
        for dr in range(-1, 2):
            for dc in range(-1, 2):
                grid[hr+dr, hc+dc] = ZONE_HOSPITAL

    # Parks
    for _ in range(rng.randint(3, 5)):
        pr, pc = rng.randint(3, GRID_H-4), rng.randint(3, GRID_W-4)
        for dr in range(-2, 3):
            for dc in range(-2, 3):
                nr, nc = pr+dr, pc+dc
                if 0 <= nr < GRID_H and 0 <= nc < GRID_W and grid[nr, nc] == ZONE_OPEN:
                    grid[nr, nc] = ZONE_PARK

    # Obstacles
    for _ in range(40):
        r, c = rng.randint(0, GRID_H-1), rng.randint(0, GRID_W-1)
        if grid[r, c] == ZONE_OPEN:
            grid[r, c] = ZONE_OBSTACLE

    return grid


@st.cache_data
def build_income_layer(seed: int) -> np.ndarray:
    """Smooth patchy income field using random high/low centers."""
    rng = random.Random(seed)
    H, W = GRID_H, GRID_W
    n_rich = rng.randint(2, 3)
    n_poor = rng.randint(2, 3)
    rich_centers = [(rng.randint(2, H-3), rng.randint(2, W-3)) for _ in range(n_rich)]
    poor_centers = [(rng.randint(2, H-3), rng.randint(2, W-3)) for _ in range(n_poor)]

    FALLOFF = 8.0
    rows, cols = np.indices((H, W))
    rich_pull = np.zeros((H, W))
    poor_pull = np.zeros((H, W))
    for cr, cc in rich_centers:
        dist = np.sqrt((rows - cr)**2 + (cols - cc)**2)
        rich_pull = np.maximum(rich_pull, np.exp(-dist / FALLOFF))
    for cr, cc in poor_centers:
        dist = np.sqrt((rows - cr)**2 + (cols - cc)**2)
        poor_pull = np.maximum(poor_pull, np.exp(-dist / FALLOFF))

    income = 0.5 + 0.5 * rich_pull - 0.5 * poor_pull
    return np.clip(income, 0.1, 1.0)


@dataclass
class CostLayers:
    safety:   np.ndarray
    equity:   np.ndarray
    privacy:  np.ndarray
    carbon:   np.ndarray
    passable: np.ndarray


@st.cache_data
def build_cost_layers(seed: int) -> CostLayers:
    """Pre-computed cost layers. Cached so weighted_astar calls don't re-build."""
    grid   = build_grid(seed)
    income = build_income_layer(seed)
    H, W = grid.shape

    # Population density proxy (for safety risk)
    density = np.zeros((H, W))
    density[grid == ZONE_RESIDENTIAL] = 0.7
    density[grid == ZONE_COMMERCIAL]  = 0.9
    density[grid == ZONE_SCHOOL]      = 1.0
    density[grid == ZONE_HOSPITAL]    = 1.0
    density[grid == ZONE_PARK]        = 0.3
    density[grid == ZONE_OBSTACLE]    = 0.0

    # Safety = density × zone multipliers
    safety = density.copy()
    safety[grid == ZONE_SCHOOL]   *= 2.0
    safety[grid == ZONE_HOSPITAL] *= 1.5

    # Equity = residential burden weighted by (1 - income)
    equity = np.zeros((H, W))
    equity[grid == ZONE_RESIDENTIAL] = 1.0 - income[grid == ZONE_RESIDENTIAL]

    # Privacy = flat penalty for any residential overflight
    privacy = np.zeros((H, W))
    privacy[grid == ZONE_RESIDENTIAL] = 1.0
    privacy[grid == ZONE_SCHOOL]      = 0.8

    # Carbon = baseline distance + obstacle avoidance
    carbon = np.full((H, W), 1.0)

    passable = grid != ZONE_OBSTACLE
    return CostLayers(safety, equity, privacy, carbon, passable)


# ═══════════════════════════════════════════════════════════════════════════
# WEIGHTED A* PATHFINDER
# ═══════════════════════════════════════════════════════════════════════════
def _gini(values: np.ndarray) -> float:
    """Gini coefficient on a non-negative 1D array."""
    if len(values) == 0:
        return 0.0
    v = np.sort(np.clip(values, 0, None).astype(float))
    if v.sum() == 0:
        return 0.0
    n = len(v)
    idx = np.arange(1, n + 1)
    return (2 * np.sum(idx * v) - (n + 1) * v.sum()) / (n * v.sum())


def weighted_astar(grid: np.ndarray, layers: CostLayers,
                   start: Tuple[int, int], goal: Tuple[int, int],
                   weights: Tuple[float, float, float, float]):
    """
    Weighted A* returning (path, metrics_dict) or ([], {}).
    weights = (w1_carbon, w2_safety, w3_equity, w4_privacy).
    """
    w1, w2, w3, w4 = weights
    H, W = grid.shape
    if not (layers.passable[start] and layers.passable[goal]):
        return [], {}

    # Pre-compute the per-cell blended cost
    cell_cost = (w1 * layers.carbon + w2 * layers.safety +
                 w3 * layers.equity + w4 * layers.privacy)

    # 8-directional neighbors
    NEIGHBORS = [(-1, -1, 1.414), (-1, 0, 1.0), (-1, 1, 1.414),
                 ( 0, -1, 1.0),                ( 0, 1, 1.0),
                 ( 1, -1, 1.414), ( 1, 0, 1.0), ( 1, 1, 1.414)]

    def heuristic(a, b):
        dr, dc = abs(a[0] - b[0]), abs(a[1] - b[1])
        return max(dr, dc) + (1.414 - 1) * min(dr, dc)

    open_heap = [(heuristic(start, goal), 0.0, start, None)]
    came_from = {}
    g_score = {start: 0.0}

    while open_heap:
        _, g, cur, parent = heapq.heappop(open_heap)
        if cur in came_from:
            continue
        came_from[cur] = parent
        if cur == goal:
            break
        for dr, dc, step_cost in NEIGHBORS:
            nr, nc = cur[0] + dr, cur[1] + dc
            if not (0 <= nr < H and 0 <= nc < W):
                continue
            if not layers.passable[nr, nc]:
                continue
            new_g = g + step_cost * (0.5 + cell_cost[nr, nc])
            if new_g < g_score.get((nr, nc), float("inf")):
                g_score[(nr, nc)] = new_g
                f = new_g + heuristic((nr, nc), goal)
                heapq.heappush(open_heap, (f, new_g, (nr, nc), cur))

    if goal not in came_from:
        return [], {}

    # Reconstruct
    path = []
    cur = goal
    while cur is not None:
        path.append(cur)
        cur = came_from[cur]
    path.reverse()

    # Metrics
    rs = np.array([p[0] for p in path])
    cs = np.array([p[1] for p in path])
    # Distance — approximate by step types (cardinal=1, diagonal=√2)
    distance_cells = 0.0
    for i in range(1, len(path)):
        dr = abs(path[i][0] - path[i-1][0])
        dc = abs(path[i][1] - path[i-1][1])
        distance_cells += 1.414 if (dr == 1 and dc == 1) else 1.0

    metrics = {
        "distance_m":   distance_cells * CELL_SIZE_M,
        "energy_wh":    distance_cells * 0.4,
        "carbon_g":     distance_cells * 0.15,
        "safety_sum":   float(layers.safety[rs, cs].sum()),
        "equity_sum":   float(layers.equity[rs, cs].sum()),
        "privacy_sum":  float(layers.privacy[rs, cs].sum()),
        "gini":         _gini(layers.equity[rs, cs]),
        "cells":        len(path),
    }
    return path, metrics


def find_safe_cell(grid: np.ndarray, r: int, c: int) -> Optional[Tuple[int, int]]:
    """Snap to nearest non-obstacle cell within a small search radius."""
    if not (0 <= r < GRID_H and 0 <= c < GRID_W):
        return None
    if grid[r, c] != ZONE_OBSTACLE:
        return (r, c)
    for radius in range(1, 6):
        for dr in range(-radius, radius + 1):
            for dc in range(-radius, radius + 1):
                nr, nc = r + dr, c + dc
                if 0 <= nr < GRID_H and 0 <= nc < GRID_W and grid[nr, nc] != ZONE_OBSTACLE:
                    return (nr, nc)
    return None


def compute_multistop_path(grid, layers, waypoints, weights):
    """Concat A* segments between successive waypoints."""
    all_paths = []
    combined = None
    for i in range(len(waypoints) - 1):
        leg, lm = weighted_astar(grid, layers, waypoints[i], waypoints[i+1], weights)
        if not leg:
            return [], {}
        if i > 0:
            leg = leg[1:]
        all_paths.extend(leg)
        if combined is None:
            combined = dict(lm)
        else:
            for k in ("distance_m", "energy_wh", "carbon_g", "safety_sum",
                      "equity_sum", "privacy_sum", "cells"):
                combined[k] += lm[k]
    if not all_paths:
        return [], {}
    rs = [p[0] for p in all_paths]
    cs = [p[1] for p in all_paths]
    combined["gini"] = _gini(layers.equity[rs, cs])
    return all_paths, combined


# ═══════════════════════════════════════════════════════════════════════════
# PLOTTING
# ═══════════════════════════════════════════════════════════════════════════
def plot_map(grid, income, layers, waypoints, path,
             show_income=False, burden_heatmap=None, burden_n_runs=0):
    """Render the map as a matplotlib figure for st.pyplot()."""
    fig, ax = plt.subplots(figsize=(9, 9), facecolor="#1a1a2e")
    ax.set_facecolor("#0d0d0d")
    grid_extent = (0, GRID_W, GRID_H, 0)

    # Burden heatmap (below zones)
    if burden_heatmap is not None and burden_heatmap.max() > 0:
        normalized = burden_heatmap / burden_heatmap.max()
        ax.imshow(normalized, cmap="plasma", vmin=0, vmax=1,
                  extent=grid_extent, origin="upper", aspect="equal",
                  alpha=0.70, zorder=2)

    # Zone layer
    cmap_vals = [ZONE_COLORS[i] for i in range(7)]
    cmap = ListedColormap(cmap_vals)
    zone_alpha = 0.65 if show_income else 0.85
    ax.imshow(grid, cmap=cmap, vmin=0, vmax=6,
              extent=grid_extent, origin="upper", aspect="equal",
              alpha=zone_alpha, zorder=1)

    # Income overlay: red = low, blue = high, transparent in middle
    if show_income:
        deviation = np.abs(income - 0.5) * 2.0
        alpha_map = np.clip(deviation * 0.85, 0, 0.85)
        rgba = np.zeros((*income.shape, 4))
        low_mask = income < 0.5
        rgba[low_mask]   = [0.85, 0.15, 0.15, 0]
        rgba[~low_mask]  = [0.20, 0.45, 0.85, 0]
        rgba[..., 3] = alpha_map
        ax.imshow(rgba, extent=grid_extent, origin="upper",
                  aspect="equal", zorder=2, interpolation="bilinear")

    # Grid lines
    for x in range(GRID_W + 1):
        ax.axvline(x - 0.5, color="#333", linewidth=0.3, zorder=3)
    for y in range(GRID_H + 1):
        ax.axhline(y - 0.5, color="#333", linewidth=0.3, zorder=3)

    # Path
    if path:
        pr = [p[0] for p in path]
        pc = [p[1] for p in path]
        ax.plot(pc, pr, color="#e94560", linewidth=2.5, zorder=5)

    # Waypoints
    is_loop = (len(waypoints) > 2 and waypoints[0] == waypoints[-1])
    drop_n = 0
    for i, (r, c) in enumerate(waypoints):
        if i == 0:
            ax.plot(c, r, "o", color="#00ff88", markersize=14, zorder=7,
                    markeredgecolor="white", markeredgewidth=1.5)
        elif i == len(waypoints) - 1 and is_loop:
            continue
        elif i == len(waypoints) - 1:
            ax.plot(c, r, "*", color="#ffcc00", markersize=18, zorder=7,
                    markeredgecolor="black", markeredgewidth=1.0)
        else:
            drop_n += 1
            ax.plot(c, r, "D", color="#ff9800", markersize=12, zorder=7,
                    markeredgecolor="white", markeredgewidth=1.2)
            ax.text(c, r - 0.8, str(drop_n), color="white", fontsize=10,
                    ha="center", va="bottom", zorder=8, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.15",
                              facecolor="#ff9800", edgecolor="none"))

    # Legend
    patches = [mpatches.Patch(color=ZONE_COLORS[z], label=ZONE_NAMES[z])
               for z in range(7)]
    patches.append(mpatches.Patch(color="#e94560", label="Drone Route"))
    if show_income:
        patches.append(mpatches.Patch(color="#d92626", label="Low-income area"))
        patches.append(mpatches.Patch(color="#3373d9", label="High-income area"))
    if burden_heatmap is not None:
        max_b = int(burden_heatmap.max())
        patches.append(mpatches.Patch(color="none",
            label=f"Cumulative burden ({burden_n_runs} deliveries):"))
        patches.append(mpatches.Patch(color="#0d0887", label="   low (rarely)"))
        patches.append(mpatches.Patch(color="#cc4778",
            label=f"   medium (~{max_b // 2})"))
        patches.append(mpatches.Patch(color="#f0f921",
            label=f"   high (up to {max_b})"))
    ax.legend(handles=patches, loc="lower left", fontsize=8,
              facecolor="#16213e", edgecolor="white", labelcolor="white")

    ax.set_xlim(0, GRID_W); ax.set_ylim(GRID_H, 0)
    ax.set_xlabel("Column", color="#aaa", fontsize=10)
    ax.set_ylabel("Row",    color="#aaa", fontsize=10)
    ax.tick_params(colors="#aaa", labelsize=8)
    for spine in ax.spines.values():
        spine.set_edgecolor("#444")
    fig.tight_layout()
    return fig


def plot_jcurve(grid, layers, weights):
    """Sweep equity weight and show throughput (deliveries per km)."""
    w1, w2, _, w4 = weights
    equity_vals = np.linspace(0, 1, 15)
    throughputs = []
    for ev in equity_vals:
        _, m = weighted_astar(grid, layers, START_DEFAULT, GOAL_DEFAULT,
                              (w1, w2, float(ev), w4))
        throughputs.append(1000 / m["distance_m"] if m else 0)

    fig, ax = plt.subplots(figsize=(7, 3.5), facecolor="#1a1a2e")
    ax.set_facecolor("#16213e")
    ax.plot(equity_vals, throughputs, color="#e94560", linewidth=2,
            marker="o", markersize=5)
    ax.axvline(weights[2], color="#fff176", linewidth=1.5,
               linestyle="--", label=f"Current w₃ = {weights[2]:.2f}")
    ax.set_title("J-Curve: Efficiency vs. Equity Weight",
                 color="white", fontsize=12, pad=4)
    ax.set_xlabel("Equity weight w₃  (0 = ignore, 1 = maximise)",
                  color="#aaa", fontsize=10)
    ax.set_ylabel("Deliveries per km", color="#aaa", fontsize=10)
    ax.tick_params(colors="#aaa", labelsize=9)
    ax.legend(fontsize=9, facecolor="#0f3460", edgecolor="white",
              labelcolor="white", loc="upper right")
    for spine in ax.spines.values():
        spine.set_edgecolor("#444")
    fig.tight_layout()
    return fig


# ═══════════════════════════════════════════════════════════════════════════
# SESSION STATE INITIALIZATION
# ═══════════════════════════════════════════════════════════════════════════
def init_state():
    if "grid_seed" not in st.session_state:
        st.session_state.grid_seed = 42
    if "waypoints" not in st.session_state:
        st.session_state.waypoints = [START_DEFAULT, GOAL_DEFAULT]
    if "burden_heatmap" not in st.session_state:
        st.session_state.burden_heatmap = None
    if "burden_n_runs" not in st.session_state:
        st.session_state.burden_n_runs = 0
    # Weights: initialized from Profit-First persona
    if "w_carbon" not in st.session_state:
        st.session_state.w_carbon = 0.5
    if "w_safety" not in st.session_state:
        st.session_state.w_safety = 0.1
    if "w_equity" not in st.session_state:
        st.session_state.w_equity = 0.1
    if "w_privacy" not in st.session_state:
        st.session_state.w_privacy = 0.1


init_state()

# ═══════════════════════════════════════════════════════════════════════════
# HEADER
# ═══════════════════════════════════════════════════════════════════════════
st.title("🚁 Ethical Drone Delivery Simulation")
st.markdown(
    "**Multi-objective weighted A\\*** pathfinding that balances carbon, safety, "
    "equity, and privacy. Adjust the weights below and watch the route change — "
    "and see how ethical tradeoffs compound across a simulated delivery day."
)

# ═══════════════════════════════════════════════════════════════════════════
# SIDEBAR — all controls
# ═══════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.header("Ethical Weights")
    st.caption("Drag to emphasize each objective in route planning.")

    # ── Persona presets ──
    persona = st.radio(
        "Stakeholder Persona Preset",
        list(PERSONAS.keys()) + ["— Custom (use sliders) —"],
        index=0,
        help="Click a preset to snap the sliders to that persona's weights.",
    )
    if persona in PERSONAS:
        if st.button("Apply persona", use_container_width=True):
            w = PERSONAS[persona]
            st.session_state.w_carbon  = w[0]
            st.session_state.w_safety  = w[1]
            st.session_state.w_equity  = w[2]
            st.session_state.w_privacy = w[3]
            st.rerun()
        st.caption(PERSONA_DESC[persona])

    st.markdown("---")

    # ── Sliders ──
    w_carbon  = st.slider("w₁ Carbon (efficiency)",  0.0, 1.0,
                          st.session_state.w_carbon,  0.05, key="w_carbon")
    w_safety  = st.slider("w₂ Safety",               0.0, 1.0,
                          st.session_state.w_safety,  0.05, key="w_safety")
    w_equity  = st.slider("w₃ Equity",               0.0, 1.0,
                          st.session_state.w_equity,  0.05, key="w_equity")
    w_privacy = st.slider("w₄ Privacy",              0.0, 1.0,
                          st.session_state.w_privacy, 0.05, key="w_privacy")

    st.markdown("---")
    st.header("Map Controls")

    # ── Start & goal coordinate inputs ──
    st.caption("Set start and goal cells (0–29 each):")
    col_sa, col_sb = st.columns(2)
    with col_sa:
        start_r = st.number_input("Start row", 0, GRID_H-1,
                                  st.session_state.waypoints[0][0])
        start_c = st.number_input("Start col", 0, GRID_W-1,
                                  st.session_state.waypoints[0][1])
    with col_sb:
        goal_r  = st.number_input("Goal row",  0, GRID_H-1,
                                  st.session_state.waypoints[-1][0])
        goal_c  = st.number_input("Goal col",  0, GRID_W-1,
                                  st.session_state.waypoints[-1][1])

    # Update waypoints when coords change (simple 2-point route)
    new_waypoints = [(start_r, start_c), (goal_r, goal_c)]
    # Only overwrite if the user hasn't set up a multi-drop route
    if len(st.session_state.waypoints) == 2:
        st.session_state.waypoints = new_waypoints

    st.markdown("---")

    # ── Map actions ──
    st.subheader("Actions")
    if st.button("🎲 Regenerate Map", use_container_width=True):
        st.session_state.grid_seed = (st.session_state.grid_seed + 1) % 10_000
        st.session_state.waypoints = [START_DEFAULT, GOAL_DEFAULT]
        st.session_state.burden_heatmap = None
        st.session_state.burden_n_runs = 0
        st.rerun()

    if st.button("📦 Add 5 Random Drops (+return)", use_container_width=True):
        grid = build_grid(st.session_state.grid_seed)
        start = st.session_state.waypoints[0]
        rng = random.Random()
        drops = []
        attempts = 0
        while len(drops) < 5 and attempts < 200:
            attempts += 1
            r = rng.randint(1, GRID_H - 2)
            c = rng.randint(1, GRID_W - 2)
            cell = find_safe_cell(grid, r, c)
            if cell and cell != start and cell not in drops:
                drops.append(cell)
        st.session_state.waypoints = [start] + drops + [start]
        st.rerun()

    if st.button("📊 Simulate Day (50 deliveries)", use_container_width=True):
        grid = build_grid(st.session_state.grid_seed)
        layers = build_cost_layers(st.session_state.grid_seed)
        weights = (w_carbon, w_safety, w_equity, w_privacy)
        heatmap = np.zeros_like(grid, dtype=float)
        rng = random.Random()
        successes = 0
        progress = st.progress(0, text="Simulating day...")
        for i in range(50):
            for _ in range(20):
                r0 = rng.randint(1, GRID_H - 2); c0 = rng.randint(1, GRID_W - 2)
                r1 = rng.randint(1, GRID_H - 2); c1 = rng.randint(1, GRID_W - 2)
                s = find_safe_cell(grid, r0, c0)
                g = find_safe_cell(grid, r1, c1)
                if s and g and abs(s[0]-g[0]) + abs(s[1]-g[1]) >= 10:
                    break
            else:
                continue
            p, _ = weighted_astar(grid, layers, s, g, weights)
            if p:
                successes += 1
                for (r, c) in p:
                    heatmap[r, c] += 1
            progress.progress((i+1)/50, text=f"Simulating day... {i+1}/50")
        progress.empty()
        st.session_state.burden_heatmap = heatmap
        st.session_state.burden_n_runs = successes
        st.rerun()

    if st.button("🔄 Reset Route & Heatmap", use_container_width=True):
        st.session_state.waypoints = [START_DEFAULT, GOAL_DEFAULT]
        st.session_state.burden_heatmap = None
        st.session_state.burden_n_runs = 0
        st.rerun()

    st.markdown("---")
    st.header("Overlays")
    show_income = st.checkbox("Show income overlay",
                              help="Red = low-income areas, Blue = high-income areas.")

# ═══════════════════════════════════════════════════════════════════════════
# MAIN CONTENT — map + metrics
# ═══════════════════════════════════════════════════════════════════════════
weights = (w_carbon, w_safety, w_equity, w_privacy)
grid   = build_grid(st.session_state.grid_seed)
income = build_income_layer(st.session_state.grid_seed)
layers = build_cost_layers(st.session_state.grid_seed)

# Compute current path
path, metrics = compute_multistop_path(
    grid, layers, st.session_state.waypoints, weights
)

# Layout: map on left, metrics on right
col_map, col_metrics = st.columns([2, 1], gap="large")

with col_map:
    n_stops = len(st.session_state.waypoints) - 1
    subtitle = f"Current route: {n_stops} stop{'s' if n_stops != 1 else ''}"
    if st.session_state.burden_heatmap is not None:
        subtitle += f" · Cumulative burden: {st.session_state.burden_n_runs} deliveries"
    st.subheader(subtitle)

    fig = plot_map(
        grid, income, layers,
        st.session_state.waypoints, path,
        show_income=show_income,
        burden_heatmap=st.session_state.burden_heatmap,
        burden_n_runs=st.session_state.burden_n_runs,
    )
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

with col_metrics:
    st.subheader("Mission Metrics")

    if metrics:
        c1, c2 = st.columns(2)
        with c1:
            st.metric("Distance",      f"{metrics['distance_m']:.0f} m")
            st.metric("Energy",        f"{metrics['energy_wh']:.1f} Wh")
            st.metric("Carbon",        f"{metrics['carbon_g']:.2f} g CO₂")
            st.metric("Cells",         f"{metrics['cells']}")
        with c2:
            st.metric("Safety burden", f"{metrics['safety_sum']:.2f}")
            st.metric("Equity burden", f"{metrics['equity_sum']:.2f}")
            st.metric("Privacy cost",  f"{metrics['privacy_sum']:.2f}")
            st.metric("Gini (equity)", f"{metrics['gini']:.3f}")
    else:
        st.error("No path found between the selected points.")

    st.markdown("---")
    st.subheader("Productivity J-Curve")
    st.caption(
        "Sweeping the equity weight w₃ from 0 to 1. Shows how "
        "throughput drops as equity is prioritized."
    )
    jfig = plot_jcurve(grid, layers, weights)
    st.pyplot(jfig, use_container_width=True)
    plt.close(jfig)

# ═══════════════════════════════════════════════════════════════════════════
# FOOTER — explanation
# ═══════════════════════════════════════════════════════════════════════════
with st.expander("📖 About this simulation"):
    st.markdown("""
    This simulation demonstrates how **ethical tradeoffs** in autonomous drone
    delivery are fundamentally about **who sets the optimization weights**.

    **The four objectives:**
    - **Carbon (w₁)** — minimize energy consumption and emissions
    - **Safety (w₂)** — avoid densely-populated areas, schools, hospitals
    - **Equity (w₃)** — avoid concentrating burden on low-income neighborhoods
    - **Privacy (w₄)** — avoid residential overflights (camera-equipped drones)

    **Try this demo sequence:**
    1. Start with "Profit-First" — route cuts straight through residential areas
    2. Click "Community Resident" — route detours around vulnerable neighborhoods
    3. Click "Simulate Day (50 deliveries)" — reveals *cumulative* burden
       patterns no single route can show
    4. Regenerate the map, try again — the same ethical patterns emerge on
       different urban layouts

    **Key academic insight:** A single delivery route can look equitable
    while a delivery *fleet* systematically underserves low-income areas.
    The cumulative burden heatmap reveals this distributional inequity.
    """)

st.caption("Jaime Chueca Arteaga · Ethics of Robotics in Automation · Final Project")