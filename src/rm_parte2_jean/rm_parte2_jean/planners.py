#!/usr/bin/env python3
"""
Módulo de Inflação de Obstáculos (C-Space) e Planejamento Ponto-a-Ponto (rm_parte2_simp):
1) inflate_occupancy_grid:
   Infla morfologicamente todas as células ocupadas do mapa SLAM pelo raio de segurança R_inf
   (raio do chassi + margem de segurança) e calcula o campo de distância Brushfire.
2) astar_grid_search:
   Algoritmo A* clássico em vizinhança-8 com custo euclidiano (1 e sqrt(2)) e heurística
   euclidiana admissível h(n) = ||n - goal||_2.
3) wavefront_grid_search:
   Algoritmo Wavefront clássico (Barraquand-Latombe / NF1) por propagação em onda (BFS)
   em vizinhança-4 (Manhattan) a partir do objetivo (W(goal) = 0, W(viz) = W(atual) + 1)
   e descida mais íngreme com desempate por maior distância aos obstáculos.
4) plan_point_to_point:
   Gera a trajetória global livre de colisão entre (x_start, y_start) e (x_goal, y_goal)
   para o planejador escolhido ('astar' ou 'wavefront') e calcula todas as métricas comparativas.
"""

from collections import deque
import heapq
import math
import time
import numpy as np


# 10 Pontos de Interesse (x [m], y [m], yaw [rad], rótulo descritivo) para comparação A* vs Wavefront
BENCHMARK_10_POINTS = [
    (2.80,  3.40,  0.7854, "P1: Nordeste (atrás da Esfera)"),
    (-1.20, 3.60,  3.1416, "P2: Norte (após o Cilindro)"),
    (-3.20, 1.40, -1.5708, "P3: Noroeste (contornando Bloco L)"),
    (-3.20, -1.60, -0.7854, "P4: Sudoeste (contornando Cubo)"),
    (0.00, -2.60,  0.0000, "P5: Sul (após o Losango 45°)"),
    (3.00, -2.00,  0.5236, "P6: Sudeste (atrás da Barreira)"),
    (0.40,  2.00,  2.3562, "P7: Centro-Norte (entre Esfera e Cilindro)"),
    (-2.60, -2.80, -2.3562, "P8: Canto Sudoeste (diagonal longa)"),
    (3.20,  0.80,  1.5708, "P9: Leste (travessia transversal)"),
    (0.00,  0.00,  0.0000, "P10: Retorno à Origem Central (0, 0)"),
]


def inflate_occupancy_grid(occ_mask: np.ndarray, resolution: float, inflation_radius: float = 0.37):
    """
    Recebe máscara booleana (H, W) de células ocupadas do SLAM e realiza:
      - Dilatação morfológica por disco euclidiano de raio `inflation_radius` [m];
      - Cálculo de distância Brushfire (em células) até a fronteira inflada para desempate seguro.
    Retorna (inflated_mask, brushfire_dist).
    """
    h, w = occ_mask.shape
    inflated = np.zeros((h, w), dtype=bool)
    obs_ys, obs_xs = np.where(occ_mask)

    if len(obs_ys) > 0:
        rad_cells = int(math.ceil(inflation_radius / resolution))
        r_sq = (inflation_radius / resolution) ** 2
        for dy in range(-rad_cells, rad_cells + 1):
            for dx in range(-rad_cells, rad_cells + 1):
                if dx * dx + dy * dy <= r_sq:
                    ys_n = np.clip(obs_ys + dy, 0, h - 1)
                    xs_n = np.clip(obs_xs + dx, 0, w - 1)
                    inflated[ys_n, xs_n] = True

    bf = np.full((h, w), 999, dtype=np.int32)
    q = deque()
    iy, ix = np.where(inflated)
    for y0, x0 in zip(iy.tolist(), ix.tolist()):
        bf[y0, x0] = 0
        q.append((y0, x0))

    while q:
        cy, cx = q.popleft()
        nd = int(bf[cy, cx]) + 1
        if nd > 30:
            continue
        for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
            if 0 <= ny < h and 0 <= nx < w and bf[ny, nx] > nd:
                bf[ny, nx] = nd
                q.append((ny, nx))

    return inflated, bf


def nearest_free_cell(inflated: np.ndarray, rc):
    """Garante que o ponto inicial/final da busca caia na célula livre mais próxima."""
    h, w = inflated.shape
    r0 = int(np.clip(rc[0], 0, h - 1))
    c0 = int(np.clip(rc[1], 0, w - 1))
    if not inflated[r0, c0]:
        return (r0, c0)

    visited = {(r0, c0)}
    q = deque([(r0, c0)])
    while q:
        r, c = q.popleft()
        if not inflated[r, c]:
            return (r, c)
        for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1),
                       (r - 1, c - 1), (r - 1, c + 1), (r + 1, c - 1), (r + 1, c + 1)):
            if 0 <= nr < h and 0 <= nc < w and (nr, nc) not in visited:
                visited.add((nr, nc))
                q.append((nr, nc))
    return (r0, c0)


def astar_grid_search(inflated: np.ndarray, brushfire: np.ndarray, start_rc, goal_rc):
    """
    A* em grade 8-conectada com custo euclidiano exato (1 e sqrt(2)) e heurística euclidiana.
    Retorna (path_rc, expanded_cells, elapsed_ms).
    """
    t0 = time.perf_counter()
    h, w = inflated.shape
    start = nearest_free_cell(inflated, start_rc)
    goal = nearest_free_cell(inflated, goal_rc)

    if start == goal:
        return [start], 1, (time.perf_counter() - t0) * 1000.0

    gy, gx = goal
    g_cost = {start: 0.0}
    parent = {}
    pq = [(math.hypot(gy - start[0], gx - start[1]), 0.0, start)]
    closed = set()
    expanded = 0

    sqrt2 = math.sqrt(2.0)
    nbrs8 = (
        (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
        (-1, -1, sqrt2), (-1, 1, sqrt2), (1, -1, sqrt2), (1, 1, sqrt2),
    )

    while pq:
        _, gv, cur = heapq.heappop(pq)
        if cur in closed:
            continue
        closed.add(cur)
        expanded += 1
        if cur == goal:
            break

        cy, cx = cur
        for dy, dx, step_cost in nbrs8:
            ny, nx = cy + dy, cx + dx
            if not (0 <= ny < h and 0 <= nx < w) or inflated[ny, nx]:
                continue
            if dy != 0 and dx != 0 and (inflated[cy + dy, cx] or inflated[cy, cx + dx]):
                continue
            tie_clear = 0.01 * max(0, 5 - int(brushfire[ny, nx]))
            ng = gv + step_cost * (1.0 + tie_clear)
            if ng < g_cost.get((ny, nx), 1e18):
                g_cost[(ny, nx)] = ng
                parent[(ny, nx)] = cur
                f_val = ng + math.hypot(gy - ny, gx - nx)
                heapq.heappush(pq, (f_val, ng, (ny, nx)))

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if goal not in parent:
        return [start, goal], expanded, elapsed_ms

    path = []
    cur = goal
    while cur in parent:
        path.append(cur)
        cur = parent[cur]
    path.append(start)
    path.reverse()
    return path, expanded, elapsed_ms


def wavefront_grid_search(inflated: np.ndarray, brushfire: np.ndarray, start_rc, goal_rc):
    """
    Wavefront (Potencial Discreto / NF1) clássico em vizinhança-4 (Manhattan):
    Propaga frente de onda inteira W(goal) = 0, W(viz) = W(atual) + 1 por busca em largura (BFS)
    até atingir `start`, e extrai o caminho por descida estrita W - 1 priorizando maior folga.
    Retorna (path_rc, expanded_cells, elapsed_ms).
    """
    t0 = time.perf_counter()
    h, w = inflated.shape
    start = nearest_free_cell(inflated, start_rc)
    goal = nearest_free_cell(inflated, goal_rc)

    if start == goal:
        return [start], 1, (time.perf_counter() - t0) * 1000.0

    wave = np.full((h, w), -1, dtype=np.int32)
    wave[goal[0], goal[1]] = 0
    q = deque([goal])
    expanded = 0

    while q:
        cy, cx = q.popleft()
        expanded += 1
        if (cy, cx) == start:
            break
        next_w = int(wave[cy, cx]) + 1
        for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
            if 0 <= ny < h and 0 <= nx < w and not inflated[ny, nx] and wave[ny, nx] == -1:
                wave[ny, nx] = next_w
                q.append((ny, nx))

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if wave[start[0], start[1]] == -1:
        return [start, goal], expanded, elapsed_ms

    path = [start]
    cur = start
    max_iters = h * w
    for _ in range(max_iters):
        if cur == goal:
            break
        cy, cx = cur
        cur_w = int(wave[cy, cx])
        candidates = []
        for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
            if 0 <= ny < h and 0 <= nx < w and 0 <= wave[ny, nx] < cur_w:
                candidates.append((int(wave[ny, nx]), -int(brushfire[ny, nx]), (ny, nx)))
        if not candidates:
            break
        candidates.sort()
        cur = candidates[0][2]
        path.append(cur)

    return path, expanded, elapsed_ms


def _smooth_grid_path(pts_xy: np.ndarray, inflated: np.ndarray, origin_x: float, origin_y: float, res: float, iterations: int = 2) -> np.ndarray:
    """Suavização leve verificada contra colisão."""
    if len(pts_xy) <= 3 or iterations <= 0:
        return pts_xy
    out = pts_xy.copy()
    h, w = inflated.shape
    for _ in range(iterations):
        nxt = out.copy()
        for i in range(1, len(out) - 1):
            cand = 0.25 * out[i - 1] + 0.50 * out[i] + 0.25 * out[i + 1]
            r = int(np.clip((cand[1] - origin_y) / res, 0, h - 1))
            c = int(np.clip((cand[0] - origin_x) / res, 0, w - 1))
            if not inflated[r, c]:
                nxt[i] = cand
        out = nxt
    return out


def _count_grid_turns(path_rc) -> int:
    if len(path_rc) < 3:
        return 0
    turns = 0
    prev_dir = (path_rc[1][0] - path_rc[0][0], path_rc[1][1] - path_rc[0][1])
    for i in range(2, len(path_rc)):
        cur_dir = (path_rc[i][0] - path_rc[i - 1][0], path_rc[i][1] - path_rc[i - 1][1])
        if cur_dir != prev_dir:
            turns += 1
            prev_dir = cur_dir
    return turns


def plan_point_to_point(
    start_xy,
    goal_xy,
    occ_mask: np.ndarray,
    inflated: np.ndarray,
    brushfire: np.ndarray,
    origin_x: float,
    origin_y: float,
    resolution: float,
    planner_name: str = 'astar',
    ds_resample: float = 0.04,
):
    """
    Planeja o caminho global livre de colisão entre `start_xy = (x0, y0)` e `goal_xy = (xg, yg)`
    usando `astar` (8-conectado euclidiano) ou `wavefront` (4-conectado Manhattan).
    Retorna dicionário com path_x, path_y, raw_x, raw_y, expanded_cells, plan_time_ms,
    length_m, raw_length_m, num_turns, min_clearance_m.
    """
    h, w = inflated.shape

    def to_rc(pt):
        r = int(np.clip((pt[1] - origin_y) / resolution, 0, h - 1))
        c = int(np.clip((pt[0] - origin_x) / resolution, 0, w - 1))
        return (r, c)

    def to_xy(rc):
        return np.array([origin_x + (rc[1] + 0.5) * resolution, origin_y + (rc[0] + 0.5) * resolution])

    start_rc = to_rc(start_xy)
    goal_rc = to_rc(goal_xy)

    is_astar = (planner_name.lower().strip() == 'astar')
    search_fn = astar_grid_search if is_astar else wavefront_grid_search
    smooth_iters = 2 if is_astar else 1

    path_rc, expanded_cells, plan_time_ms = search_fn(inflated, brushfire, start_rc, goal_rc)
    num_turns = _count_grid_turns(path_rc)

    raw_xy = np.array([to_xy(rc) for rc in path_rc], dtype=float)
    if len(raw_xy) >= 1:
        raw_xy[0] = np.array(start_xy, dtype=float)
        raw_xy[-1] = np.array(goal_xy, dtype=float)
    else:
        raw_xy = np.array([start_xy, goal_xy], dtype=float)

    if len(raw_xy) == 1:
        raw_xy = np.vstack([raw_xy[0], raw_xy[0]])

    raw_seg_d = np.hypot(np.diff(raw_xy[:, 0]), np.diff(raw_xy[:, 1]))
    raw_length_m = float(np.sum(raw_seg_d))

    smoothed_xy = _smooth_grid_path(raw_xy, inflated, origin_x, origin_y, resolution, iterations=smooth_iters)
    diffs = np.hypot(np.diff(smoothed_xy[:, 0]), np.diff(smoothed_xy[:, 1]))
    keep = np.insert(diffs > 1e-4, 0, True)
    smoothed_xy = smoothed_xy[keep]
    if len(smoothed_xy) < 2:
        smoothed_xy = np.array([start_xy, goal_xy], dtype=float)

    seg_d = np.hypot(np.diff(smoothed_xy[:, 0]), np.diff(smoothed_xy[:, 1]))
    cum_s = np.insert(np.cumsum(seg_d), 0, 0.0)
    total_len = float(cum_s[-1])

    if total_len < 1e-4:
        px = np.array([float(start_xy[0]), float(goal_xy[0])])
        py = np.array([float(start_xy[1]), float(goal_xy[1])])
    else:
        s_grid = np.arange(0.0, total_len, ds_resample)
        if len(s_grid) < 2 or s_grid[-1] < total_len:
            s_grid = np.append(s_grid, total_len)
        px = np.interp(s_grid, cum_s, smoothed_xy[:, 0])
        py = np.interp(s_grid, cum_s, smoothed_xy[:, 1])

    # Cálculo da folga mínima aos obstáculos detectados no SLAM
    obs_ys, obs_xs = np.where(occ_mask)
    if len(obs_ys) > 0:
        obs_wx = origin_x + (obs_xs + 0.5) * resolution
        obs_wy = origin_y + (obs_ys + 0.5) * resolution
        # Amostra pontos da trajetória para distância mínima
        sub_px = px[::2] if len(px) > 4 else px
        sub_py = py[::2] if len(py) > 4 else py
        dx_m = sub_px[:, None] - obs_wx[None, :]
        dy_m = sub_py[:, None] - obs_wy[None, :]
        min_clearance_m = float(np.sqrt(np.min(dx_m * dx_m + dy_m * dy_m)))
    else:
        min_clearance_m = 2.0

    return {
        'planner': 'astar' if is_astar else 'wavefront',
        'path_x': px,
        'path_y': py,
        'raw_x': raw_xy[:, 0],
        'raw_y': raw_xy[:, 1],
        'expanded_cells': int(expanded_cells),
        'plan_time_ms': float(plan_time_ms),
        'length_m': float(total_len),
        'raw_length_m': float(raw_length_m),
        'num_turns': int(num_turns),
        'min_clearance_m': float(min_clearance_m),
    }
