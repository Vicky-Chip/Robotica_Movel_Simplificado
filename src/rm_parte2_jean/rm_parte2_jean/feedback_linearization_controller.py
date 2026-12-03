#!/usr/bin/env python3
"""
Controlador por Linearização por Realimentação de Ponto Deslocado à distância d
(Input-Output Feedback Linearization) para seguimento de trajetórias planejadas
(A* e Wavefront) em rm_parte2_jean.

Modelo direto do ponto deslocado P_d = (x_d, y_d):
    x_d = x + d * cos(theta)
    y_d = y + d * sin(theta)

    [ x_d_dot ]   [ cos(theta)   -d*sin(theta) ] [ v ]
    [ y_d_dot ] = [ sin(theta)    d*cos(theta) ] [ w ]

Inversão exata M(theta)^-1:
    [ v ]   [  cos(theta)      sin(theta)   ] [ u_x ]
    [ w ] = [ -sin(theta)/d    cos(theta)/d ] [ u_y ]

com lei virtual:
    u_x = vx_ff + kp * (x_ref_d - x_d)
    u_y = vy_ff + kp * (y_ref_d - y_d)
"""

import math
import numpy as np


def control_point_position(x: float, y: float, yaw: float, d: float):
    """Retorna a posição (x_d, y_d) do ponto deslocado à distância d à frente do chassi."""
    return x + d * math.cos(yaw), y + d * math.sin(yaw)


def invert_kinematic_matrix(
    yaw: float,
    u_x: float,
    u_y: float,
    d: float,
    max_v: float = 0.50,
    max_w: float = 2.40,
    min_v: float = -0.10,
):
    """
    Aplica M(theta)^-1 ao controle virtual [u_x, u_y]^T com saturação proporcional
    que preserva a direção do vetor de velocidade desejada do ponto deslocado.
    """
    c = math.cos(yaw)
    s = math.sin(yaw)

    v = c * u_x + s * u_y
    w = (-s * u_x + c * u_y) / d

    if v < min_v:
        v = min_v

    scale = 1.0
    if abs(v) > max_v:
        scale = min(scale, max_v / abs(v))
    if abs(w) > max_w:
        scale = min(scale, max_w / abs(w))

    return v * scale, w * scale


def track_polyline_feedback_linearization(
    x: float,
    y: float,
    yaw: float,
    px_arr: np.ndarray,
    py_arr: np.ndarray,
    track_idx: int,
    d: float = 0.15,
    kp: float = 2.2,
    lookahead_d: float = 0.14,
    speed_limit: float = 0.50,
    max_w: float = 2.40,
):
    """
    Segue uma polilinha planejada (A* ou Wavefront) aplicando o controlador de
    linearização por realimentação do ponto deslocado à distância d.

    Retorna:
        (reached, v_cmd, w_cmd, new_track_idx, ref_x, ref_y, cross_err_center)
    """
    n_pts = len(px_arr)
    gx = float(px_arr[-1])
    gy = float(py_arr[-1])
    dist_goal_center = math.hypot(gx - x, gy - y)

    # Erro transversal verdadeiro do centro do chassi até a polilinha (para comparação justa)
    dists_center = np.hypot(px_arr - x, py_arr - y)
    cross_err = float(np.min(dists_center))

    # Posição do ponto deslocado controlado P_d = (x_d, y_d)
    x_d, y_d = control_point_position(x, y, yaw, d)
    dists_d = np.hypot(px_arr - x_d, py_arr - y_d)

    # Avanço monotônico na janela local à frente
    win_end = min(n_pts, track_idx + 18)
    if win_end > track_idx:
        sub_d = dists_d[track_idx:win_end]
        nearest_local = track_idx + int(np.argmin(sub_d))
        if nearest_local > track_idx and sub_d[nearest_local - track_idx] < 0.30:
            track_idx = nearest_local

    # Cenoura a distância lookahead_d à frente do ponto deslocado P_d
    while track_idx < n_pts - 1:
        d_c = math.hypot(float(px_arr[track_idx]) - x_d, float(py_arr[track_idx]) - y_d)
        if d_c < lookahead_d:
            track_idx += 1
        else:
            break

    # Critério de chegada do centro do robô ao destino (gx, gy)
    if (track_idx >= n_pts - 3 and dist_goal_center <= 0.105) or dist_goal_center <= 0.085:
        return True, 0.0, 0.0, track_idx, gx, gy, cross_err

    # Referência e feedforward para o ponto deslocado P_d
    if track_idx >= n_pts - 2:
        # Aproximação final: projeta a meta do ponto deslocado d metros adiante de (gx, gy)
        # na tangente final do caminho, de modo que o centro (x, y) pare exatamente sobre (gx, gy)
        i_tail = max(0, n_pts - 8)
        tdx = gx - float(px_arr[i_tail])
        tdy = gy - float(py_arr[i_tail])
        tnorm = math.hypot(tdx, tdy)
        if tnorm < 1e-4:
            tdx = gx - x
            tdy = gy - y
            tnorm = max(1e-4, math.hypot(tdx, tdy))
        tx_end = tdx / tnorm
        ty_end = tdy / tnorm

        ref_x_d = gx + d * tx_end
        ref_y_d = gy + d * ty_end
        vx_ff = 0.0
        vy_ff = 0.0
        ref_vis_x, ref_vis_y = gx, gy
    else:
        cx = float(px_arr[track_idx])
        cy = float(py_arr[track_idx])

        # Tangente unitária local da polilinha em track_idx
        i0 = max(0, track_idx - 1)
        i1 = min(n_pts - 1, track_idx + 3)
        tdx = float(px_arr[i1]) - float(px_arr[i0])
        tdy = float(py_arr[i1]) - float(py_arr[i0])
        tnorm = math.hypot(tdx, tdy)
        if tnorm > 1e-5:
            tx = tdx / tnorm
            ty = tdy / tnorm
        else:
            dx_c = cx - x_d
            dy_c = cy - y_d
            cnorm = max(1e-5, math.hypot(dx_c, dy_c))
            tx = dx_c / cnorm
            ty = dy_c / cnorm

        # Rampa suave de desaceleração na aproximação do ponto final
        ramp = max(0.0, min(1.0, (dist_goal_center - 0.06) / 0.38))
        v_ff = 0.72 * speed_limit * ramp

        ref_x_d = cx
        ref_y_d = cy
        vx_ff = v_ff * tx
        vy_ff = v_ff * ty
        ref_vis_x, ref_vis_y = cx, cy

    # Lei linearizada em coordenadas cartesianas do ponto deslocado:
    # u_x = vx_ff + kp * (ref_x_d - x_d)
    # u_y = vy_ff + kp * (ref_y_d - y_d)
    u_x = vx_ff + kp * (ref_x_d - x_d)
    u_y = vy_ff + kp * (ref_y_d - y_d)

    v, w = invert_kinematic_matrix(
        yaw, u_x, u_y, d=d, max_v=speed_limit, max_w=max_w, min_v=-0.08
    )

    return False, v, w, track_idx, ref_vis_x, ref_vis_y, cross_err
