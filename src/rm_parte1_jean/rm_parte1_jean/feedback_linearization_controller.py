#!/usr/bin/env python3
"""
Controlador por Linearização por Realimentação de Ponto Deslocado à distância d
(Input-Output Feedback Linearization / Lookahead Point Control) — rm_parte1_jean.

Modelo direto do ponto deslocado P_d = (x_d, y_d) localizado a uma distância d > 0
à frente do centro do eixo das rodas (x, y):

    x_d = x + d * cos(theta)
    y_d = y + d * sin(theta)

Derivando no tempo, a cinemática torna-se:

    [ x_d_dot ]   [ cos(theta)   -d*sin(theta) ] [ v ]
    [ y_d_dot ] = [ sin(theta)    d*cos(theta) ] [ w ]   = M(theta) * [v, w]^T

Como det(M(theta)) = d != 0 para todo theta, M(theta) é globalmente inversível:

                  [  cos(theta)      sin(theta)   ]
    M(theta)^-1 = [ -sin(theta)/d    cos(theta)/d ]

Com o controle virtual em coordenadas cartesianas (feedforward + proporcional):

    u_x = vx_r + kx * (x_r - x_d)
    u_y = vy_r + ky * (y_r - y_d)

os comandos físicos (v, w) são obtidos diretamente por:

    [ v ]             [ u_x ]
    [ w ] = M(theta)^-1 [ u_y ]

resultando em dinâmica linear exata e desacoplada para o erro do ponto deslocado:
    e_x_dot + kx * e_x = 0,   e_y_dot + ky * e_y = 0.
"""

import math


def wrap_angle(angle: float) -> float:
    """Normaliza um ângulo para o intervalo [-pi, pi]."""
    return math.atan2(math.sin(angle), math.cos(angle))


def control_point_position(x: float, y: float, yaw: float, d: float):
    """Calcula a posição cartesiana do ponto deslocado P_d = (x_d, y_d)."""
    x_d = x + d * math.cos(yaw)
    y_d = y + d * math.sin(yaw)
    return x_d, y_d


def invert_kinematic_matrix(
    yaw: float,
    u_x: float,
    u_y: float,
    d: float,
    max_v: float = 0.55,
    max_w: float = 2.40,
    allow_reverse: bool = True,
):
    """
    Aplica a inversa exata M(theta)^-1 ao controle virtual [u_x, u_y]^T:
        v =  cos(theta) * u_x + sin(theta) * u_y
        w = (-sin(theta) * u_x + cos(theta) * u_y) / d
    e realiza saturação proporcional preservando a direção de [u_x, u_y]^T.
    """
    if d <= 1e-4:
        raise ValueError(f'Distância d do ponto deslocado deve ser > 0 (recebido: {d}).')

    c = math.cos(yaw)
    s = math.sin(yaw)

    v = c * u_x + s * u_y
    w = (-s * u_x + c * u_y) / d

    if not allow_reverse and v < 0.0:
        v = 0.0

    # Escalonamento proporcional preserva exatamente a direção do vetor u = [u_x, u_y]^T
    scale = 1.0
    if abs(v) > max_v:
        scale = min(scale, max_v / abs(v))
    if abs(w) > max_w:
        scale = min(scale, max_w / abs(w))

    return v * scale, w * scale


def go_to_start_feedback_linearization(
    x: float,
    y: float,
    yaw: float,
    x0: float,
    y0: float,
    yaw0: float,
    d: float = 0.15,
    kp: float = 1.6,
    kp_align: float = 2.2,
    max_v: float = 0.45,
    max_w: float = 2.00,
):
    """
    Conduz o ponto deslocado P_d = (x + d*cos(yaw), y + d*sin(yaw)) diretamente da
    origem até o ponto inicial da curva (x0, y0) usando a própria lei linearizada:
        [v, w]^T = M(theta)^-1 * [kp * (x0 - x_d), kp * (y0 - y_d)]^T.

    Como M(theta)^-1 é globalmente inversível para todo theta, assim que P_d alcança
    (x0, y0) (distância <= 4 cm), o seguimento das 5 trajetórias inicia imediatamente
    com erro inicial mínimo e transição suave de orientação.
    """
    x_d, y_d = control_point_position(x, y, yaw, d)
    e_x = x0 - x_d
    e_y = y0 - y_d
    dist_d = math.hypot(e_x, e_y)

    if dist_d <= 0.04:
        return 0.0, 0.0, True

    u_x = kp * e_x
    u_y = kp * e_y
    v, w = invert_kinematic_matrix(
        yaw, u_x, u_y, d=d, max_v=max_v, max_w=max_w, allow_reverse=True
    )
    return v, w, False


def track_reference_feedback_linearization(
    x: float,
    y: float,
    yaw: float,
    x_r: float,
    y_r: float,
    vx_r: float,
    vy_r: float,
    d: float = 0.15,
    kx: float = 2.0,
    ky: float = 2.0,
    max_v: float = 0.55,
    max_w: float = 2.40,
):
    """
    Controlador de Linearização por Realimentação de Ponto Deslocado à distância d:
        x_d = x + d*cos(yaw),   y_d = y + d*sin(yaw)
        u_x = vx_r + kx * (x_r - x_d)
        u_y = vy_r + ky * (y_r - y_d)
        [v, w]^T = M(yaw)^-1 * [u_x, u_y]^T

    Retorna:
        v, w, err_d, err_center, x_d, y_d
    """
    x_d, y_d = control_point_position(x, y, yaw, d)

    e_x = x_r - x_d
    e_y = y_r - y_d

    u_x = vx_r + kx * e_x
    u_y = vy_r + ky * e_y

    v, w = invert_kinematic_matrix(
        yaw, u_x, u_y, d=d, max_v=max_v, max_w=max_w, allow_reverse=True
    )

    err_d = math.hypot(e_x, e_y)
    err_center = math.hypot(x_r - x, y_r - y)
    return v, w, err_d, err_center, x_d, y_d
