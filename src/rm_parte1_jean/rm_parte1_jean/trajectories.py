#!/usr/bin/env python3
"""
Parametrização analítica das 5 trajetórias centralizadas na origem (0, 0)
para a Arena 10x10m (rm_parte1):

  1) Lissajous 5:3          -> x(t) = A cos(5 w t),  y(t) = A sin(3 w t)
  2) Lissajous 3:5 (rot 90) -> x(t) = A cos(3 w t),  y(t) = A sin(5 w t)
  3) Harmônica 1:3          -> x(t) = A cos(1 w t),  y(t) = A sin(3 w t)
  4) Harmônica 3:1 (rot 90) -> x(t) = A cos(3 w t),  y(t) = A sin(1 w t)
  5) Círculo Padrão 1:1     -> x(t) = A cos(1 w t),  y(t) = A sin(1 w t)
"""

import math


TRAJECTORIES_SPEC = {
    1: {
        'name': 'Trajetória 1: Lissajous (cos 5t, sen 3t)',
        'short': 'cos(5t), sen(3t)',
        'fx': 5.0,
        'fy': 3.0,
        'omega': 0.020,
    },
    2: {
        'name': 'Trajetória 2: Lissajous Rot. 90° (cos 3t, sen 5t)',
        'short': 'cos(3t), sen(5t)',
        'fx': 3.0,
        'fy': 5.0,
        'omega': 0.020,
    },
    3: {
        'name': 'Trajetória 3: Harmônica (cos t, sen 3t)',
        'short': 'cos(t), sen(3t)',
        'fx': 1.0,
        'fy': 3.0,
        'omega': 0.035,
    },
    4: {
        'name': 'Trajetória 4: Harmônica Rot. 90° (cos 3t, sen t)',
        'short': 'cos(3t), sen(t)',
        'fx': 3.0,
        'fy': 1.0,
        'omega': 0.035,
    },
    5: {
        'name': 'Trajetória 5: Círculo Padrão (cos t, sen t)',
        'short': 'cos(t), sen(t)',
        'fx': 1.0,
        'fy': 1.0,
        'omega': 0.100,
    },
}


def trajectory_period(traj_id: int) -> float:
    """Retorna o período completo T = 2*pi / omega [s] de uma volta fechada da trajetória."""
    omega = TRAJECTORIES_SPEC[traj_id]['omega']
    return (2.0 * math.pi) / omega


def compute_reference(traj_id: int, t: float, amplitude: float = 3.0):
    """
    Calcula posição (x_r, y_r), velocidade (vx_r, vy_r) e aceleração (ax_r, ay_r)
    da referência analítica centralizada em (0, 0) no instante t [s].
    """
    spec = TRAJECTORIES_SPEC[traj_id]
    fx = spec['fx']
    fy = spec['fy']
    w = spec['omega']

    arg_x = fx * w * t
    arg_y = fy * w * t

    x_r = amplitude * math.cos(arg_x)
    y_r = amplitude * math.sin(arg_y)

    vx_r = -amplitude * fx * w * math.sin(arg_x)
    vy_r = amplitude * fy * w * math.cos(arg_y)

    ax_r = -amplitude * ((fx * w) ** 2) * math.cos(arg_x)
    ay_r = -amplitude * ((fy * w) ** 2) * math.sin(arg_y)

    return x_r, y_r, vx_r, vy_r, ax_r, ay_r
