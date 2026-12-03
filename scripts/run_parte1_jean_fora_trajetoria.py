#!/usr/bin/env python3
"""
Complemento 1 + Complemento 2 de rm_parte1_jean (atendendo 100% da Seção 3.2):
  1) Gera o painel complementar `parte1_jean_controles_posicoes.png` com as posições
     x_d(t) vs x_r(t), y_d(t) vs y_r(t) e os sinais de controle v(t) e w(t) para as
     5 trajetórias já simuladas em `telemetry_parte1_jean.npz`.
  2) Executa e grava no Gazebo Harmonic o ensaio dedicado com CONDIÇÃO INICIAL FORA
     DA TRAJETÓRIA DE REFERÊNCIA:
       - Robô inicia na origem (0,00, 0,00, 0°) => P_d(0) = (0,15, 0,00)
       - Trajetória 3: Harmônica (A cos t, A sen 3t), com múltiplas mudanças de
         curvatura, iniciando em Ref(0) = (3,00, 0,00) => erro inicial = 2,85 m!
       - Demonstra na prática a saturação proporcional no transiente inicial, a
         convergência exponencial pós-saturação e o rastreamento em regime permanente.
     Exporta:
       * /home/victorya/robotica_wsV13/parte1_jean_controles_posicoes.png
       * /home/victorya/robotica_wsV13/parte1_jean_fora_trajetoria.png
       * /home/victorya/robotica_wsV13/simulacao_parte1_jean_fora_trajetoria.mp4
       * /home/victorya/robotica_wsV13/telemetry_parte1_jean_fora_trajetoria.npz
       * /home/victorya/robotica_wsV13/parte1_jean_fora_trajetoria_metrics.json
       * /home/victorya/robotica_wsV13/gz_log_parte1_jean_fora_trajetoria/state.tlog
"""

import argparse
import json
import math
import os
import shutil
import signal
import sqlite3
import subprocess
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

os.environ.setdefault('ROS_DOMAIN_ID', '88')
os.environ.pop('ROS_LOCALHOST_ONLY', None)
os.environ.setdefault('ROS_AUTOMATIC_DISCOVERY_RANGE', 'LOCALHOST')
os.environ.setdefault('GZ_IP', '127.0.0.1')
os.environ.setdefault('IGN_IP', '127.0.0.1')

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped, Twist
from ros_gz_interfaces.msg import Contacts
from std_msgs.msg import String

from recording_utils import export_gazebo_playback_log


WORKSPACE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARTIFACT_DIR = os.path.join(WORKSPACE_DIR, 'resultados', 'gerados')
os.makedirs(ARTIFACT_DIR, exist_ok=True)

TRAJ_COLORS = {
    1: ('T1: cos(5t), sen(3t)', '#1f77b4'),
    2: ('T2: cos(3t), sen(5t)', '#2ca02c'),
    3: ('T3: cos(t), sen(3t)',  '#d62728'),
    4: ('T4: cos(3t), sen(t)',  '#9467bd'),
    5: ('T5: cos(t), sen(t)',   '#ff7f0e'),
}


def generate_5traj_controls_positions_plot(
    npz_path: str = f'{WORKSPACE_DIR}/telemetry_parte1_jean.npz',
    out_png: str = f'{WORKSPACE_DIR}/parte1_jean_controles_posicoes.png',
    artifact_png: str = f'{ARTIFACT_DIR}/parte1_jean_controles_posicoes.png',
    max_v: float = 0.55,
    max_w: float = 2.40,
):
    """Gera painel 2x2 com x_d(t) vs x_r(t), y_d(t) vs y_r(t), v(t) e w(t) das 5 curvas."""
    data = np.load(npz_path)
    t = data['time']
    xd = data['xd']
    yd = data['yd']
    xr = data['xr']
    yr = data['yr']
    tid = data['traj_id']
    cmd_v = data['cmd_v']
    cmd_w = data['cmd_w']
    d_val = float(data['control_point_d'][0]) if 'control_point_d' in data else 0.15

    mask = tid >= 1
    tm = t[mask]
    t0 = float(tm[0])
    tm = tm - t0
    xdm, ydm = xd[mask], yd[mask]
    xrm, yrm = xr[mask], yr[mask]
    vm, wm = cmd_v[mask], cmd_w[mask]
    tidm = tid[mask]

    # Fronteiras entre as 5 trajetórias
    boundaries = []
    for k in range(1, 6):
        idxs = np.where(tidm == k)[0]
        if len(idxs) > 0:
            boundaries.append((k, float(tm[idxs[0]]), float(tm[idxs[-1]])))

    fig, axes = plt.subplots(2, 2, figsize=(19.0, 11.5))
    fig.suptitle(
        f'rm_parte1_jean — Posições Temporais e Sinais de Controle v(t) e ω(t) nas 5 Trajetórias (d = {d_val:.2f} m)\n'
        'Linearização por Realimentação de Ponto Deslocado: [v, ω]ᵀ = M(θ)⁻¹ [ẋ_r + k_x(x_r − x_d), ẏ_r + k_y(y_r − y_d)]ᵀ',
        fontsize=13.8, fontweight='bold'
    )

    # [0, 0] Posição X_d(t) vs X_r(t)
    ax = axes[0, 0]
    ax.plot(tm, xrm, 'k--', lw=1.6, alpha=0.75, label='Referência x_r(t)')
    for k, t_start, t_end in boundaries:
        mk = tidm == k
        lbl, col = TRAJ_COLORS[k]
        ax.plot(tm[mk], xdm[mk], color=col, lw=1.5, alpha=0.90, label=lbl)
        if k > 1:
            ax.axvline(t_start, color='gray', linestyle=':', lw=1.0, alpha=0.65)
    rmse_x = float(np.sqrt(np.mean((xrm - xdm) ** 2))) * 1000.0
    ax.set_title(f'Posição Horizontal x_d(t) vs x_r(t) — RMSE_x = {rmse_x:.2f} mm', fontweight='bold', fontsize=11.0)
    ax.set_xlabel('Tempo de Rastreamento [s]')
    ax.set_ylabel('Coordenada X [m]')
    ax.set_ylim(-3.55, 3.65)
    ax.grid(True, linestyle=':', alpha=0.55)
    ax.legend(loc='lower right', fontsize=7.6, ncol=2)

    # [0, 1] Posição Y_d(t) vs Y_r(t)
    ax = axes[0, 1]
    ax.plot(tm, yrm, 'k--', lw=1.6, alpha=0.75, label='Referência y_r(t)')
    for k, t_start, t_end in boundaries:
        mk = tidm == k
        lbl, col = TRAJ_COLORS[k]
        ax.plot(tm[mk], ydm[mk], color=col, lw=1.5, alpha=0.90, label=lbl)
        if k > 1:
            ax.axvline(t_start, color='gray', linestyle=':', lw=1.0, alpha=0.65)
    rmse_y = float(np.sqrt(np.mean((yrm - ydm) ** 2))) * 1000.0
    ax.set_title(f'Posição Vertical y_d(t) vs y_r(t) — RMSE_y = {rmse_y:.2f} mm', fontweight='bold', fontsize=11.0)
    ax.set_xlabel('Tempo de Rastreamento [s]')
    ax.set_ylabel('Coordenada Y [m]')
    ax.set_ylim(-3.55, 3.65)
    ax.grid(True, linestyle=':', alpha=0.55)
    ax.legend(loc='lower right', fontsize=7.6, ncol=2)

    # [1, 0] Sinal de controle v(t)
    ax = axes[1, 0]
    for k, t_start, t_end in boundaries:
        mk = tidm == k
        lbl, col = TRAJ_COLORS[k]
        ax.plot(tm[mk], vm[mk], color=col, lw=1.25, alpha=0.90, label=lbl)
        if k > 1:
            ax.axvline(t_start, color='gray', linestyle=':', lw=1.0, alpha=0.65)
    ax.axhline(max_v, color='crimson', linestyle='--', lw=1.3, label=f'Limite ±v_máx (±{max_v:.2f} m/s)')
    ax.axhline(-max_v, color='crimson', linestyle='--', lw=1.3)
    ax.axhline(0.0, color='black', lw=0.7, alpha=0.45)
    sat_v_pct = float(np.mean(np.abs(vm) >= max_v - 1e-3)) * 100.0
    ax.set_title(
        f'Sinal de Controle Linear v(t) — Máx |v| = {float(np.max(np.abs(vm))):.3f} m/s | Saturação = {sat_v_pct:.2f}%',
        fontweight='bold', fontsize=11.0
    )
    ax.set_xlabel('Tempo de Rastreamento [s]')
    ax.set_ylabel('Velocidade Linear v(t) [m/s]')
    ax.set_ylim(-max_v * 1.18, max_v * 1.18)
    ax.grid(True, linestyle=':', alpha=0.55)
    ax.legend(loc='lower right', fontsize=7.6, ncol=2)

    # [1, 1] Sinal de controle w(t)
    ax = axes[1, 1]
    for k, t_start, t_end in boundaries:
        mk = tidm == k
        lbl, col = TRAJ_COLORS[k]
        ax.plot(tm[mk], wm[mk], color=col, lw=1.15, alpha=0.88, label=lbl)
        if k > 1:
            ax.axvline(t_start, color='gray', linestyle=':', lw=1.0, alpha=0.65)
    ax.axhline(max_w, color='crimson', linestyle='--', lw=1.3, label=f'Limite ±ω_máx (±{max_w:.2f} rad/s)')
    ax.axhline(-max_w, color='crimson', linestyle='--', lw=1.3)
    ax.axhline(0.0, color='black', lw=0.7, alpha=0.45)
    sat_w_pct = float(np.mean(np.abs(wm) >= max_w - 1e-3)) * 100.0
    ax.set_title(
        f'Sinal de Controle Angular ω(t) — Máx |ω| = {float(np.max(np.abs(wm))):.3f} rad/s | Saturação = {sat_w_pct:.2f}%',
        fontweight='bold', fontsize=11.0
    )
    ax.set_xlabel('Tempo de Rastreamento [s]')
    ax.set_ylabel('Velocidade Angular ω(t) [rad/s]')
    ax.set_ylim(-max_w * 1.18, max_w * 1.18)
    ax.grid(True, linestyle=':', alpha=0.55)
    ax.legend(loc='lower right', fontsize=7.6, ncol=2)

    plt.tight_layout()
    plt.savefig(out_png, dpi=200, bbox_inches='tight')
    plt.close(fig)
    try:
        shutil.copy(out_png, artifact_png)
    except Exception:
        pass
    print(f'[OK] Painel de posições e sinais de controle das 5 trajetórias salvo em: {out_png}', flush=True)


class OffTrajLogger(Node):
    def __init__(self, control_point_d: float = 0.15):
        super().__init__('parte1_jean_off_traj_logger')
        self.d = control_point_d
        self.t = []
        self.x = []
        self.y = []
        self.yaw = []
        self.xd = []
        self.yd = []
        self.xr = []
        self.yr = []
        self.err_d = []
        self.err_center = []
        self.cmd_v = []
        self.cmd_w = []

        self.start_sim = None
        self.cur_xr = 3.0
        self.cur_yr = 0.0
        self.cur_v = 0.0
        self.cur_w = 0.0
        self.started = False
        self.finished = False
        self.contact_count = 0

        self.create_subscription(PoseStamped, '/parte1_jean/robot_pose', self.on_pose, 10)
        self.create_subscription(String, '/parte1_jean/status', self.on_status, 10)
        self.create_subscription(Twist, '/cmd_vel', self.on_cmd, 10)
        self.create_subscription(Contacts, '/rm_bot/contacts', self.on_contacts, 10)

    def on_status(self, msg: String):
        data = msg.data.strip()
        if data == 'CONCLUIDO':
            self.finished = True
            return
        parts = data.split('|')
        if len(parts) >= 4 and parts[0] == 'TRAJ':
            self.started = True
            self.cur_xr = float(parts[2])
            self.cur_yr = float(parts[3])

    def on_cmd(self, msg: Twist):
        self.cur_v = float(msg.linear.x)
        self.cur_w = float(msg.angular.z)

    def on_contacts(self, msg: Contacts):
        for c in msg.contacts:
            n1 = c.collision1.name.lower()
            n2 = c.collision2.name.lower()
            if 'ground' in n1 or 'ground' in n2 or 'plane' in n1 or 'plane' in n2:
                continue
            if 'rm_bot' in n1 or 'rm_bot' in n2:
                self.contact_count += 1

    def on_pose(self, msg: PoseStamped):
        if not self.started or self.finished:
            return
        sec = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if sec <= 0.0:
            return
        if self.start_sim is None:
            self.start_sim = sec
        sim_t = sec - self.start_sim

        px = msg.pose.position.x
        py = msg.pose.position.y
        q = msg.pose.orientation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))

        px_d = px + self.d * math.cos(yaw)
        py_d = py + self.d * math.sin(yaw)

        self.t.append(sim_t)
        self.x.append(px)
        self.y.append(py)
        self.yaw.append(yaw)
        self.xd.append(px_d)
        self.yd.append(py_d)
        self.xr.append(self.cur_xr)
        self.yr.append(self.cur_yr)
        self.err_d.append(math.hypot(self.cur_xr - px_d, self.cur_yr - py_d))
        self.err_center.append(math.hypot(self.cur_xr - px, self.cur_yr - py))
        self.cmd_v.append(self.cur_v)
        self.cmd_w.append(self.cur_w)


def compute_off_traj_metrics(logger: OffTrajLogger, max_v: float = 0.55, max_w: float = 2.40) -> dict:
    t = np.array(logger.t)
    err_d = np.array(logger.err_d)
    err_c = np.array(logger.err_center)
    v = np.array(logger.cmd_v)
    w = np.array(logger.cmd_w)

    # Tempo de acomodação: primeiro instante a partir do qual erro permanece <= 5 cm
    settling_5cm_s = None
    for i in range(len(err_d)):
        if np.all(err_d[i:] <= 0.05):
            settling_5cm_s = float(t[i])
            break
    if settling_5cm_s is None:
        below = np.where(err_d <= 0.05)[0]
        settling_5cm_s = float(t[below[0]]) if len(below) > 0 else float(t[-1])

    ss_start = max(settling_5cm_s + 2.0, 15.0)
    ss_mask = t >= ss_start

    sat_mask = (np.abs(v) >= max_v - 1e-3) | (np.abs(w) >= max_w - 1e-3)
    sat_end_s = float(t[np.where(sat_mask)[0][-1]]) if np.any(sat_mask) else 0.0

    return {
        'experiment': 'Condição Inicial Fora da Trajetória de Referência',
        'trajectory': 'Traj. 3: Harmônica (A cos t, A sen 3t) com mudança de curvatura',
        'amplitude_m': 3.0,
        'control_point_d_m': logger.d,
        'initial_center_xy_m': [round(float(logger.x[0]), 4), round(float(logger.y[0]), 4)],
        'initial_pd_xy_m': [round(float(logger.xd[0]), 4), round(float(logger.yd[0]), 4)],
        'initial_ref_xy_m': [round(float(logger.xr[0]), 4), round(float(logger.yr[0]), 4)],
        'initial_error_pd_m': round(float(err_d[0]), 4),
        'settling_time_5cm_s': round(settling_5cm_s, 2),
        'saturation_duration_approx_s': round(sat_end_s, 2),
        'saturation_fraction_pct': round(float(np.mean(sat_mask)) * 100.0, 2),
        'full_run': {
            'duration_s': round(float(t[-1]), 2),
            'rmse_pd_m': round(float(np.sqrt(np.mean(err_d ** 2))), 4),
            'max_err_pd_m': round(float(np.max(err_d)), 4),
            'mean_err_pd_m': round(float(np.mean(err_d)), 4),
        },
        'steady_state': {
            'start_s': round(ss_start, 2),
            'rmse_pd_mm': round(float(np.sqrt(np.mean(err_d[ss_mask] ** 2))) * 1000.0, 2) if np.any(ss_mask) else 0.0,
            'max_err_pd_mm': round(float(np.max(err_d[ss_mask])) * 1000.0, 2) if np.any(ss_mask) else 0.0,
            'mean_err_pd_mm': round(float(np.mean(err_d[ss_mask])) * 1000.0, 2) if np.any(ss_mask) else 0.0,
            'rmse_center_mm': round(float(np.sqrt(np.mean(err_c[ss_mask] ** 2))) * 1000.0, 2) if np.any(ss_mask) else 0.0,
        },
        'control_peaks': {
            'max_abs_v_mps': round(float(np.max(np.abs(v))), 4),
            'max_abs_w_radps': round(float(np.max(np.abs(w))), 4),
        },
        'collisions': int(logger.contact_count),
    }


def generate_off_traj_plot(logger: OffTrajLogger, metrics: dict, out_png: str, artifact_png: str, max_v: float = 0.55, max_w: float = 2.40):
    t = np.array(logger.t)
    xd = np.array(logger.xd)
    yd = np.array(logger.yd)
    xr = np.array(logger.xr)
    yr = np.array(logger.yr)
    err_d = np.array(logger.err_d)
    v = np.array(logger.cmd_v)
    w = np.array(logger.cmd_w)

    ts = metrics['settling_time_5cm_s']
    ss = metrics['steady_state']
    fr = metrics['full_run']

    tau = np.linspace(0.0, 2.0 * math.pi, 1000)
    ref_x = 3.0 * np.cos(1.0 * tau)
    ref_y = 3.0 * np.sin(3.0 * tau)

    fig, axes = plt.subplots(2, 3, figsize=(20.5, 11.8))
    fig.suptitle(
        f'rm_parte1_jean — Ensaio com Condição Inicial Fora da Trajetória (d = {logger.d:.2f} m, k_x = k_y = 2,0)\n'
        f'Trajetória Harmônica (3 cos t, 3 sen 3t) | Erro Inicial = {metrics["initial_error_pd_m"]:.2f} m | '
        f'Acomodação (≤ 5 cm) em t_s = {ts:.1f} s | RMSE Regime = {ss["rmse_pd_mm"]:.1f} mm | Colisões = {metrics["collisions"]}',
        fontsize=13.5, fontweight='bold'
    )

    # [0, 0] Plano XY: transiente + regime permanente
    ax = axes[0, 0]
    ax.plot([-4.9, 4.9, 4.9, -4.9, -4.9], [-4.9, -4.9, 4.9, 4.9, -4.9], 'k-', lw=2.0, label='Arena 10×10 m')
    ax.plot(ref_x, ref_y, 'k--', lw=1.4, alpha=0.70, label='Referência Ideal')
    m_tr = t <= ts
    m_ss = t >= ts
    ax.plot(xd[m_tr], yd[m_tr], color='#ff7f0e', lw=2.6, label=f'Transiente (0 → {ts:.1f} s)')
    ax.plot(xd[m_ss], yd[m_ss], color='#d62728', lw=2.0, label=f'Regime Permanente (RMSE={ss["rmse_pd_mm"]:.1f} mm)')
    ax.scatter([xd[0]], [yd[0]], c='dodgerblue', edgecolors='black', s=95, marker='s', zorder=9, label=f'P_d(0) = ({xd[0]:.2f}, {yd[0]:.2f})')
    ax.scatter([xr[0]], [yr[0]], c='gold', edgecolors='black', s=105, marker='*', zorder=10, label=f'Ref(0) = ({xr[0]:.2f}, {yr[0]:.2f})')
    ax.set_title('Trajetória no Plano XY (Ponto Controlado P_d)', fontweight='bold', fontsize=10.8)
    ax.set_xlim(-5.2, 5.2)
    ax.set_ylim(-5.2, 5.2)
    ax.set_aspect('equal')
    ax.grid(True, linestyle=':', alpha=0.55)
    ax.legend(loc='lower right', fontsize=7.6)
    ax.set_xlabel('X [m]')
    ax.set_ylabel('Y [m]')

    # [0, 1] Posições x_d(t) e y_d(t) vs referência
    ax = axes[0, 1]
    ax.plot(t, xr, 'k--', lw=1.5, alpha=0.8, label='x_r(t)')
    ax.plot(t, xd, color='#1f77b4', lw=1.8, label='x_d(t)')
    ax.plot(t, yr, color='#555555', linestyle=':', lw=1.6, alpha=0.85, label='y_r(t)')
    ax.plot(t, yd, color='#d62728', lw=1.8, label='y_d(t)')
    ax.axvline(ts, color='#ff7f0e', linestyle='--', lw=1.3, label=f't_s = {ts:.1f} s')
    ax.set_title('Evolução Temporal das Posições x_d(t), y_d(t) vs Referência', fontweight='bold', fontsize=10.8)
    ax.set_xlabel('Tempo Simulado [s]')
    ax.set_ylabel('Posição [m]')
    ax.grid(True, linestyle=':', alpha=0.55)
    ax.legend(loc='upper right', fontsize=8.0, ncol=2)

    # [0, 2] Erro ‖P_r − P_d‖ ao longo do tempo (escala log + zoom linear no título)
    ax = axes[0, 2]
    ax.semilogy(t, np.maximum(err_d, 1e-4), color='#d62728', lw=1.8, label='Erro ‖P_r − P_d‖ [m]')
    ax.axhline(0.05, color='forestgreen', linestyle='--', lw=1.3, label='Faixa de Acomodação (5 cm)')
    ax.axvline(ts, color='#ff7f0e', linestyle='--', lw=1.3, label=f't_s = {ts:.1f} s')
    ax.set_title(
        f'Convergência do Erro (Escala Log)\n'
        f'Total: RMSE={fr["rmse_pd_m"]:.3f} m | Regime: RMSE={ss["rmse_pd_mm"]:.1f} mm, Máx={ss["max_err_pd_mm"]:.1f} mm',
        fontweight='bold', fontsize=10.2
    )
    ax.set_xlabel('Tempo Simulado [s]')
    ax.set_ylabel('Erro ‖P_r − P_d‖ [m] (log)')
    ax.set_ylim(5e-4, 5.0)
    ax.grid(True, which='both', linestyle=':', alpha=0.55)
    ax.legend(loc='upper right', fontsize=8.0)

    # [1, 0] Zoom no transiente inicial (0 a 25 s) — Erro linear e componentes e_x, e_y
    ax = axes[1, 0]
    zm = t <= min(25.0, float(t[-1]))
    ax.plot(t[zm], xr[zm] - xd[zm], color='#1f77b4', lw=1.7, label='e_x(t) = x_r − x_d [m]')
    ax.plot(t[zm], yr[zm] - yd[zm], color='#2ca02c', lw=1.7, label='e_y(t) = y_r − y_d [m]')
    ax.plot(t[zm], err_d[zm], color='#d62728', lw=2.0, label='‖e(t)‖ [m]')
    ax.axvline(ts, color='#ff7f0e', linestyle='--', lw=1.3, label=f't_s = {ts:.1f} s')
    ax.axhline(0.0, color='black', lw=0.8, alpha=0.5)
    ax.set_title('Zoom do Transiente Inicial (0–25 s): Saturação → Decaimento Exponencial', fontweight='bold', fontsize=10.5)
    ax.set_xlabel('Tempo Simulado [s]')
    ax.set_ylabel('Erro de Posição [m]')
    ax.grid(True, linestyle=':', alpha=0.55)
    ax.legend(loc='upper right', fontsize=8.0)

    # [1, 1] Sinal de controle v(t)
    ax = axes[1, 1]
    ax.plot(t, v, color='#0055cc', lw=1.6, label='Velocidade linear v(t)')
    ax.axhline(max_v, color='crimson', linestyle='--', lw=1.3, label=f'±v_máx (±{max_v:.2f} m/s)')
    ax.axhline(-max_v, color='crimson', linestyle='--', lw=1.3)
    ax.axvline(ts, color='#ff7f0e', linestyle='--', lw=1.2, alpha=0.85, label=f't_s = {ts:.1f} s')
    ax.set_title('Sinal de Controle Linear v(t) [m/s] — Saturação no Transiente Inicial', fontweight='bold', fontsize=10.5)
    ax.set_xlabel('Tempo Simulado [s]')
    ax.set_ylabel('v(t) [m/s]')
    ax.set_ylim(-max_v * 1.18, max_v * 1.18)
    ax.grid(True, linestyle=':', alpha=0.55)
    ax.legend(loc='lower right', fontsize=8.0)

    # [1, 2] Sinal de controle w(t)
    ax = axes[1, 2]
    ax.plot(t, w, color='#9467bd', lw=1.5, label='Velocidade angular ω(t)')
    ax.axhline(max_w, color='crimson', linestyle='--', lw=1.3, label=f'±ω_máx (±{max_w:.2f} rad/s)')
    ax.axhline(-max_w, color='crimson', linestyle='--', lw=1.3)
    ax.axvline(ts, color='#ff7f0e', linestyle='--', lw=1.2, alpha=0.85, label=f't_s = {ts:.1f} s')
    ax.set_title('Sinal de Controle Angular ω(t) [rad/s]', fontweight='bold', fontsize=10.5)
    ax.set_xlabel('Tempo Simulado [s]')
    ax.set_ylabel('ω(t) [rad/s]')
    ax.set_ylim(-max_w * 1.18, max_w * 1.18)
    ax.grid(True, linestyle=':', alpha=0.55)
    ax.legend(loc='lower right', fontsize=8.0)

    plt.tight_layout()
    plt.savefig(out_png, dpi=200, bbox_inches='tight')
    plt.close(fig)
    try:
        shutil.copy(out_png, artifact_png)
    except Exception:
        pass
    print(f'[OK] Painel do ensaio fora da trajetória salvo em: {out_png}', flush=True)


def generate_off_traj_video(logger: OffTrajLogger, out_mp4: str, artifact_mp4: str, num_frames: int = 360, fps: int = 30):
    t = np.array(logger.t)
    if len(t) == 0:
        return
    x, y = np.array(logger.x), np.array(logger.y)
    xd, yd = np.array(logger.xd), np.array(logger.yd)
    xr, yr = np.array(logger.xr), np.array(logger.yr)
    err_m = np.array(logger.err_d)
    v = np.array(logger.cmd_v)
    w = np.array(logger.cmd_w)

    tau = np.linspace(0.0, 2.0 * math.pi, 900)
    ref_x = 3.0 * np.cos(1.0 * tau)
    ref_y = 3.0 * np.sin(3.0 * tau)

    fig = plt.figure(figsize=(13.2, 7.2), dpi=100)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.15, 1.0])
    ax_map = fig.add_subplot(gs[:, 0])
    ax_err = fig.add_subplot(gs[0, 1])
    ax_ctrl = fig.add_subplot(gs[1, 1])

    fig.suptitle(
        f'rm_parte1_jean — Condição Inicial Fora da Trajetória (d = {logger.d:.2f} m | Erro Inicial = {err_m[0]:.2f} m)',
        fontsize=12.6, fontweight='bold'
    )

    ax_map.plot([-4.9, 4.9, 4.9, -4.9, -4.9], [-4.9, -4.9, 4.9, 4.9, -4.9], 'k-', lw=2.3)
    ax_map.plot(ref_x, ref_y, 'k--', lw=1.4, alpha=0.65, label='Referência (3 cos t, 3 sen 3t)')
    line_trail, = ax_map.plot([], [], '-', color='#d62728', lw=2.2, label='Rastro de P_d')
    dot_ref, = ax_map.plot([], [], 'o', color='gold', markeredgecolor='black', markersize=8, zorder=10, label='Referência P_r(t)')
    dot_rob, = ax_map.plot([], [], 'o', color='#222222', markeredgecolor='white', markersize=8, zorder=11, label='Centro (x, y)')
    dot_pd, = ax_map.plot([], [], 'o', color='crimson', markeredgecolor='black', markersize=7, zorder=12, label='Ponto P_d')
    dir_rob, = ax_map.plot([], [], '-', color='crimson', lw=2.2, zorder=11)
    hud = ax_map.text(
        -4.7, 4.05, '', fontsize=8.4, fontweight='bold',
        bbox=dict(boxstyle='round,pad=0.3', facecolor='lightyellow', alpha=0.92), zorder=15
    )
    ax_map.set_xlim(-5.2, 5.2)
    ax_map.set_ylim(-5.2, 5.2)
    ax_map.set_aspect('equal')
    ax_map.grid(True, linestyle=':', alpha=0.5)
    ax_map.legend(loc='lower right', fontsize=7.6)
    ax_map.set_xlabel('X [m]')
    ax_map.set_ylabel('Y [m]')

    ax_err.set_title('Erro ‖P_r − P_d‖ [m]', fontweight='bold', fontsize=10.0)
    ax_err.plot(t, err_m, color='lightgray', lw=0.8)
    line_err, = ax_err.plot([], [], color='crimson', lw=1.7)
    ax_err.set_xlim(0.0, float(t[-1]))
    ax_err.set_ylim(0.0, float(np.max(err_m)) * 1.08)
    ax_err.grid(True, linestyle=':', alpha=0.55)
    ax_err.set_ylabel('Erro [m]')

    ax_ctrl.set_title('Sinais de Controle v(t) [m/s] e ω(t) [rad/s]', fontweight='bold', fontsize=10.0)
    ax_ctrl.axhline(0.55, color='#0055cc', linestyle=':', lw=1.0, alpha=0.6)
    ax_ctrl.axhline(2.40, color='#9467bd', linestyle=':', lw=1.0, alpha=0.6)
    ax_ctrl.axhline(-2.40, color='#9467bd', linestyle=':', lw=1.0, alpha=0.6)
    line_v, = ax_ctrl.plot([], [], color='#0055cc', lw=1.5, label='v(t) [m/s]')
    line_w, = ax_ctrl.plot([], [], color='#9467bd', lw=1.3, label='ω(t) [rad/s]')
    ax_ctrl.set_xlim(0.0, float(t[-1]))
    ax_ctrl.set_ylim(-2.65, 2.65)
    ax_ctrl.grid(True, linestyle=':', alpha=0.55)
    ax_ctrl.legend(loc='upper right', fontsize=8.0)
    ax_ctrl.set_xlabel('Tempo Simulado [s]')

    plt.tight_layout()
    fig.canvas.draw()
    w_px, h_px = fig.canvas.get_width_height()

    ffmpeg_cmd = [
        'ffmpeg', '-y', '-f', 'rawvideo', '-vcodec', 'rawvideo', '-pix_fmt', 'rgba',
        '-s', f'{w_px}x{h_px}', '-r', str(fps), '-i', '-',
        '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-preset', 'fast', '-crf', '22', out_mp4,
    ]
    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    # Mais quadros no transiente inicial (primeiros 25 s) para visualização detalhada
    tr_idx = np.where(t <= 25.0)[0]
    ss_idx = np.where(t > 25.0)[0]
    if len(tr_idx) > 10 and len(ss_idx) > 10:
        n_tr = int(num_frames * 0.35)
        n_ss = num_frames - n_tr
        indices = np.concatenate([
            np.linspace(tr_idx[0], tr_idx[-1], n_tr, dtype=int),
            np.linspace(ss_idx[0], ss_idx[-1], n_ss, dtype=int),
        ])
    else:
        indices = np.linspace(0, len(t) - 1, num_frames, dtype=int)

    for idx in indices:
        line_trail.set_data(xd[:idx + 1], yd[:idx + 1])
        dot_ref.set_data([xr[idx]], [yr[idx]])
        dot_rob.set_data([x[idx]], [y[idx]])
        dot_pd.set_data([xd[idx]], [yd[idx]])
        dir_rob.set_data([x[idx], xd[idx]], [y[idx], yd[idx]])
        line_err.set_data(t[:idx + 1], err_m[:idx + 1])
        line_v.set_data(t[:idx + 1], v[:idx + 1])
        line_w.set_data(t[:idx + 1], w[:idx + 1])
        hud.set_text(
            f't_sim = {t[idx]:5.1f} s | Erro P_d = {err_m[idx]*100:6.2f} cm\n'
            f'v = {v[idx]:+.2f} m/s | ω = {w[idx]:+.2f} rad/s | Colisões = {logger.contact_count}'
        )
        fig.canvas.draw()
        proc.stdin.write(fig.canvas.buffer_rgba().tobytes())

    proc.stdin.close()
    proc.wait(timeout=30)
    plt.close(fig)
    try:
        shutil.copy(out_mp4, artifact_mp4)
    except Exception:
        pass
    print(f'[OK] Vídeo MP4 do ensaio fora da trajetória salvo em: {out_mp4}', flush=True)


def main():
    parser = argparse.ArgumentParser(description='Complementos da Parte I (rm_parte1_jean)')
    parser.add_argument('--only-controls-plot', action='store_true', default=False)
    parser.add_argument('--traj-id', type=int, default=3, help='Trajetória para ensaio fora da curva (padrão: 3 - Harmônica 1:3)')
    parser.add_argument('--d', type=float, default=0.15)
    parser.add_argument('--kx', type=float, default=2.0)
    parser.add_argument('--ky', type=float, default=2.0)
    args = parser.parse_args()

    # 1) Gera imediatamente o painel complementar v(t), w(t), x_d(t), y_d(t) das 5 curvas já gravadas
    if os.path.exists(f'{WORKSPACE_DIR}/telemetry_parte1_jean.npz'):
        generate_5traj_controls_positions_plot()
    if args.only_controls_plot:
        return

    # 2) Executa no Gazebo o ensaio dedicado com condição inicial fora da trajetória
    record_dir = f'{WORKSPACE_DIR}/gz_log_parte1_jean_fora_trajetoria'
    os.makedirs(record_dir, exist_ok=True)

    print("\n" + "=" * 90)
    print("🚀 INICIANDO ENSAIO FORA DA TRAJETÓRIA DE REFERÊNCIA — rm_parte1_jean")
    print(f"   Trajetória {args.traj_id} (Harmônica 3 cos t, 3 sen 3t) | d = {args.d:.2f} m | kx = ky = {args.kx:.1f}")
    print("   Condição inicial: robô na origem (0, 0, 0°) vs referência em (3,0, 0,0) => erro inicial = 2,85 m")
    print("=" * 90 + "\n", flush=True)

    for pat in ['[g]z sim', '[r]os2', '[r]m_parte1', '[r]m_parte2', '[p]arameter_bridge', '[r]obot_state_publisher']:
        subprocess.run(['pkill', '-9', '-f', pat], stderr=subprocess.DEVNULL)
    time.sleep(1.0)

    env = os.environ.copy()
    env['GTK_PATH'] = ''
    env['GTK_MODULES'] = ''

    base_sdf = f'{WORKSPACE_DIR}/src/rm_parte1_jean/worlds/arena_10x10.sdf'
    fast_dir = f'{ARTIFACT_DIR}/scratch'
    os.makedirs(fast_dir, exist_ok=True)
    fast_sdf = os.path.join(fast_dir, 'arena_10x10_jean_off_fast.sdf')
    with open(base_sdf, 'r', encoding='utf-8') as f_in:
        sdf_txt = (
            f_in.read()
            .replace('<real_time_factor>1.0</real_time_factor>', '<real_time_factor>3.0</real_time_factor>')
        )
    with open(fast_sdf, 'w', encoding='utf-8') as f_out:
        f_out.write(sdf_txt)

    cmd = [
        'bash', '-c',
        'source /opt/ros/jazzy/setup.bash && '
        f'source {WORKSPACE_DIR}/setup_env.sh && '
        f'ros2 launch rm_parte1_jean parte1_jean.launch.py world:={fast_sdf} '
        f'headless:=true rviz:=false '
        f'trajectory_id:={args.traj_id} loop_sequence:=false skip_go_to_start:=true '
        f'control_point_d:={args.d} kx:={args.kx} ky:={args.ky} '
        f'record:=true record_path:={record_dir}'
    ]

    rclpy.init()
    logger = OffTrajLogger(control_point_d=args.d)
    p_sim = subprocess.Popen(cmd, env=env, preexec_fn=os.setsid)

    try:
        start_w = time.monotonic()
        last_print = -10.0

        while rclpy.ok() and p_sim.poll() is None:
            rclpy.spin_once(logger, timeout_sec=0.01)
            sim_t = logger.t[-1] if logger.t else 0.0
            if logger.t and (sim_t - last_print >= 20.0 or (sim_t <= 15.0 and sim_t - last_print >= 5.0)):
                last_print = sim_t
                print(
                    f"[Fora Traj.] t_sim = {sim_t:6.1f}s | Erro P_d = {logger.err_d[-1]*100:6.2f} cm | "
                    f"v = {logger.cmd_v[-1]:+.2f} m/s | ω = {logger.cmd_w[-1]:+.2f} rad/s | Colisões = {logger.contact_count}",
                    flush=True,
                )
            if logger.finished or sim_t >= 200.0 or (time.monotonic() - start_w) > 600.0:
                print(f"\n✅ Ensaio fora da trajetória concluído em t_sim = {sim_t:.1f}s!", flush=True)
                break
    finally:
        if p_sim.poll() is None:
            try:
                os.killpg(os.getpgid(p_sim.pid), signal.SIGTERM)
                time.sleep(1.5)
                if p_sim.poll() is None:
                    os.killpg(os.getpgid(p_sim.pid), signal.SIGKILL)
            except Exception:
                pass
        for pat in ['[g]z sim', '[r]m_parte1', '[p]arameter_bridge', '[r]obot_state_publisher']:
            subprocess.run(['pkill', '-9', '-f', pat], stderr=subprocess.DEVNULL)
        if rclpy.ok():
            rclpy.shutdown()

    if not logger.t:
        print('[!] Nenhuma amostra registrada.', flush=True)
        return

    metrics = compute_off_traj_metrics(logger)
    json_ws = f'{WORKSPACE_DIR}/parte1_jean_fora_trajetoria_metrics.json'
    with open(json_ws, 'w', encoding='utf-8') as jf:
        json.dump(metrics, jf, indent=2, ensure_ascii=False)
    try:
        shutil.copy(json_ws, f'{ARTIFACT_DIR}/parte1_jean_fora_trajetoria_metrics.json')
    except Exception:
        pass
    print(json.dumps(metrics, indent=2, ensure_ascii=False), flush=True)

    npz_path = f'{WORKSPACE_DIR}/telemetry_parte1_jean_fora_trajetoria.npz'
    np.savez_compressed(
        npz_path,
        time=np.array(logger.t),
        x=np.array(logger.x),
        y=np.array(logger.y),
        yaw=np.array(logger.yaw),
        xd=np.array(logger.xd),
        yd=np.array(logger.yd),
        xr=np.array(logger.xr),
        yr=np.array(logger.yr),
        err_d=np.array(logger.err_d),
        err_center=np.array(logger.err_center),
        cmd_v=np.array(logger.cmd_v),
        cmd_w=np.array(logger.cmd_w),
        contact_count=np.array([logger.contact_count]),
        control_point_d=np.array([logger.d]),
    )
    print(f'[OK] Telemetria salva em: {npz_path}', flush=True)

    generate_off_traj_plot(
        logger, metrics,
        f'{WORKSPACE_DIR}/parte1_jean_fora_trajetoria.png',
        f'{ARTIFACT_DIR}/parte1_jean_fora_trajetoria.png',
    )
    generate_off_traj_video(
        logger,
        f'{WORKSPACE_DIR}/simulacao_parte1_jean_fora_trajetoria.mp4',
        f'{ARTIFACT_DIR}/simulacao_parte1_jean_fora_trajetoria.mp4',
    )

    tlog_path = f'{record_dir}/state.tlog'
    export_gazebo_playback_log(
        db_path=tlog_path,
        t=logger.t,
        x=logger.x,
        y=logger.y,
        yaw=logger.yaw,
        step_stride=2,
    )
    try:
        import gz.msgs10.stringmsg_pb2 as smsg_pb2
        conn = sqlite3.connect(tlog_path, isolation_level=None)
        row = conn.execute('SELECT id, message FROM messages WHERE topic_id=1').fetchone()
        if row:
            sm = smsg_pb2.StringMsg()
            sm.ParseFromString(row[1])
            sm.data = (
                sm.data
                .replace('<real_time_factor>3</real_time_factor>', '<real_time_factor>1.0</real_time_factor>')
                .replace('<real_time_factor>3.0</real_time_factor>', '<real_time_factor>1.0</real_time_factor>')
            )
            conn.execute('UPDATE messages SET message=? WHERE id=?', (sm.SerializeToString(), row[0]))
        conn.execute('VACUUM')
        conn.close()
    except Exception:
        pass
    print(f'[OK] Playback 3D Gazebo pronto em: {tlog_path}', flush=True)


if __name__ == '__main__':
    main()
