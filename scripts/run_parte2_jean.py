#!/usr/bin/env python3
"""
Orquestrador, Comparador dos 10 Pontos e Gravador de rm_parte2_jean:
- Idêntico ao experimento de rm_parte2_simp (SLAM automático com LiDAR <= 2,0m +
  retorno à origem + 10 pontos comparando A* vs Wavefront), usando exclusivamente o
  Controlador por Linearização por Realimentação de Ponto Deslocado à distância d = 0,15m:
    [v, w]^T = M(theta)^-1 * [vx_ff + kp*(x_ref_d - x_d), vy_ff + kp*(y_ref_d - y_d)]^T
- Exporta automaticamente:
    * 2 Painéis Gráficos PNG de Alta Resolução:
        - /home/victorya/robotica_wsV13/parte2_jean_10pontos_trajetorias.png
        - /home/victorya/robotica_wsV13/parte2_jean_10pontos_metricas.png
    * 1 Vídeo MP4 Completo:
        - /home/victorya/robotica_wsV13/simulacao_parte2_jean.mp4
    * 1 Playback 3D Gazebo:
        - /home/victorya/robotica_wsV13/gz_log_parte2_jean/state.tlog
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
from matplotlib.colors import ListedColormap, BoundaryNorm
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon
import numpy as np

os.environ.setdefault('ROS_DOMAIN_ID', '88')
os.environ.pop('ROS_LOCALHOST_ONLY', None)
os.environ.setdefault('ROS_AUTOMATIC_DISCOVERY_RANGE', 'LOCALHOST')
os.environ.setdefault('GZ_IP', '127.0.0.1')
os.environ.setdefault('IGN_IP', '127.0.0.1')

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import OccupancyGrid
from ros_gz_interfaces.msg import Contacts
from std_msgs.msg import String

from recording_utils import export_gazebo_playback_log


WORKSPACE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARTIFACT_DIR = os.path.join(WORKSPACE_DIR, 'resultados', 'gerados')
os.makedirs(ARTIFACT_DIR, exist_ok=True)

SLAM_CMAP = ListedColormap(['#dfe3e8', '#ffffff', '#ffb499', '#222629'])
SLAM_NORM = BoundaryNorm([-2.0, -0.5, 30.0, 85.0, 110.0], SLAM_CMAP.N)


def rotated_rect_corners(cx: float, cy: float, sx: float, sy: float, yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    local = np.array([
        [-sx * 0.5, -sy * 0.5],
        [ sx * 0.5, -sy * 0.5],
        [ sx * 0.5,  sy * 0.5],
        [-sx * 0.5,  sy * 0.5],
    ])
    rot = np.array([[c, -s], [s, c]])
    return local @ rot.T + np.array([cx, cy])


def draw_varied_obstacles_outline(ax, alpha_fill: float = 0.20):
    kw = dict(edgecolor='#111111', lw=1.0, linestyle='-', alpha=alpha_fill, zorder=4)
    ax.add_patch(Circle((0.0, 3.0), 0.30, facecolor='#2e73c6', **kw))
    ax.add_patch(Polygon(rotated_rect_corners(-3.0, 0.0, 0.50, 0.50, 0.0), closed=True, facecolor='#e67326', **kw))
    ax.add_patch(Polygon(rotated_rect_corners(1.40, -2.20, 0.82, 0.22, 0.60), closed=True, facecolor='#d12e38', **kw))
    ax.add_patch(Polygon(rotated_rect_corners(-1.50, -1.80, 0.48, 0.48, math.pi / 4.0), closed=True, facecolor='#e0ad1f', **kw))
    ax.add_patch(Circle((1.80, 2.40), 0.35, facecolor='#9447c2', **kw))
    cyaw, syaw = math.cos(-0.35), math.sin(-0.35)
    c1x = -1.80 + 0.0 * cyaw - 0.16 * syaw
    c1y =  1.80 + 0.0 * syaw + 0.16 * cyaw
    c2x = -1.80 - 0.19 * cyaw + 0.03 * syaw
    c2y =  1.80 - 0.19 * syaw - 0.03 * cyaw
    ax.add_patch(Polygon(rotated_rect_corners(c1x, c1y, 0.56, 0.18, -0.35), closed=True, facecolor='#29a86b', **kw))
    ax.add_patch(Polygon(rotated_rect_corners(c2x, c2y, 0.18, 0.56, -0.35), closed=True, facecolor='#29a86b', **kw))


class Parte2JeanLogger(Node):
    def __init__(self, control_point_d: float = 0.15):
        super().__init__('parte2_jean_logger')
        self.d = control_point_d
        self.t = []
        self.x = []
        self.y = []
        self.yaw = []
        self.phase_code = []
        self.point_id = []
        self.xr = []
        self.yr = []
        self.err_plan = []
        self.min_lidar = []
        self.min_ultra = []
        self.cmd_v = []
        self.cmd_w = []

        self.map_snapshots = []
        self.map_extent = [-5.5, 5.5, -5.5, 5.5]
        self.point_metrics_history = []

        self.start_sim = None
        self.cur_phase_code = 0
        self.cur_point_id = 0
        self.cur_xr = 0.0
        self.cur_yr = 0.0
        self.cur_err_plan = 0.0
        self.cur_mode = 'SLAM_AUTO'
        self.cur_min_lidar = 2.0
        self.cur_min_ultra = 1.5
        self.cur_v = 0.0
        self.cur_w = 0.0
        self.finished = False
        self.contact_count = 0

        map_qos = QoSProfile(
            depth=5,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            reliability=ReliabilityPolicy.RELIABLE,
        )

        self.create_subscription(PoseStamped, '/parte2_jean/robot_pose', self.on_pose, 10)
        self.create_subscription(String, '/parte2_jean/status', self.on_status, 10)
        self.create_subscription(OccupancyGrid, '/parte2_jean/inflated_map', self.on_inflated_map, map_qos)
        self.create_subscription(String, '/parte2_jean/point_metrics', self.on_point_metrics, map_qos)
        self.create_subscription(Twist, '/cmd_vel', self.on_cmd, 10)
        self.create_subscription(Contacts, '/rm_bot/contacts', self.on_contacts, 10)

    def on_status(self, msg: String):
        data = msg.data.strip()
        parts = data.split('|')
        if len(parts) >= 8:
            tag = parts[0]
            if tag == 'CONCLUIDO':
                self.finished = True
                return
            if tag in ('SLAM', 'SLAM_ALIGN'):
                self.cur_phase_code = 0
            elif tag == 'WAIT_GOAL':
                self.cur_phase_code = 1
            elif tag == 'ASTAR':
                self.cur_phase_code = 2
            elif tag == 'RETURN':
                self.cur_phase_code = 3
            elif tag == 'WAVEFRONT':
                self.cur_phase_code = 4
            self.cur_point_id = int(parts[1])
            self.cur_xr = float(parts[2])
            self.cur_yr = float(parts[3])
            self.cur_err_plan = float(parts[4])
            self.cur_mode = parts[5]
            self.cur_min_lidar = float(parts[6])
            self.cur_min_ultra = float(parts[7])

    def on_inflated_map(self, msg: OccupancyGrid):
        w, h, res = msg.info.width, msg.info.height, msg.info.resolution
        ox, oy = msg.info.origin.position.x, msg.info.origin.position.y
        if w == 0 or h == 0:
            return
        self.map_extent = [ox, ox + w * res, oy, oy + h * res]
        grid = np.asarray(msg.data, dtype=np.int8).reshape((h, w)).copy()
        sim_t = self.t[-1] if self.t else 0.0
        self.map_snapshots.append((sim_t, grid))

    def on_point_metrics(self, msg: String):
        try:
            payload = json.loads(msg.data)
            if 'history' in payload:
                self.point_metrics_history = payload['history']
        except Exception:
            pass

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

        self.t.append(sim_t)
        self.x.append(px)
        self.y.append(py)
        self.yaw.append(yaw)
        self.phase_code.append(self.cur_phase_code)
        self.point_id.append(self.cur_point_id)
        self.xr.append(self.cur_xr)
        self.yr.append(self.cur_yr)
        self.err_plan.append(self.cur_err_plan)
        self.min_lidar.append(self.cur_min_lidar)
        self.min_ultra.append(self.cur_min_ultra)
        self.cmd_v.append(self.cur_v)
        self.cmd_w.append(self.cur_w)


def generate_10points_trajectories_plot(logger: Parte2JeanLogger, out_png: str, artifact_png: str):
    fig, axes = plt.subplots(3, 4, figsize=(23.5, 17.5))
    fig.suptitle(
        f'rm_parte2_jean — Linearização por Ponto Deslocado (d = {logger.d:.2f} m) | SLAM + 10 Pontos (A* vs Wavefront)\n'
        'Controlador: [v, ω]ᵀ = M(θ)⁻¹ [v_ff t̂ + k_p(P_ref − P_d)] | A* e Wavefront Gerados Simultaneamente',
        fontsize=14.0, fontweight='bold'
    )

    x = np.array(logger.x)
    y = np.array(logger.y)
    pcode = np.array(logger.phase_code)
    final_grid = logger.map_snapshots[-1][1] if logger.map_snapshots else np.zeros((220, 220), dtype=np.int8)
    extent = logger.map_extent
    history = logger.point_metrics_history

    ax0 = axes[0, 0]
    ax0.imshow(final_grid, cmap=SLAM_CMAP, norm=SLAM_NORM, origin='lower', extent=extent, zorder=1)
    draw_varied_obstacles_outline(ax0, alpha_fill=0.20)
    slam_mask = pcode == 0
    if np.any(slam_mask):
        ax0.plot(x[slam_mask], y[slam_mask], color='#0077b6', lw=1.8, alpha=0.90, zorder=6, label='Rota SLAM (LiDAR ≤ 2 m)')
    ax0.scatter([0.0], [0.0], c='lime', edgecolors='black', s=85, zorder=9, label='Início / Fim SLAM (0, 0)')
    occ_n = int(np.sum(final_grid == 100))
    inf_n = int(np.sum(final_grid >= 65))
    ax0.set_title(
        f'Etapa 1: SLAM Automático + Retorno a (0,0)\nOcupadas={occ_n} | Infladas={inf_n} | Colisões={logger.contact_count}',
        fontweight='bold', fontsize=9.8
    )
    ax0.set_xlim(-5.2, 5.2)
    ax0.set_ylim(-5.2, 5.2)
    ax0.set_aspect('equal')
    ax0.grid(True, linestyle=':', alpha=0.45, zorder=8)
    ax0.legend(loc='lower right', fontsize=7.2)
    ax0.set_xlabel('X [m]')
    ax0.set_ylabel('Y [m]')

    for idx_pt in range(10):
        flat_pos = idx_pt + 1
        r_i, c_i = divmod(flat_pos, 4)
        ax = axes[r_i, c_i]
        ax.imshow(final_grid, cmap=SLAM_CMAP, norm=SLAM_NORM, origin='lower', extent=extent, zorder=1)
        draw_varied_obstacles_outline(ax, alpha_fill=0.16)

        if idx_pt < len(history):
            item = history[idx_pt]
            sx, sy, _ = item['start_pose']
            gx, gy, gyaw = item['goal_pose']
            a_info = item['astar']
            w_info = item['wavefront']

            ax.plot(w_info['plan_x'], w_info['plan_y'], '--', color='#ff7f50', lw=1.7, alpha=0.85, zorder=5, label='Wavefront Planejado')
            ax.plot(a_info['plan_x'], a_info['plan_y'], '--', color='#4cc9f0', lw=1.7, alpha=0.85, zorder=5, label='A* Planejado')
            ax.plot(w_info['exec_x'], w_info['exec_y'], '-', color='#d90429', lw=2.2, alpha=0.92, zorder=6, label='Wavefront Executado')
            ax.plot(a_info['exec_x'], a_info['exec_y'], '-', color='#0055cc', lw=2.2, alpha=0.95, zorder=7, label='A* Executado')

            ax.scatter([sx], [sy], c='gold', edgecolors='black', s=65, marker='o', zorder=9, label=f'Início ({sx:.1f}, {sy:.1f})')
            ax.scatter([gx], [gy], c='#2b9348', edgecolors='black', s=95, marker='*', zorder=10, label=f'Meta ({gx:.1f}, {gy:.1f})')
            ax.arrow(gx, gy, 0.45 * math.cos(gyaw), 0.45 * math.sin(gyaw),
                     head_width=0.20, head_length=0.20, fc='#2b9348', ec='black', lw=1.2, zorder=11)

            ax.set_title(
                f"{item['label']}\n"
                f"A*: L={a_info['exec_length_m']:.2f}m ({a_info['expanded_cells']} cél, {a_info['exec_time_s']:.1f}s) | "
                f"WF: L={w_info['exec_length_m']:.2f}m ({w_info['expanded_cells']} cél, {w_info['exec_time_s']:.1f}s)",
                fontweight='bold', fontsize=9.1
            )
        else:
            ax.set_title(f'Ponto #{idx_pt + 1} (Não executado)', fontweight='bold', fontsize=9.5)

        ax.set_xlim(-5.2, 5.2)
        ax.set_ylim(-5.2, 5.2)
        ax.set_aspect('equal')
        ax.grid(True, linestyle=':', alpha=0.45, zorder=8)
        if idx_pt in (0, 9):
            ax.legend(loc='lower right', fontsize=6.6)
        ax.set_xlabel('X [m]')
        ax.set_ylabel('Y [m]')

    ax_all = axes[2, 3]
    ax_all.imshow(final_grid, cmap=SLAM_CMAP, norm=SLAM_NORM, origin='lower', extent=extent, zorder=1)
    draw_varied_obstacles_outline(ax_all, alpha_fill=0.20)
    for idx_pt, item in enumerate(history):
        gx, gy, _ = item['goal_pose']
        a_info = item['astar']
        w_info = item['wavefront']
        ax_all.plot(w_info['exec_x'], w_info['exec_y'], '-', color='#e63946', lw=1.5, alpha=0.75, zorder=5,
                    label='Wavefront (10 pontos)' if idx_pt == 0 else None)
        ax_all.plot(a_info['exec_x'], a_info['exec_y'], '-', color='#0055cc', lw=1.5, alpha=0.85, zorder=6,
                    label='A* (10 pontos)' if idx_pt == 0 else None)
        ax_all.scatter([gx], [gy], c='#2b9348', edgecolors='black', s=70, zorder=9)
        ax_all.text(gx + 0.14, gy + 0.14, f'P{idx_pt + 1}', fontsize=8.2, fontweight='bold', color='#111111', zorder=10)

    ax_all.set_title(
        f'Mapa Geral dos 10 Pontos Comparados\nTotal: {len(history)}/10 Pontos | Colisões = {logger.contact_count}',
        fontweight='bold', fontsize=9.8
    )
    ax_all.set_xlim(-5.2, 5.2)
    ax_all.set_ylim(-5.2, 5.2)
    ax_all.set_aspect('equal')
    ax_all.grid(True, linestyle=':', alpha=0.45, zorder=8)
    ax_all.legend(loc='lower right', fontsize=7.5)
    ax_all.set_xlabel('X [m]')
    ax_all.set_ylabel('Y [m]')

    plt.tight_layout()
    plt.savefig(out_png, dpi=200, bbox_inches='tight')
    plt.close(fig)
    try:
        shutil.copy(out_png, artifact_png)
    except Exception:
        pass


def generate_10points_metrics_plot(logger: Parte2JeanLogger, out_png: str, artifact_png: str):
    history = logger.point_metrics_history
    if not history:
        return

    n_pts = len(history)
    ks = np.arange(1, n_pts + 1)
    labels = [f'P{i}' for i in ks]

    exp_a = [h['astar']['expanded_cells'] for h in history]
    exp_w = [h['wavefront']['expanded_cells'] for h in history]
    ms_a = [h['astar']['plan_time_ms'] for h in history]
    ms_w = [h['wavefront']['plan_time_ms'] for h in history]

    len_a = [h['astar']['exec_length_m'] for h in history]
    len_w = [h['wavefront']['exec_length_m'] for h in history]
    plen_a = [h['astar']['planned_length_m'] for h in history]
    plen_w = [h['wavefront']['planned_length_m'] for h in history]

    time_a = [h['astar']['exec_time_s'] for h in history]
    time_w = [h['wavefront']['exec_time_s'] for h in history]

    rmse_a = [h['astar']['tracking_rmse_m'] * 100.0 for h in history]
    rmse_w = [h['wavefront']['tracking_rmse_m'] * 100.0 for h in history]
    clr_a = [h['astar']['plan_min_clearance_m'] for h in history]
    clr_w = [h['wavefront']['plan_min_clearance_m'] for h in history]

    fig, axes = plt.subplots(2, 2, figsize=(18.5, 12.2))
    fig.suptitle(
        f'Comparativo Quantitativo rm_parte2_jean (Linearização Ponto Deslocado d = {logger.d:.2f} m): A* vs Wavefront\n'
        f'Mapeamento Automático SLAM (LiDAR 2,0 m + Ultrassom) | Inflação C-Space R = 0,37 m | Colisões = {logger.contact_count}',
        fontsize=13.6, fontweight='bold'
    )

    width = 0.36

    ax1 = axes[0, 0]
    b1 = ax1.bar(ks - width / 2, exp_a, width, color='#0055cc', alpha=0.92,
                 label=f'A* (Soma = {sum(exp_a):,} cél. | {sum(ms_a):.1f} ms)')
    b2 = ax1.bar(ks + width / 2, exp_w, width, color='#e63946', alpha=0.90,
                 label=f'Wavefront (Soma = {sum(exp_w):,} cél. | {sum(ms_w):.1f} ms)')
    ax1.set_yscale('log')
    ax1.set_xticks(ks)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel('Células Expandidas (escala log)')
    ratio_exp = sum(exp_w) / max(1, sum(exp_a))
    ax1.set_title(
        f'1. Custo Computacional de Busca (A* expande {ratio_exp:.1f}x menos células que Wavefront)',
        fontweight='bold', fontsize=10.8
    )
    for bar, v in zip(b1, exp_a):
        ax1.text(bar.get_x() + bar.get_width() / 2, max(10, v * 1.12), f'{v}', ha='center', va='bottom', fontsize=7.5, color='#003d99', fontweight='bold')
    for bar, v in zip(b2, exp_w):
        ax1.text(bar.get_x() + bar.get_width() / 2, max(10, v * 1.12), f'{v}', ha='center', va='bottom', fontsize=7.5, color='#990000', fontweight='bold')
    ax1.set_ylim(20, max(exp_w) * 3.5)
    ax1.grid(True, which='both', linestyle=':', alpha=0.55)
    ax1.legend(loc='upper right', fontsize=8.8)

    ax2 = axes[0, 1]
    ax2.bar(ks - width / 2, len_a, width, color='#0055cc', alpha=0.92,
            label=f'A* Executado (Soma = {sum(len_a):.2f} m | Planejado = {sum(plen_a):.2f} m)')
    ax2.bar(ks + width / 2, len_w, width, color='#e63946', alpha=0.90,
            label=f'Wavefront Executado (Soma = {sum(len_w):.2f} m | Planejado = {sum(plen_w):.2f} m)')
    ax2.set_xticks(ks)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel('Distância Percorrida [m]')
    diff_pct = ((sum(len_w) - sum(len_a)) / max(1e-6, sum(len_a))) * 100.0
    ax2.set_title(
        f'2. Comprimento da Trajetória por Ponto (Wavefront é +{diff_pct:.1f}% mais longo pela métrica Manhattan)',
        fontweight='bold', fontsize=10.8
    )
    ax2.grid(True, linestyle=':', alpha=0.55)
    ax2.legend(loc='upper right', fontsize=8.8)

    ax3 = axes[1, 0]
    ax3.bar(ks - width / 2, time_a, width, color='#0077b6', alpha=0.92,
            label=f'A* Tempo de Navegação (Soma = {sum(time_a):.1f} s | Média = {np.mean(time_a):.1f} s)')
    ax3.bar(ks + width / 2, time_w, width, color='#f77f00', alpha=0.90,
            label=f'Wavefront Tempo de Navegação (Soma = {sum(time_w):.1f} s | Média = {np.mean(time_w):.1f} s)')
    ax3.set_xticks(ks)
    ax3.set_xticklabels(labels)
    ax3.set_ylabel('Tempo de Execução [s]')
    ax3.set_title('3. Tempo de Deslocamento Físico entre Início e Ponto de Interesse [s]', fontweight='bold', fontsize=10.8)
    ax3.grid(True, linestyle=':', alpha=0.55)
    ax3.legend(loc='upper right', fontsize=8.8)

    ax4 = axes[1, 1]
    ax4.plot(ks, rmse_a, '-o', color='#0055cc', lw=2.2, ms=7, label=f'A* RMSE Rastreamento (Média = {np.mean(rmse_a):.2f} cm)')
    ax4.plot(ks, rmse_w, '-s', color='#e63946', lw=2.2, ms=7, label=f'Wavefront RMSE Rastreamento (Média = {np.mean(rmse_w):.2f} cm)')
    ax4_twin = ax4.twinx()
    ax4_twin.plot(ks, clr_a, '--^', color='#2a9d8f', lw=1.8, ms=6, alpha=0.85, label=f'A* Folga Mín. Obstáculo (Média = {np.mean(clr_a):.2f} m)')
    ax4_twin.plot(ks, clr_w, '--d', color='#9b5de5', lw=1.8, ms=6, alpha=0.85, label=f'Wavefront Folga Mín. Obstáculo (Média = {np.mean(clr_w):.2f} m)')
    ax4_twin.axhline(0.37, color='#ff7f50', linestyle=':', lw=1.3, label='Raio Inflação C-Space (0,37 m)')
    ax4.set_xticks(ks)
    ax4.set_xticklabels(labels)
    ax4.set_ylabel('RMSE de Rastreamento [cm]', color='#111111')
    ax4_twin.set_ylabel('Folga Mínima aos Obstáculos [m]', color='#2a9d8f')
    ax4.set_title('4. Precisão de Seguimento (RMSE [cm]) e Folga Mínima de Segurança [m]', fontweight='bold', fontsize=10.8)
    ax4.grid(True, linestyle=':', alpha=0.55)
    h1, l1 = ax4.get_legend_handles_labels()
    h2, l2 = ax4_twin.get_legend_handles_labels()
    ax4.legend(h1 + h2, l1 + l2, loc='upper right', fontsize=8.0)

    plt.tight_layout()
    plt.savefig(out_png, dpi=200, bbox_inches='tight')
    plt.close(fig)
    try:
        shutil.copy(out_png, artifact_png)
    except Exception:
        pass


def generate_parte2_jean_video(
    logger: Parte2JeanLogger,
    out_mp4: str,
    artifact_mp4: str,
    num_frames: int = 600,
    fps: int = 30,
):
    t = np.array(logger.t)
    if len(t) == 0:
        return

    x = np.array(logger.x)
    y = np.array(logger.y)
    yaw = np.array(logger.yaw)
    pcode = np.array(logger.phase_code)
    pid = np.array(logger.point_id)
    e_plan = np.array(logger.err_plan)
    mlidar = np.array(logger.min_lidar)
    multra = np.array(logger.min_ultra)

    history_by_id = {item['point_id']: item for item in logger.point_metrics_history}
    snap_times = np.array([s[0] for s in logger.map_snapshots]) if logger.map_snapshots else np.array([0.0])
    init_grid = logger.map_snapshots[0][1] if logger.map_snapshots else np.full((220, 220), -1, dtype=np.int8)

    fig = plt.figure(figsize=(13.2, 7.2), dpi=100)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1.0])
    ax_map = fig.add_subplot(gs[0, 0])
    ax_tel = fig.add_subplot(gs[0, 1])

    fig.suptitle(
        f'rm_parte2_jean (Linearização Ponto Deslocado d = {logger.d:.2f} m): SLAM -> 10 Pontos (A* vs Wavefront)',
        fontsize=12.0, fontweight='bold'
    )

    img_map = ax_map.imshow(
        init_grid, cmap=SLAM_CMAP, norm=SLAM_NORM,
        origin='lower', extent=logger.map_extent, zorder=1
    )
    draw_varied_obstacles_outline(ax_map, alpha_fill=0.16)

    lidar_circle = Circle(
        (0.0, 0.0), 2.0, facecolor='#00bfff', edgecolor='#0077be',
        linestyle='--', lw=1.3, alpha=0.15, zorder=4, label='Alcance LiDAR (2,0 m)'
    )
    ax_map.add_patch(lidar_circle)

    line_plan_a, = ax_map.plot([], [], '--', color='#0055cc', lw=2.2, alpha=0.90, zorder=5, label='Planejado A* (Simultâneo)')
    line_plan_w, = ax_map.plot([], [], '--', color='#e63946', lw=2.2, alpha=0.90, zorder=5, label='Planejado Wavefront (Simultâneo)')
    line_trail, = ax_map.plot([], [], '-', color='#00b4d8', lw=2.3, alpha=0.95, zorder=7, label='Rastro Atual do Robô')
    dot_start, = ax_map.plot([], [], 'o', color='gold', markeredgecolor='black', markersize=8, zorder=9, label='Início da Perna')
    dot_goal, = ax_map.plot([], [], '*', color='#2b9348', markeredgecolor='black', markersize=12, zorder=10, label='Ponto de Interesse')
    dir_goal, = ax_map.plot([], [], '-', color='#2b9348', lw=2.4, zorder=10)
    dot_rob, = ax_map.plot([], [], 'o', color='crimson', markeredgecolor='black', markersize=9, zorder=11, label='Robô (rm_bot)')
    dir_rob, = ax_map.plot([], [], '-', color='crimson', lw=2.3, zorder=11)

    hud = ax_map.text(
        -4.82, 3.80, '', fontsize=8.0, fontweight='bold',
        bbox=dict(boxstyle='round,pad=0.3', facecolor='lightyellow', alpha=0.93), zorder=15
    )

    ax_map.set_xlim(-5.25, 5.25)
    ax_map.set_ylim(-5.25, 5.25)
    ax_map.set_aspect('equal')
    ax_map.grid(True, linestyle=':', alpha=0.45, zorder=8)
    ax_map.legend(loc='lower right', fontsize=7.0)
    ax_map.set_xlabel('X [m]')
    ax_map.set_ylabel('Y [m]')

    ax_tel.set_title('Sensores (LiDAR ≤ 2,0 m / Ultrassom) e Erro Transversal [m]', fontweight='bold', fontsize=10.5)
    ax_tel.axhline(2.0, color='navy', linestyle='--', lw=1.2, label='Teto LiDAR (2,0 m)')
    ax_tel.axhline(0.37, color='#ff7f50', linestyle=':', lw=1.3, label='Raio Inflação C-Space (0,37 m)')
    ax_tel.plot(t, mlidar, color='lightgray', lw=0.7, alpha=0.45)
    line_lidar, = ax_tel.plot([], [], color='#0088cc', lw=1.5, label='Dist. Mínima LiDAR [m]')
    line_ultra, = ax_tel.plot([], [], color='#2ca02c', lw=1.15, alpha=0.80, label='Dist. Mínima Ultrassom [m]')
    line_err, = ax_tel.plot([], [], color='#d62728', lw=1.4, label='Erro vs Trajetória Planejada [m]')
    ax_tel.set_xlim(0.0, float(t[-1]))
    ax_tel.set_ylim(0.0, 2.25)
    ax_tel.grid(True, linestyle=':', alpha=0.6)
    ax_tel.legend(loc='upper right', fontsize=7.8)
    ax_tel.set_xlabel('Tempo Simulado [s]')
    ax_tel.set_ylabel('Metros [m]')

    plt.tight_layout()
    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()

    ffmpeg_cmd = [
        'ffmpeg', '-y',
        '-f', 'rawvideo',
        '-vcodec', 'rawvideo',
        '-pix_fmt', 'rgba',
        '-s', f'{w}x{h}',
        '-r', str(fps),
        '-i', '-',
        '-c:v', 'libx264',
        '-pix_fmt', 'yuv420p',
        '-preset', 'fast',
        '-crf', '21',
        out_mp4,
    ]
    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    slam_indices = np.where(pcode == 0)[0]
    nav_indices = np.where(pcode > 0)[0]
    if len(slam_indices) > 10 and len(nav_indices) > 10:
        n_slam_f = min(110, int(num_frames * 0.18))
        n_nav_f = num_frames - n_slam_f
        indices = np.concatenate([
            np.linspace(slam_indices[0], slam_indices[-1], n_slam_f, dtype=int),
            np.linspace(nav_indices[0], nav_indices[-1], n_nav_f, dtype=int),
        ])
    else:
        indices = np.linspace(0, len(t) - 1, num_frames, dtype=int)

    phase_names = {
        0: 'FASE 1: MAPEAMENTO AUTOMÁTICO SLAM -> (0,0)',
        1: 'AGUARDANDO PONTO DE INTERESSE DO USUÁRIO',
        2: 'EXECUTANDO A* (PONTO DESLOCADO d)',
        3: 'VOLTANDO PARA O INÍCIO DA PERNA',
        4: 'EXECUTANDO WAVEFRONT (PONTO DESLOCADO d)',
    }

    for idx in indices:
        sim_t = float(t[idx])
        rx, ry, ryaw = float(x[idx]), float(y[idx]), float(yaw[idx])
        cur_p = int(pcode[idx])
        cur_k = int(pid[idx])

        if logger.map_snapshots:
            s_pos = int(np.searchsorted(snap_times, sim_t, side='right')) - 1
            s_pos = max(0, min(len(logger.map_snapshots) - 1, s_pos))
            img_map.set_data(logger.map_snapshots[s_pos][1])

        lidar_circle.center = (rx, ry)

        if cur_p == 0:
            line_plan_a.set_data([], [])
            line_plan_w.set_data([], [])
            dot_start.set_data([0.0], [0.0])
            dot_goal.set_data([], [])
            dir_goal.set_data([], [])
            line_trail.set_color('#0077b6')
            slam_upto = pcode[:idx + 1] == 0
            line_trail.set_data(x[:idx + 1][slam_upto], y[:idx + 1][slam_upto])
            hud.set_text(
                f"t_sim = {sim_t:6.1f} s | {phase_names[0]}\n"
                f"Construindo /map + Inflando Obstáculos (R = 0,37 m)\n"
                f"LiDAR mín = {mlidar[idx]:.2f} m | Colisões = {logger.contact_count}"
            )
        else:
            info_k = history_by_id.get(cur_k)
            if info_k is not None:
                sx, sy, _ = info_k['start_pose']
                gx, gy, gyaw = info_k['goal_pose']
                line_plan_a.set_data(info_k['astar']['plan_x'], info_k['astar']['plan_y'])
                line_plan_w.set_data(info_k['wavefront']['plan_x'], info_k['wavefront']['plan_y'])
                dot_start.set_data([sx], [sy])
                dot_goal.set_data([gx], [gy])
                dir_goal.set_data([gx, gx + 0.45 * math.cos(gyaw)], [gy, gy + 0.45 * math.sin(gyaw)])
                lbl = info_k['label']
            else:
                lbl = f'Ponto #{cur_k}'

            seg_mask = (pid[:idx + 1] == cur_k) & (pcode[:idx + 1] == cur_p)
            if cur_p == 2:
                line_trail.set_color('#0055cc')
            elif cur_p == 4:
                line_trail.set_color('#d90429')
            else:
                line_trail.set_color('#6c757d')
            line_trail.set_data(x[:idx + 1][seg_mask], y[:idx + 1][seg_mask])

            hud.set_text(
                f"t_sim = {sim_t:6.1f} s | {lbl}\n"
                f"Estado: {phase_names.get(cur_p, '')}\n"
                f"Erro = {e_plan[idx]*100.0:4.1f} cm | LiDAR = {mlidar[idx]:.2f} m | Colisões = {logger.contact_count}"
            )

        dot_rob.set_data([rx], [ry])
        dir_rob.set_data([rx, rx + 0.45 * math.cos(ryaw)], [ry, ry + 0.45 * math.sin(ryaw)])

        line_lidar.set_data(t[:idx + 1], mlidar[:idx + 1])
        line_ultra.set_data(t[:idx + 1], multra[:idx + 1])
        line_err.set_data(t[:idx + 1], e_plan[:idx + 1])

        fig.canvas.draw()
        proc.stdin.write(fig.canvas.buffer_rgba().tobytes())

    proc.stdin.close()
    proc.wait(timeout=45)
    plt.close(fig)
    try:
        shutil.copy(out_mp4, artifact_mp4)
    except Exception:
        pass


def kill_stale_processes():
    pats = [
        '[g]z sim', '[s]lam_toolbox', '[r]m_parte1', '[r]m_parte2', '[r]m_parte3',
        '[r]m_atividade1', '[p]arameter_bridge', '[r]obot_state_publisher',
    ]
    for pat in pats:
        subprocess.run(['pkill', '-9', '-f', pat], stderr=subprocess.DEVNULL)
    time.sleep(1.2)


def main():
    parser = argparse.ArgumentParser(description='Orquestrador e Comparador dos 10 Pontos de rm_parte2_jean')
    parser.add_argument('--gui', action='store_true', default=False, help='Abre GUI do Gazebo')
    parser.add_argument('--rviz', action='store_true', default=False, help='Abre RViz2')
    parser.add_argument('--d', type=float, default=0.15, help='Distância d [m] do ponto deslocado')
    parser.add_argument('--kp', type=float, default=2.2, help='Ganho proporcional kp')
    parser.add_argument('--num-points', type=int, default=10, help='Número de pontos a comparar (padrão: 10)')
    parser.add_argument('--max-sim-time', type=float, default=1600.0, help='Limite máximo de tempo simulado (s)')
    args = parser.parse_args()

    headless_val = 'false' if args.gui else 'true'
    rviz_val = 'true' if args.rviz else 'false'
    record_dir = f'{WORKSPACE_DIR}/gz_log_parte2_jean'
    os.makedirs(record_dir, exist_ok=True)

    print("\n" + "=" * 95)
    print("🚀 INICIANDO SIMULAÇÃO rm_parte2_jean — LINEARIZAÇÃO PONTO DESLOCADO d + 10 PONTOS (A* vs WF)")
    print(f"   Controlador: [v, ω]^T = M(θ)^(-1) [v_ff t̂ + k_p(P_ref - P_d)] | d = {args.d:.2f} m | k_p = {args.kp:.1f}")
    print("   1. Mapeamento Automático SLAM (LiDAR <= 2,0 m) + Retorno ao Início (0, 0)")
    print("   2. 10 Pontos de Interesse: A* e Wavefront gerados simultaneamente e executados em sequência")
    print("=" * 95 + "\n", flush=True)

    kill_stale_processes()

    env = os.environ.copy()
    env['GTK_PATH'] = ''
    env['GTK_MODULES'] = ''

    base_sdf = f'{WORKSPACE_DIR}/src/rm_parte2_jean/worlds/arena_parte2_obstaculos.sdf'
    world_arg = ''
    if not args.gui:
        fast_dir = f'{ARTIFACT_DIR}/scratch'
        os.makedirs(fast_dir, exist_ok=True)
        fast_sdf = os.path.join(fast_dir, 'arena_parte2_jean_fast.sdf')
        with open(base_sdf, 'r', encoding='utf-8') as f_in:
            sdf_txt = f_in.read().replace(
                '<real_time_factor>1.0</real_time_factor>',
                '<real_time_factor>3.5</real_time_factor>\n      <real_time_update_rate>3500</real_time_update_rate>',
            )
        with open(fast_sdf, 'w', encoding='utf-8') as f_out:
            f_out.write(sdf_txt)
        world_arg = f'world:={fast_sdf} '

    cmd = [
        'bash', '-c',
        'source /opt/ros/jazzy/setup.bash && '
        f'source {WORKSPACE_DIR}/setup_env.sh && '
        f'ros2 launch rm_parte2_jean parte2_jean.launch.py {world_arg}'
        f'headless:={headless_val} rviz:={rviz_val} '
        f'control_point_d:={args.d} kp_fl:={args.kp} '
        f'record:=true record_path:={record_dir} '
        f'auto_points:=true num_auto_points:={args.num_points} wait_pause_s:=0.6'
    ]

    rclpy.init()
    logger = Parte2JeanLogger(control_point_d=args.d)
    p_sim = subprocess.Popen(cmd, env=env, preexec_fn=os.setsid)
    status_json_path = f'{ARTIFACT_DIR}/sim_parte2_jean_status.json'

    try:
        start_w = time.monotonic()
        last_print = 0.0
        last_completed_pts = 0

        while rclpy.ok() and p_sim.poll() is None:
            rclpy.spin_once(logger, timeout_sec=0.02)
            sim_t = logger.t[-1] if logger.t else 0.0

            if len(logger.point_metrics_history) > last_completed_pts:
                last_completed_pts = len(logger.point_metrics_history)
                latest = logger.point_metrics_history[-1]
                print(
                    f"  ✔ [Ponto #{latest['point_id']}/10 Concluído | t_sim={sim_t:.1f}s] {latest['label']}\n"
                    f"      A*:        L_plan={latest['astar']['planned_length_m']:.2f}m, "
                    f"L_exec={latest['astar']['exec_length_m']:.2f}m, "
                    f"Células={latest['astar']['expanded_cells']}, "
                    f"Tempo={latest['astar']['exec_time_s']:.1f}s, "
                    f"RMSE={latest['astar']['tracking_rmse_m']*100:.1f}cm\n"
                    f"      Wavefront: L_plan={latest['wavefront']['planned_length_m']:.2f}m, "
                    f"L_exec={latest['wavefront']['exec_length_m']:.2f}m, "
                    f"Células={latest['wavefront']['expanded_cells']}, "
                    f"Tempo={latest['wavefront']['exec_time_s']:.1f}s, "
                    f"RMSE={latest['wavefront']['tracking_rmse_m']*100:.1f}cm",
                    flush=True,
                )
                try:
                    with open(status_json_path, 'w', encoding='utf-8') as sf:
                        json.dump({
                            'sim_time_s': round(sim_t, 2),
                            'mode': logger.cur_mode,
                            'completed_points': len(logger.point_metrics_history),
                            'total_points': args.num_points,
                            'collisions': logger.contact_count,
                            'latest_point': latest,
                        }, sf, indent=2)
                except Exception:
                    pass

            if sim_t - last_print >= 30.0 and sim_t > 0.0:
                last_print = sim_t
                print(
                    f"[rm_parte2_jean | t_sim = {sim_t:6.1f}s] Modo={logger.cur_mode} | "
                    f"Pontos concluídos={len(logger.point_metrics_history)}/{args.num_points} | "
                    f"LiDAR mín={logger.min_lidar[-1]:.2f}m | Colisões={logger.contact_count}",
                    flush=True,
                )

            if logger.finished or sim_t >= args.max_sim_time or (time.monotonic() - start_w) > 2600.0:
                print(
                    f"\n✅ [rm_parte2_jean] Simulação finalizada em t_sim = {sim_t:.1f}s! "
                    f"Pontos comparados = {len(logger.point_metrics_history)}/{args.num_points} | "
                    f"Colisões = {logger.contact_count}",
                    flush=True,
                )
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
        kill_stale_processes()

    if not logger.t:
        print("[!] Nenhuma amostra registrada.", flush=True)
        logger.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        return

    final_grid = logger.map_snapshots[-1][1] if logger.map_snapshots else np.zeros((220, 220), dtype=np.int8)
    metrics_json_str = json.dumps(logger.point_metrics_history, indent=2)

    npz_path = f'{WORKSPACE_DIR}/telemetry_parte2_jean.npz'
    np.savez_compressed(
        npz_path,
        time=np.array(logger.t),
        x=np.array(logger.x),
        y=np.array(logger.y),
        yaw=np.array(logger.yaw),
        phase_code=np.array(logger.phase_code),
        point_id=np.array(logger.point_id),
        xr=np.array(logger.xr),
        yr=np.array(logger.yr),
        err_plan=np.array(logger.err_plan),
        min_lidar=np.array(logger.min_lidar),
        min_ultra=np.array(logger.min_ultra),
        cmd_v=np.array(logger.cmd_v),
        cmd_w=np.array(logger.cmd_w),
        contact_count=np.array([logger.contact_count]),
        control_point_d=np.array([logger.d]),
        final_grid=final_grid,
        map_extent=np.array(logger.map_extent),
        point_metrics_json=np.array([metrics_json_str]),
    )
    print(f"[OK] Telemetria salva em: {npz_path}", flush=True)

    json_ws = f'{WORKSPACE_DIR}/parte2_jean_10pontos_metricas.json'
    json_art = f'{ARTIFACT_DIR}/parte2_jean_10pontos_metricas.json'
    for jp in (json_ws, json_art):
        with open(jp, 'w', encoding='utf-8') as jf:
            jf.write(metrics_json_str)

    png_traj = f'{WORKSPACE_DIR}/parte2_jean_10pontos_trajetorias.png'
    generate_10points_trajectories_plot(logger, png_traj, f'{ARTIFACT_DIR}/parte2_jean_10pontos_trajetorias.png')
    print(f"[OK] Painel de trajetórias dos 10 pontos salvo em: {png_traj}", flush=True)

    png_met = f'{WORKSPACE_DIR}/parte2_jean_10pontos_metricas.png'
    generate_10points_metrics_plot(logger, png_met, f'{ARTIFACT_DIR}/parte2_jean_10pontos_metricas.png')
    print(f"[OK] Painel de métricas dos 10 pontos salvo em: {png_met}", flush=True)

    out_mp4 = f'{WORKSPACE_DIR}/simulacao_parte2_jean.mp4'
    generate_parte2_jean_video(logger, out_mp4, f'{ARTIFACT_DIR}/simulacao_parte2_jean.mp4')
    print(f"[OK] Vídeo MP4 salvo em: {out_mp4}", flush=True)

    tlog_path = f'{record_dir}/state.tlog'
    export_gazebo_playback_log(
        db_path=tlog_path,
        t=logger.t,
        x=logger.x,
        y=logger.y,
        yaw=logger.yaw,
        step_stride=3,
    )
    try:
        import gz.msgs10.stringmsg_pb2 as smsg_pb2
        conn = sqlite3.connect(tlog_path, isolation_level=None)
        row = conn.execute('SELECT id, message FROM messages WHERE topic_id=1').fetchone()
        if row:
            sm = smsg_pb2.StringMsg()
            sm.ParseFromString(row[1])
            if '3500' in sm.data or '3.5' in sm.data:
                sm.data = (
                    sm.data
                    .replace('<real_time_factor>3.5</real_time_factor>', '<real_time_factor>1.0</real_time_factor>')
                    .replace('<real_time_update_rate>3500</real_time_update_rate>', '<real_time_update_rate>1000</real_time_update_rate>')
                )
                conn.execute('UPDATE messages SET message=? WHERE id=?', (sm.SerializeToString(), row[0]))
        conn.execute('VACUUM')
        conn.close()
    except Exception as exc:
        print(f"[Aviso] Normalização SDF Topic 1: {exc}", flush=True)
    print(f"[OK] Playback 3D Gazebo pronto em: {tlog_path}", flush=True)

    logger.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()


if __name__ == '__main__':
    main()
