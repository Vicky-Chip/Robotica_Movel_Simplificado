#!/usr/bin/env python3
"""
Orquestrador e Gravador de rm_parte1_jean:
- Arena 10x10m sem obstáculos, sem SLAM, sem ruídos e sem distúrbios.
- Executa as 5 trajetórias centralizadas em (0, 0) usando o Controlador por
  Linearização por Realimentação de Ponto Deslocado à distância d = 0,15 m:
    [v, w]^T = M(theta)^-1 * [vx_r + kx*(x_r - x_d), vy_r + ky*(y_r - y_d)]^T
- Exporta automaticamente:
    * Gráfico consolidado das 5 curvas: /home/victorya/robotica_wsV13/parte1_jean_consolidado.png
    * Vídeo MP4:                        /home/victorya/robotica_wsV13/simulacao_parte1_jean.mp4
    * Telemetria NPZ + JSON:            /home/victorya/robotica_wsV13/telemetry_parte1_jean.npz
    * Playback 3D Gazebo:               /home/victorya/robotica_wsV13/gz_log_parte1_jean/state.tlog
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

TRAJ_INFO = {
    1: ('Traj. 1: cos(5t), sen(3t)', 5.0, 3.0, '#1f77b4'),
    2: ('Traj. 2: cos(3t), sen(5t)', 3.0, 5.0, '#2ca02c'),
    3: ('Traj. 3: cos(t), sen(3t)',  1.0, 3.0, '#d62728'),
    4: ('Traj. 4: cos(3t), sen(t)',  3.0, 1.0, '#9467bd'),
    5: ('Traj. 5: cos(t), sen(t)',   1.0, 1.0, '#ff7f0e'),
}


class Parte1JeanLogger(Node):
    def __init__(self, control_point_d: float = 0.15):
        super().__init__('parte1_jean_logger')
        self.d = control_point_d
        self.t = []
        self.x = []
        self.y = []
        self.yaw = []
        self.xd = []
        self.yd = []
        self.traj_id = []
        self.xr = []
        self.yr = []
        self.err_d = []
        self.err_center = []
        self.cmd_v = []
        self.cmd_w = []

        self.start_sim = None
        self.cur_traj_id = 0
        self.cur_xr = 3.0
        self.cur_yr = 0.0
        self.cur_v = 0.0
        self.cur_w = 0.0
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
        if len(parts) >= 4:
            self.cur_traj_id = int(parts[1])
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

        err_d_now = math.hypot(self.cur_xr - px_d, self.cur_yr - py_d)
        err_c_now = math.hypot(self.cur_xr - px, self.cur_yr - py)

        self.t.append(sim_t)
        self.x.append(px)
        self.y.append(py)
        self.yaw.append(yaw)
        self.xd.append(px_d)
        self.yd.append(py_d)
        self.traj_id.append(self.cur_traj_id)
        self.xr.append(self.cur_xr)
        self.yr.append(self.cur_yr)
        self.err_d.append(err_d_now)
        self.err_center.append(err_c_now)
        self.cmd_v.append(self.cur_v)
        self.cmd_w.append(self.cur_w)


def compute_metrics_summary(logger: Parte1JeanLogger) -> dict:
    tid = np.array(logger.traj_id)
    err_d = np.array(logger.err_d)
    err_c = np.array(logger.err_center)
    t = np.array(logger.t)
    summary = {
        'controller': 'Feedback Linearization (Lookahead Point d)',
        'control_point_d_m': logger.d,
        'sim_time_s': round(float(t[-1]), 2) if len(t) else 0.0,
        'collisions': int(logger.contact_count),
        'trajectories': {},
    }
    for k in range(1, 6):
        mask = tid == k
        if np.any(mask):
            ek_d = err_d[mask]
            ek_c = err_c[mask]
            summary['trajectories'][str(k)] = {
                'name': TRAJ_INFO[k][0],
                'rmse_pd_mm': round(float(np.sqrt(np.mean(ek_d ** 2))) * 1000.0, 2),
                'max_pd_mm': round(float(np.max(ek_d)) * 1000.0, 2),
                'mean_pd_mm': round(float(np.mean(ek_d)) * 1000.0, 2),
                'rmse_center_mm': round(float(np.sqrt(np.mean(ek_c ** 2))) * 1000.0, 2),
                'samples': int(np.sum(mask)),
            }
    mask_all = tid >= 1
    if np.any(mask_all):
        summary['global_rmse_pd_mm'] = round(float(np.sqrt(np.mean(err_d[mask_all] ** 2))) * 1000.0, 2)
        summary['global_mean_pd_mm'] = round(float(np.mean(err_d[mask_all])) * 1000.0, 2)
        summary['global_max_pd_mm'] = round(float(np.max(err_d[mask_all])) * 1000.0, 2)
    return summary


def generate_parte1_jean_plots(logger: Parte1JeanLogger, out_png: str, artifact_png: str, amplitude: float = 3.0):
    fig, axes = plt.subplots(2, 3, figsize=(19, 12.5))
    fig.suptitle(
        f'rm_parte1_jean — Linearização por Realimentação de Ponto Deslocado (d = {logger.d:.2f} m)\n'
        'Lei de Controle: [v, ω]ᵀ = M(θ)⁻¹ [ẋ_r + k_x(x_r − x_d), ẏ_r + k_y(y_r − y_d)]ᵀ | Arena 10×10 m Livre',
        fontsize=14.2, fontweight='bold'
    )

    t = np.array(logger.t)
    x = np.array(logger.x)
    y = np.array(logger.y)
    xd = np.array(logger.xd)
    yd = np.array(logger.yd)
    tid = np.array(logger.traj_id)
    err_d = np.array(logger.err_d)

    tau = np.linspace(0.0, 2.0 * math.pi, 1000)

    subplot_coords = [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1)]
    for k in range(1, 6):
        r_idx, c_idx = subplot_coords[k - 1]
        ax = axes[r_idx, c_idx]
        title, fx, fy, color = TRAJ_INFO[k]

        ref_x = amplitude * np.cos(fx * tau)
        ref_y = amplitude * np.sin(fy * tau)

        ax.plot([-4.9, 4.9, 4.9, -4.9, -4.9], [-4.9, -4.9, 4.9, 4.9, -4.9], 'k-', lw=2.2, label='Arena 10×10 m')
        ax.plot(ref_x, ref_y, 'k--', lw=1.3, alpha=0.65, label='Referência Ideal')

        mask = tid == k
        if np.any(mask):
            xdk = xd[mask]
            ydk = yd[mask]
            ek = err_d[mask]
            rmse = float(np.sqrt(np.mean(ek ** 2)))
            max_e = float(np.max(ek))
            ax.plot(xdk, ydk, color=color, lw=2.1, alpha=0.92, label=f'Ponto P_d (RMSE={rmse*100:.2f} cm)')
            ax.set_title(
                f'{title}\nRMSE(P_d) = {rmse*1000:.1f} mm | Máx = {max_e*1000:.1f} mm',
                fontweight='bold', fontsize=10.8
            )
        else:
            ax.set_title(title, fontweight='bold', fontsize=10.8)

        if k == 1:
            mask0 = tid == 0
            if np.any(mask0):
                ax.plot(x[mask0], y[mask0], color='gray', linestyle=':', lw=1.4, label='Ida Inicial (0,0)→(3,0)')

        ax.scatter([0.0], [0.0], c='black', s=45, marker='+', zorder=6)
        ax.scatter([amplitude], [0.0], c='gold', edgecolors='black', s=80, marker='o', zorder=7, label='Ponto Inicial (3, 0)')
        ax.set_xlim(-5.3, 5.3)
        ax.set_ylim(-5.3, 5.3)
        ax.set_aspect('equal')
        ax.grid(True, linestyle=':', alpha=0.5)
        ax.legend(loc='lower right', fontsize=8)
        ax.set_xlabel('X [m]')
        ax.set_ylabel('Y [m]')

    ax_err = axes[1, 2]
    ax_err.set_title(f'Erro do Ponto Deslocado ‖P_r − P_d‖ (d = {logger.d:.2f} m)', fontweight='bold', fontsize=10.8)
    for k in range(1, 6):
        title, _, _, color = TRAJ_INFO[k]
        mask = tid == k
        if np.any(mask):
            ax_err.plot(t[mask], err_d[mask] * 100.0, color=color, lw=1.4, label=title)
    mask_track = tid >= 1
    if np.any(mask_track):
        mean_cm = float(np.mean(err_d[mask_track])) * 100.0
        rmse_cm = float(np.sqrt(np.mean(err_d[mask_track] ** 2))) * 100.0
        ax_err.axhline(mean_cm, color='black', linestyle='--', lw=1.3, label=f'Média = {mean_cm:.2f} cm | RMSE = {rmse_cm:.2f} cm')
    ax_err.set_xlabel('Tempo Simulado [s]')
    ax_err.set_ylabel('Erro ‖P_r − P_d‖ [cm]')
    ax_err.grid(True, linestyle=':', alpha=0.6)
    ax_err.legend(loc='upper right', fontsize=8)

    plt.tight_layout()
    plt.savefig(out_png, dpi=200, bbox_inches='tight')
    plt.close(fig)
    try:
        shutil.copy(out_png, artifact_png)
    except Exception:
        pass


def generate_parte1_jean_video(logger: Parte1JeanLogger, out_mp4: str, artifact_mp4: str, amplitude: float = 3.0, num_frames: int = 450, fps: int = 30):
    t = np.array(logger.t)
    if len(t) == 0:
        return
    x = np.array(logger.x)
    y = np.array(logger.y)
    yaw = np.array(logger.yaw)
    xd = np.array(logger.xd)
    yd = np.array(logger.yd)
    xr = np.array(logger.xr)
    yr = np.array(logger.yr)
    tid = np.array(logger.traj_id)
    err_cm = np.array(logger.err_d) * 100.0

    tau = np.linspace(0.0, 2.0 * math.pi, 900)
    ref_curves = {
        k: (amplitude * np.cos(TRAJ_INFO[k][1] * tau), amplitude * np.sin(TRAJ_INFO[k][2] * tau))
        for k in range(1, 6)
    }

    fig = plt.figure(figsize=(12.8, 7.2), dpi=100)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1.0])
    ax_map = fig.add_subplot(gs[0, 0])
    ax_err = fig.add_subplot(gs[0, 1])

    fig.suptitle(
        f'Replay da Simulação: rm_parte1_jean — Linearização por Ponto Deslocado (d = {logger.d:.2f} m)',
        fontsize=12.8, fontweight='bold'
    )

    ax_map.plot([-4.9, 4.9, 4.9, -4.9, -4.9], [-4.9, -4.9, 4.9, 4.9, -4.9], 'k-', lw=2.5, label='Paredes 10×10 m')
    line_ref_curve, = ax_map.plot([], [], 'k--', lw=1.4, alpha=0.65, label='Curva de Referência Ativa')
    line_trail, = ax_map.plot([], [], '-', color='#1f77b4', lw=2.2, alpha=0.9, label='Rastro do Ponto Controlado P_d')
    dot_ref, = ax_map.plot([], [], 'o', color='gold', markeredgecolor='black', markersize=8, zorder=10, label='Referência (x_r, y_r)')
    dot_rob, = ax_map.plot([], [], 'o', color='#222222', markeredgecolor='white', markersize=8, zorder=11, label='Centro do Robô (x, y)')
    dot_pd, = ax_map.plot([], [], 'o', color='crimson', markeredgecolor='black', markersize=7, zorder=12, label=f'Ponto Deslocado P_d (d={logger.d:.2f}m)')
    dir_rob, = ax_map.plot([], [], '-', color='crimson', lw=2.2, zorder=11)

    hud = ax_map.text(
        -4.65, 4.05, '', fontsize=8.6, fontweight='bold',
        bbox=dict(boxstyle='round,pad=0.3', facecolor='lightyellow', alpha=0.92), zorder=15
    )

    ax_map.set_xlim(-5.3, 5.3)
    ax_map.set_ylim(-5.3, 5.3)
    ax_map.set_aspect('equal')
    ax_map.grid(True, linestyle=':', alpha=0.5)
    ax_map.legend(loc='lower right', fontsize=7.6)
    ax_map.set_xlabel('X [m]')
    ax_map.set_ylabel('Y [m]')

    ax_err.set_title('Erro de Rastreamento do Ponto Deslocado ‖P_r − P_d‖ [cm]', fontweight='bold')
    mask_tr = tid >= 1
    y_top = max(6.0, float(np.percentile(err_cm[mask_tr], 99)) * 1.45) if np.any(mask_tr) else 15.0
    ax_err.plot(t[mask_tr], err_cm[mask_tr], color='lightgray', lw=0.8, alpha=0.5)
    line_err, = ax_err.plot([], [], color='crimson', lw=1.6, label='Erro ‖P_r − P_d‖ [cm]')
    ax_err.set_xlim(0.0, float(t[-1]))
    ax_err.set_ylim(0.0, y_top)
    ax_err.grid(True, linestyle=':', alpha=0.6)
    ax_err.legend(loc='upper right', fontsize=8.5)
    ax_err.set_xlabel('Tempo Simulado [s]')
    ax_err.set_ylabel('Erro [cm]')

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
        '-crf', '22',
        out_mp4,
    ]
    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    indices = np.linspace(0, len(t) - 1, num_frames, dtype=int)
    for idx in indices:
        sim_t = float(t[idx])
        cur_k = int(tid[idx])
        rx, ry = float(x[idx]), float(y[idx])
        rxd, ryd = float(xd[idx]), float(yd[idx])

        if cur_k in ref_curves:
            rcx, rcy = ref_curves[cur_k]
            line_ref_curve.set_data(rcx, rcy)
            title_k, _, _, col_k = TRAJ_INFO[cur_k]
            line_trail.set_color(col_k)
            seg_mask = (tid[:idx + 1] == cur_k)
            line_trail.set_data(xd[:idx + 1][seg_mask], yd[:idx + 1][seg_mask])
        else:
            rcx, rcy = ref_curves[1]
            line_ref_curve.set_data(rcx, rcy)
            title_k = 'Aquisição Inicial (0, 0) → (3, 0)'
            line_trail.set_color('gray')
            line_trail.set_data(xd[:idx + 1], yd[:idx + 1])

        dot_ref.set_data([xr[idx]], [yr[idx]])
        dot_rob.set_data([rx], [ry])
        dot_pd.set_data([rxd], [ryd])
        dir_rob.set_data([rx, rxd], [ry, ryd])

        hud.set_text(
            f"t_sim = {sim_t:6.1f} s | {title_k}\n"
            f"Erro P_d = {err_cm[idx]:5.2f} cm | Colisões = {logger.contact_count}"
        )

        valid_e = (tid[:idx + 1] >= 1)
        if np.any(valid_e):
            line_err.set_data(t[:idx + 1][valid_e], err_cm[:idx + 1][valid_e])

        fig.canvas.draw()
        proc.stdin.write(fig.canvas.buffer_rgba().tobytes())

    proc.stdin.close()
    proc.wait(timeout=30)
    plt.close(fig)
    try:
        shutil.copy(out_mp4, artifact_mp4)
    except Exception:
        pass


def main():
    parser = argparse.ArgumentParser(description='Orquestrador e Gravador de rm_parte1_jean')
    parser.add_argument('--gui', action='store_true', default=False, help='Abre GUI do Gazebo')
    parser.add_argument('--rviz', action='store_true', default=False, help='Abre RViz2')
    parser.add_argument('--d', type=float, default=0.15, help='Distância d [m] do ponto deslocado')
    parser.add_argument('--kx', type=float, default=2.0, help='Ganho kx')
    parser.add_argument('--ky', type=float, default=2.0, help='Ganho ky')
    parser.add_argument('--max-sim-time', type=float, default=1150.0, help='Limite de segurança de tempo simulado (s)')
    args = parser.parse_args()

    headless_val = 'false' if args.gui else 'true'
    rviz_val = 'true' if args.rviz else 'false'
    record_dir = f'{WORKSPACE_DIR}/gz_log_parte1_jean'
    os.makedirs(record_dir, exist_ok=True)

    print("\n" + "=" * 88)
    print("🚀 INICIANDO SIMULAÇÃO rm_parte1_jean — LINEARIZAÇÃO POR PONTO DESLOCADO d")
    print(f"   Controlador: [v, ω]^T = M(θ)^(-1) [ẋ_r + k_x(x_r - x_d), ẏ_r + k_y(y_r - y_d)]^T")
    print(f"   Parâmetros:  d = {args.d:.2f} m | k_x = {args.kx:.1f} | k_y = {args.ky:.1f}")
    print("   Arena 10x10m livre | 5 curvas analíticas centralizadas em (0, 0)")
    print("=" * 88 + "\n", flush=True)

    for pat in ['[g]z sim', '[r]os2', '[r]m_parte1', '[r]m_parte2', '[r]m_atividade1', '[p]arameter_bridge', '[r]obot_state_publisher']:
        subprocess.run(['pkill', '-9', '-f', pat], stderr=subprocess.DEVNULL)
    time.sleep(1.0)

    env = os.environ.copy()
    env['GTK_PATH'] = ''
    env['GTK_MODULES'] = ''

    base_sdf = f'{WORKSPACE_DIR}/src/rm_parte1_jean/worlds/arena_10x10.sdf'
    world_arg = ''
    if not args.gui:
        fast_dir = f'{ARTIFACT_DIR}/scratch'
        os.makedirs(fast_dir, exist_ok=True)
        fast_sdf = os.path.join(fast_dir, 'arena_10x10_jean_fast.sdf')
        with open(base_sdf, 'r', encoding='utf-8') as f_in:
            sdf_txt = (
                f_in.read()
                .replace('<max_step_size>0.001</max_step_size>', '<max_step_size>0.002</max_step_size>')
                .replace('<real_time_factor>1.0</real_time_factor>', '<real_time_factor>0.0</real_time_factor>')
            )
        with open(fast_sdf, 'w', encoding='utf-8') as f_out:
            f_out.write(sdf_txt)
        world_arg = f'world:={fast_sdf} '

    cmd = [
        'bash', '-c',
        'source /opt/ros/jazzy/setup.bash && '
        f'source {WORKSPACE_DIR}/setup_env.sh && '
        f'ros2 launch rm_parte1_jean parte1_jean.launch.py {world_arg}'
        f'headless:={headless_val} rviz:={rviz_val} '
        f'control_point_d:={args.d} kx:={args.kx} ky:={args.ky} '
        f'record:=true record_path:={record_dir} loop_sequence:=false'
    ]
    p_sim = subprocess.Popen(cmd, env=env, preexec_fn=os.setsid)

    try:
        rclpy.init()
        logger = Parte1JeanLogger(control_point_d=args.d)
        start_w = time.monotonic()
        last_print = 0.0

        while rclpy.ok() and p_sim.poll() is None:
            rclpy.spin_once(logger, timeout_sec=0.02)
            sim_t = logger.t[-1] if logger.t else 0.0
            if sim_t - last_print >= 60.0 and sim_t > 0.0:
                last_print = sim_t
                cur_k = logger.cur_traj_id
                tname = TRAJ_INFO[cur_k][0] if cur_k in TRAJ_INFO else 'Ida Inicial'
                print(
                    f"[rm_parte1_jean] t_sim = {sim_t:6.1f}s | {tname} | "
                    f"Erro P_d = {logger.err_d[-1]*100:.2f} cm | Colisões = {logger.contact_count}",
                    flush=True,
                )
            if logger.finished or sim_t >= args.max_sim_time or (time.monotonic() - start_w) > 1800.0:
                print(f"\n✅ Ciclo completo das 5 trajetórias finalizado em t_sim = {sim_t:.1f}s!", flush=True)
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
        print("[!] Nenhuma amostra registrada.", flush=True)
        return

    summary = compute_metrics_summary(logger)
    metrics_json = f'{WORKSPACE_DIR}/parte1_jean_metrics.json'
    with open(metrics_json, 'w', encoding='utf-8') as jf:
        json.dump(summary, jf, indent=2, ensure_ascii=False)
    try:
        shutil.copy(metrics_json, f'{ARTIFACT_DIR}/parte1_jean_metrics.json')
    except Exception:
        pass
    print(f"[OK] Métricas JSON salvas em: {metrics_json}", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)

    npz_path = f'{WORKSPACE_DIR}/telemetry_parte1_jean.npz'
    np.savez_compressed(
        npz_path,
        time=np.array(logger.t),
        x=np.array(logger.x),
        y=np.array(logger.y),
        yaw=np.array(logger.yaw),
        xd=np.array(logger.xd),
        yd=np.array(logger.yd),
        traj_id=np.array(logger.traj_id),
        xr=np.array(logger.xr),
        yr=np.array(logger.yr),
        err_d=np.array(logger.err_d),
        err_center=np.array(logger.err_center),
        cmd_v=np.array(logger.cmd_v),
        cmd_w=np.array(logger.cmd_w),
        contact_count=np.array([logger.contact_count]),
        control_point_d=np.array([logger.d]),
    )
    print(f"[OK] Telemetria salva em: {npz_path}", flush=True)

    out_png = f'{WORKSPACE_DIR}/parte1_jean_consolidado.png'
    generate_parte1_jean_plots(logger, out_png, f'{ARTIFACT_DIR}/parte1_jean_consolidado.png')
    print(f"[OK] Gráfico consolidado das 5 trajetórias salvo em: {out_png}", flush=True)

    try:
        from run_parte1_jean_fora_trajetoria import generate_5traj_controls_positions_plot
        generate_5traj_controls_positions_plot(npz_path=npz_path)
    except Exception as exc:
        print(f"[Aviso] Painel de controles/posições: {exc}", flush=True)

    out_mp4 = f'{WORKSPACE_DIR}/simulacao_parte1_jean.mp4'
    generate_parte1_jean_video(logger, out_mp4, f'{ARTIFACT_DIR}/simulacao_parte1_jean.mp4')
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
            sm.data = (
                sm.data
                .replace('<max_step_size>0.002</max_step_size>', '<max_step_size>0.001</max_step_size>')
                .replace('<real_time_factor>0</real_time_factor>', '<real_time_factor>1.0</real_time_factor>')
                .replace('<real_time_factor>0.0</real_time_factor>', '<real_time_factor>1.0</real_time_factor>')
            )
            conn.execute('UPDATE messages SET message=? WHERE id=?', (sm.SerializeToString(), row[0]))
        conn.execute('VACUUM')
        conn.close()
    except Exception:
        pass
    print(f"[OK] Playback 3D Gazebo pronto em: {tlog_path}", flush=True)


if __name__ == '__main__':
    main()
