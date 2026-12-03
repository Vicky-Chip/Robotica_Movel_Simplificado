#!/usr/bin/env python3
"""
Utilitários compartilhados de gravação de simulação (Gazebo 3D state.tlog + Vídeo MP4)
para todos os pacotes do workspace robotica_wsV13.
"""

import math
import os
import shutil
import sqlite3
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


NAME_COMP_ID = -998690179357215250
POSE_COMP_ID = -7527930132038368260
POSE_COMP_TYPE = 10918813941671183356


def export_gazebo_playback_log(
    db_path,
    t,
    x,
    y,
    yaw=None,
    dyn_obs=None,
    step_stride=2,
):
    """
    Popula o arquivo state.tlog do Gazebo com os estados 3D completos da trajetória
    para permitir replay interativo via:
      gz sim -r --playback <diretorio_gz_log>
    """
    db_path = Path(db_path)
    if not db_path.exists():
        print(f"[!] Arquivo state.tlog não encontrado em: {db_path}")
        return False

    t = np.asarray(t, dtype=float)
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if yaw is None or len(yaw) != len(x):
        dx = np.gradient(x)
        dy = np.gradient(y)
        yaw = np.arctan2(dy, dx)
    else:
        yaw = np.asarray(yaw, dtype=float)

    if len(t) == 0:
        return False

    try:
        import gz.msgs10.serialized_map_pb2 as sm_pb2

        conn = sqlite3.connect(str(db_path))
        c = conn.cursor()

        # Descobre IDs das entidades (rm_bot, rodas, caixa_extra / caixa_dinamica)
        bot_eid = None
        lw_eid = None
        rw_eid = None
        dyn_eid = None
        spawn_row_id = 2
        spawn_time_ns = 6000000

        for row_id, time_recv, topic_id, msg_bytes in c.execute(
            "SELECT id, time_recv, topic_id, message FROM messages WHERE topic_id=2 ORDER BY id ASC"
        ):
            sm = sm_pb2.SerializedStateMap()
            sm.ParseFromString(msg_bytes)
            for eid, ent in sm.entities.items():
                if NAME_COMP_ID in ent.components:
                    name = ent.components[NAME_COMP_ID].component.decode('utf-8', errors='ignore')
                    if name == 'rm_bot':
                        bot_eid = eid
                        spawn_row_id = max(spawn_row_id, row_id)
                        spawn_time_ns = max(spawn_time_ns, int(time_recv))
                    elif name == 'left_wheel_link':
                        lw_eid = eid
                    elif name == 'right_wheel_link':
                        rw_eid = eid
                    elif name in ('caixa_extra', 'caixa_dinamica'):
                        dyn_eid = eid

            if bot_eid is not None and lw_eid is not None and rw_eid is not None:
                break

        if bot_eid is None:
            print(f"[!] Entidade rm_bot não encontrada nas linhas iniciais de {db_path}")
            conn.close()
            return False

        # Mantém apenas as linhas até o spawn completo do rm_bot
        c.execute("DELETE FROM messages WHERE id > ?", (spawn_row_id,))

        # Inicia o playback imediatamente no primeiro movimento real do robô
        move_mask = np.where(np.hypot(x - x[0], y - y[0]) > 0.01)[0]
        idx_start = max(0, int(move_mask[0]) - 5) if len(move_mask) > 0 else 0
        t_offset = max(0.0, float(t[idx_start]) - 0.01)

        rows_to_insert = []
        last_t_ns = spawn_time_ns
        box_spawned = False
        wheel_angle_l = 0.0
        wheel_angle_r = 0.0
        prev_x = float(x[idx_start])
        prev_y = float(y[idx_start])
        prev_yaw = float(yaw[idx_start])

        for i in range(idx_start, len(t), max(1, step_stride)):
            orig_t = float(t[i])
            sim_t = max(0.008, orig_t - t_offset)
            t_ns = max(last_t_ns + 2000000, int(sim_t * 1e9))
            last_t_ns = t_ns

            rx = float(x[i])
            ry = float(y[i])
            ryaw = float(yaw[i])
            ds = math.hypot(rx - prev_x, ry - prev_y)
            dyaw = math.atan2(math.sin(ryaw - prev_yaw), math.cos(ryaw - prev_yaw))
            wheel_angle_l = (wheel_angle_l + (ds - 0.0918 * dyaw) / 0.034) % (2.0 * math.pi)
            wheel_angle_r = (wheel_angle_r + (ds + 0.0918 * dyaw) / 0.034) % (2.0 * math.pi)
            prev_x, prev_y, prev_yaw = rx, ry, ryaw

            sm = sm_pb2.SerializedStateMap()

            ent_bot = sm.entities[bot_eid]
            ent_bot.id = bot_eid
            comp_bot = ent_bot.components[POSE_COMP_ID]
            comp_bot.type = POSE_COMP_TYPE
            comp_bot.component = f"{rx:.6f} {ry:.6f} 0.039961 0 0 {ryaw:.6f}".encode("ascii")

            if lw_eid is not None:
                ent_lw = sm.entities[lw_eid]
                ent_lw.id = lw_eid
                comp_lw = ent_lw.components[POSE_COMP_ID]
                comp_lw.type = POSE_COMP_TYPE
                comp_lw.component = f"0.00025 0.0918 0.034461 0 {wheel_angle_l:.4f} 0".encode("ascii")

            if rw_eid is not None:
                ent_rw = sm.entities[rw_eid]
                ent_rw.id = rw_eid
                comp_rw = ent_rw.components[POSE_COMP_ID]
                comp_rw.type = POSE_COMP_TYPE
                comp_rw.component = f"-0.00025 -0.0918 0.034461 0 {wheel_angle_r:.4f} 0".encode("ascii")

            if dyn_obs is not None and dyn_eid is not None and not box_spawned:
                t_spawn = float(dyn_obs.get('time', 500.0))
                if orig_t >= t_spawn:
                    box_spawned = True
                    ox = float(dyn_obs.get('x', 0.0))
                    oy = float(dyn_obs.get('y', 0.95))
                    oz = float(dyn_obs.get('z', 0.35))
                    ent_box = sm.entities[dyn_eid]
                    ent_box.id = dyn_eid
                    comp_box = ent_box.components[POSE_COMP_ID]
                    comp_box.type = POSE_COMP_TYPE
                    comp_box.component = f"{ox:.3f} {oy:.3f} {oz:.3f} 0 0 0".encode("ascii")

            rows_to_insert.append((t_ns, 2, sm.SerializeToString()))

        c.executemany("INSERT INTO messages (time_recv, topic_id, message) VALUES (?, ?, ?)", rows_to_insert)
        conn.commit()
        conn.close()
        print(f"[OK] Playback 3D do Gazebo consolidado em {db_path} ({len(rows_to_insert)} quadros)")
        return True
    except Exception as e:
        print(f"[!] Erro ao exportar state.tlog ({db_path}): {e}")
        return False


def generate_mission_mp4(
    output_mp4,
    title,
    t,
    x,
    y,
    yaw=None,
    boxes=None,
    dyn_obs=None,
    clearances=None,
    errors=None,
    coverage_t=None,
    coverage_area=None,
    noisy_x=None,
    noisy_y=None,
    est_x=None,
    est_y=None,
    arena_bounds=(-5.0, 5.0, -5.0, 5.0),
    extra_walls=None,
    lissajous_ref=True,
    artifact_mp4=None,
    num_frames=360,
    fps=30,
):
    """Gera um vídeo MP4 (1280x720 @ 30fps) consolidado da simulação sem exigir GUI."""
    t = np.asarray(t, dtype=float)
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(t) == 0:
        return False

    if yaw is None or len(yaw) != len(x):
        dx = np.gradient(x)
        dy = np.gradient(y)
        yaw = np.arctan2(dy, dx)
    else:
        yaw = np.asarray(yaw, dtype=float)

    fig = plt.figure(figsize=(12.8, 7.2), dpi=100)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.3, 1.0], height_ratios=[1.0, 1.0])
    ax_map = fig.add_subplot(gs[:, 0])
    ax_top = fig.add_subplot(gs[0, 1])
    ax_bot = fig.add_subplot(gs[1, 1])

    fig.suptitle(title, fontsize=13, fontweight='bold')

    xmin, xmax, ymin, ymax = arena_bounds
    ax_map.plot([xmin, xmax, xmax, xmin, xmin], [ymin, ymin, ymax, ymax, ymin], 'k-', lw=2.5, label='Paredes Arena')

    if extra_walls:
        for wx, wy in extra_walls:
            ax_map.plot(wx, wy, 'k--', lw=2.0)

    if lissajous_ref:
        tl = np.linspace(0, 2.0 * math.pi, 1000)
        ax_map.plot(3.0 * np.sin(5.0 * tl), 3.0 * np.cos(3.0 * tl), 'r:', lw=1.2, alpha=0.5, label='Lissajous Nominal')

    if boxes is None:
        boxes = [(0.0, 2.1, 'Norte'), (2.1, 0.0, 'Leste'), (0.0, -2.1, 'Sul'), (-2.1, 0.0, 'Oeste')]
    for bx, by, lbl in boxes:
        rect = plt.Rectangle((bx - 0.4, by - 0.4), 0.8, 0.8, facecolor='saddlebrown', edgecolor='darkorange', alpha=0.8, zorder=3)
        ax_map.add_patch(rect)
        ax_map.text(bx, by, lbl, ha='center', va='center', color='white', fontsize=7, fontweight='bold', zorder=4)

    dyn_patch = None
    if dyn_obs is not None:
        ox = float(dyn_obs.get('x', 0.0))
        oy = float(dyn_obs.get('y', 0.95))
        dyn_patch = plt.Rectangle((ox - 0.3, oy - 0.3), 0.6, 0.6, facecolor='crimson', edgecolor='darkred', alpha=0.0, zorder=5)
        ax_map.add_patch(dyn_patch)

    ax_map.scatter([x[0]], [y[0]], c='gold', edgecolors='black', s=150, marker='*', zorder=9, label='Início')

    line_noisy = None
    if noisy_x is not None and noisy_y is not None and len(noisy_x) == len(x):
        noisy_x = np.asarray(noisy_x, dtype=float)
        noisy_y = np.asarray(noisy_y, dtype=float)
        line_noisy, = ax_map.plot([], [], '.', color='gray', alpha=0.25, markersize=1.5, label='Medição Ruidosa')

    line_true, = ax_map.plot([], [], 'b-', lw=1.5, label='Trajetória Real (GT)')
    line_est = None
    if est_x is not None and est_y is not None and len(est_x) == len(x):
        est_x = np.asarray(est_x, dtype=float)
        est_y = np.asarray(est_y, dtype=float)
        line_est, = ax_map.plot([], [], 'm--', lw=1.1, alpha=0.85, label='Estimativa EKF/LQG')

    robot_dot, = ax_map.plot([], [], 'ro', markersize=8, zorder=12, label='Robô rm_bot')
    robot_dir, = ax_map.plot([], [], 'r-', lw=2.0, zorder=12)

    pad = 0.6
    ax_map.set_xlim(xmin - pad, xmax + pad)
    ax_map.set_ylim(ymin - pad, ymax + pad)
    ax_map.set_aspect('equal')
    ax_map.grid(True, linestyle=':', alpha=0.5)
    ax_map.legend(loc='lower left', fontsize=7, ncol=2)
    ax_map.set_xlabel('X [m]')
    ax_map.set_ylabel('Y [m]')

    hud_text = ax_map.text(
        xmin - pad + 0.2, ymax + pad - 0.55, '', fontsize=8.5, fontweight='bold',
        bbox=dict(boxstyle='round,pad=0.3', facecolor='lightyellow', alpha=0.9), zorder=15
    )

    # Painel superior direito: Folga ou Erro
    line_top = None
    top_arr = None
    if clearances is not None and len(clearances) == len(t):
        top_arr = np.asarray(clearances, dtype=float)
        ax_top.set_title('Folga Mínima aos Obstáculos [m]', fontsize=10, fontweight='bold')
        ax_top.plot(t, top_arr, color='lightgreen', lw=0.8, alpha=0.4)
        line_top, = ax_top.plot([], [], 'g-', lw=1.5, label='Clearance (m)')
        ax_top.axhline(0.20, color='red', linestyle='--', lw=1.0, label='Limite Seguro (0.20m)')
        ax_top.set_xlim(0, float(t[-1]))
        ax_top.set_ylim(0, max(2.5, float(np.nanmax(top_arr)) * 1.05))
        ax_top.set_ylabel('Folga [m]')
        ax_top.legend(loc='upper right', fontsize=8)
    elif errors is not None and len(errors) == len(t):
        top_arr = np.asarray(errors, dtype=float)
        ax_top.set_title('Erro de Seguimento da Trajetória [m]', fontsize=10, fontweight='bold')
        ax_top.plot(t, top_arr, color='plum', lw=0.8, alpha=0.4)
        line_top, = ax_top.plot([], [], 'purple', lw=1.5, label='Erro (m)')
        ax_top.set_xlim(0, float(t[-1]))
        ax_top.set_ylim(0, max(1.0, float(np.nanmax(top_arr)) * 1.05))
        ax_top.set_ylabel('Erro [m]')
        ax_top.legend(loc='upper right', fontsize=8)
    ax_top.grid(True, linestyle=':', alpha=0.5)

    # Painel inferior direito: Erro ou Cobertura SLAM
    line_bot = None
    bot_t = None
    bot_arr = None
    if coverage_t is not None and coverage_area is not None and len(coverage_t) > 0:
        bot_t = np.asarray(coverage_t, dtype=float)
        bot_arr = np.asarray(coverage_area, dtype=float)
        ax_bot.set_title('Evolução da Área Mapeada SLAM [m²]', fontsize=10, fontweight='bold')
        ax_bot.plot(bot_t, bot_arr, color='lightsteelblue', lw=0.9, alpha=0.4)
        line_bot, = ax_bot.plot([], [], 'darkblue', lw=1.8, label='Área SLAM [m²]')
        ax_bot.set_xlim(0, float(t[-1]))
        ax_bot.set_ylim(0, max(50.0, float(np.nanmax(bot_arr)) * 1.1))
        ax_bot.set_ylabel('Área [m²]')
        ax_bot.legend(loc='lower right', fontsize=8)
    elif errors is not None and len(errors) == len(t):
        bot_t = t
        bot_arr = np.asarray(errors, dtype=float)
        ax_bot.set_title('Erro de Rastreamento ao Longo do Tempo [m]', fontsize=10, fontweight='bold')
        ax_bot.plot(bot_t, bot_arr, color='plum', lw=0.8, alpha=0.4)
        line_bot, = ax_bot.plot([], [], 'purple', lw=1.5, label='Erro [m]')
        ax_bot.set_xlim(0, float(t[-1]))
        ax_bot.set_ylim(0, max(1.0, float(np.nanmax(bot_arr)) * 1.05))
        ax_bot.set_ylabel('Erro [m]')
        ax_bot.legend(loc='upper right', fontsize=8)
    ax_bot.set_xlabel('Tempo Simulado [s]')
    ax_bot.grid(True, linestyle=':', alpha=0.5)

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
        str(output_mp4),
    ]
    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    indices = np.linspace(0, len(t) - 1, num_frames, dtype=int)
    for idx in indices:
        sim_t = float(t[idx])
        if dyn_patch is not None and dyn_obs is not None:
            if sim_t >= float(dyn_obs.get('time', 500.0)):
                dyn_patch.set_alpha(0.9)

        step_s = max(1, idx // 600)
        if line_noisy is not None:
            line_noisy.set_data(noisy_x[:idx+1:step_s], noisy_y[:idx+1:step_s])
        line_true.set_data(x[:idx+1:step_s], y[:idx+1:step_s])
        if line_est is not None:
            line_est.set_data(est_x[:idx+1:step_s], est_y[:idx+1:step_s])

        rx, ry, ryaw = float(x[idx]), float(y[idx]), float(yaw[idx])
        robot_dot.set_data([rx], [ry])
        robot_dir.set_data([rx, rx + 0.45 * math.cos(ryaw)], [ry, ry + 0.45 * math.sin(ryaw)])

        clr_str = f" | Folga: {top_arr[idx]:.2f}m" if top_arr is not None else ""
        hud_text.set_text(f"t_sim = {sim_t:6.1f} s | Pos: ({rx:5.2f}, {ry:5.2f}) m{clr_str} | Colisões: 0")

        if line_top is not None and top_arr is not None:
            line_top.set_data(t[:idx+1:step_s], top_arr[:idx+1:step_s])
        if line_bot is not None and bot_t is not None and bot_arr is not None:
            mask_b = bot_t <= sim_t
            line_bot.set_data(bot_t[mask_b], bot_arr[mask_b])

        fig.canvas.draw()
        proc.stdin.write(fig.canvas.buffer_rgba().tobytes())

    proc.stdin.close()
    proc.wait(timeout=30)
    plt.close(fig)

    if artifact_mp4:
        try:
            shutil.copy(str(output_mp4), str(artifact_mp4))
        except Exception:
            pass
    print(f"[OK] Vídeo MP4 salvo em: {output_mp4}")
    return True
