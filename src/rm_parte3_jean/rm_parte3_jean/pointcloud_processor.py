#!/usr/bin/env python3
"""
Módulo de Percepção e Processamento de Nuvem de Pontos LiDAR (rm_parte3_jean):
Implementa o pipeline completo exigido nas Seções 5.2.1 e 5.2.2:
  1) Validação e filtragem das leituras brutas do LaserScan (descarte de NaN, inf,
     leituras abaixo do range mínimo de auto-reflexão e fora do alcance máximo de 2,0 m);
  2) Projeção polar -> cartesiana no referencial do LiDAR (lidar_link) e translação
     para o referencial do corpo do robô (base_link, offset x = +0,0081 m);
  3) Filtro de outliers espaciais isolados (remove pontos sem vizinho próximo);
  4) Segmentação / Agrupamento Euclidiano (clustering BFS com raio eps = 0,25 m)
     extraindo centróide, raio envolvente e distância mínima de cada obstáculo percebido;
  5) Transformação rígida SE(2) do referencial do corpo (base_link) para o referencial
     global (odom) para visualização e acúmulo da nuvem percebida;
  6) Empacotamento nativo em sensor_msgs/msg/PointCloud2 (x, y, z, intensity=cluster_id).
"""

from collections import deque
import math
import struct
import numpy as np

from sensor_msgs.msg import PointCloud2, PointField


LIDAR_OFFSET_X_M = 0.008059


def filter_and_project_lidar(
    raw_ranges,
    angle_min: float,
    angle_inc: float,
    range_min: float = 0.12,
    max_range: float = 2.0,
    outlier_radius: float = 0.28,
):
    """
    Valida, filtra e projeta as leituras brutas de um LaserScan para uma nuvem de
    pontos 2D no referencial `base_link`.

    Retorna dicionário com:
      - raw_ranges: vetor bruto completo (N,)
      - angles: ângulos de cada feixe [rad] (N,)
      - valid_mask: máscara booleana dos feixes válidos em [range_min, max_range - 0.01]
      - out_of_range_mask: máscara dos feixes inf ou > max_range - 0.01
      - invalid_mask: máscara dos feixes NaN ou < range_min
      - pts_valid_raw: pontos projetados antes do filtro de outliers (M, 2)
      - pts_filtered: pontos finais limpos no frame base_link (K, 2)
      - num_outliers_removed: quantidade de outliers isolados removidos
    """
    if raw_ranges is None or len(raw_ranges) == 0:
        empty = np.empty((0, 2), dtype=float)
        return {
            'raw_ranges': np.empty(0, dtype=float),
            'angles': np.empty(0, dtype=float),
            'valid_mask': np.empty(0, dtype=bool),
            'out_of_range_mask': np.empty(0, dtype=bool),
            'invalid_mask': np.empty(0, dtype=bool),
            'pts_valid_raw': empty,
            'pts_filtered': empty,
            'num_outliers_removed': 0,
        }

    r = np.asarray(raw_ranges, dtype=float)
    n = len(r)
    angles = angle_min + np.arange(n, dtype=float) * angle_inc

    is_finite = np.isfinite(r)
    valid_mask = is_finite & (r >= range_min) & (r <= max_range - 0.01)
    invalid_mask = np.isnan(r) | (is_finite & (r < range_min))
    out_of_range_mask = (~valid_mask) & (~invalid_mask)

    if not np.any(valid_mask):
        empty = np.empty((0, 2), dtype=float)
        return {
            'raw_ranges': r,
            'angles': angles,
            'valid_mask': valid_mask,
            'out_of_range_mask': out_of_range_mask,
            'invalid_mask': invalid_mask,
            'pts_valid_raw': empty,
            'pts_filtered': empty,
            'num_outliers_removed': 0,
        }

    rv = r[valid_mask]
    av = angles[valid_mask]

    # Projeção polar -> cartesiana no frame lidar_link + translação para base_link
    px = LIDAR_OFFSET_X_M + rv * np.cos(av)
    py = rv * np.sin(av)
    pts_valid = np.column_stack((px, py))

    # Filtro de outliers isolados (exige ao menos 1 vizinho dentro de outlier_radius)
    if len(pts_valid) >= 3:
        diff = pts_valid[:, None, :] - pts_valid[None, :, :]
        dist_mat = np.hypot(diff[:, :, 0], diff[:, :, 1])
        np.fill_diagonal(dist_mat, np.inf)
        min_nbr = np.min(dist_mat, axis=1)
        inlier_mask = min_nbr <= outlier_radius
        pts_filtered = pts_valid[inlier_mask]
        num_outliers = int(np.sum(~inlier_mask))
    else:
        pts_filtered = pts_valid
        num_outliers = 0

    return {
        'raw_ranges': r,
        'angles': angles,
        'valid_mask': valid_mask,
        'out_of_range_mask': out_of_range_mask,
        'invalid_mask': invalid_mask,
        'pts_valid_raw': pts_valid,
        'pts_filtered': pts_filtered,
        'num_outliers_removed': num_outliers,
    }


def cluster_pointcloud(pts_body: np.ndarray, eps: float = 0.25, min_pts: int = 3):
    """
    Agrupamento Euclidiano (clustering por conectividade em grafo de vizinhança de raio eps)
    sobre a nuvem de pontos 2D filtrada no referencial `base_link`.

    Retorna:
      - labels: array (N,) com ID do cluster (0, 1, ...) ou -1 para ruído/micro-grupo;
      - clusters: lista de dicionários ordenados por distância mínima ao robô:
          {id, count, centroid_xy, radius, min_dist, closest_xy, angle_rad}
    """
    n = len(pts_body)
    if n == 0:
        return np.empty(0, dtype=np.int32), []

    diff = pts_body[:, None, :] - pts_body[None, :, :]
    dist_mat = np.hypot(diff[:, :, 0], diff[:, :, 1])

    labels = np.full(n, -1, dtype=np.int32)
    visited = np.zeros(n, dtype=bool)
    clusters = []
    cid = 0

    for i in range(n):
        if visited[i]:
            continue
        visited[i] = True
        comp = [i]
        q = deque([i])
        while q:
            u = q.popleft()
            nbrs = np.where((dist_mat[u] <= eps) & (~visited))[0]
            for v in nbrs.tolist():
                visited[v] = True
                comp.append(v)
                q.append(v)

        if len(comp) >= min_pts:
            idx_arr = np.asarray(comp, dtype=int)
            labels[idx_arr] = cid
            c_pts = pts_body[idx_arr]
            centroid = np.mean(c_pts, axis=0)
            rad = float(np.max(np.hypot(c_pts[:, 0] - centroid[0], c_pts[:, 1] - centroid[1])))
            dists = np.hypot(c_pts[:, 0], c_pts[:, 1])
            imin = int(np.argmin(dists))
            closest = c_pts[imin]
            clusters.append({
                'id': cid,
                'count': int(len(comp)),
                'centroid_xy': [round(float(centroid[0]), 4), round(float(centroid[1]), 4)],
                'radius': round(max(0.05, rad), 4),
                'min_dist': round(float(dists[imin]), 4),
                'closest_xy': [round(float(closest[0]), 4), round(float(closest[1]), 4)],
                'angle_rad': round(math.atan2(float(closest[1]), float(closest[0])), 4),
            })
            cid += 1

    clusters.sort(key=lambda item: item['min_dist'])
    return labels, clusters


def fuse_ultrasonic_points(
    pts_lidar: np.ndarray,
    u_front: float,
    u_left: float,
    u_right: float,
    ultra_max_range: float = 1.5,
) -> np.ndarray:
    """
    Funde leituras válidas dos 3 sensores ultrassônicos frontais na nuvem local 2D
    para proteção redundante em curtas distâncias.
    """
    extra_x = []
    extra_y = []

    if math.isfinite(u_front) and 0.02 <= u_front < ultra_max_range - 0.02:
        for ang in (-0.08, 0.0, 0.08):
            extra_x.append(0.157 + u_front * math.cos(ang))
            extra_y.append(0.000 + u_front * math.sin(ang))

    if math.isfinite(u_left) and 0.02 <= u_left < ultra_max_range - 0.02:
        base_ang = math.pi / 4.0
        for da in (-0.08, 0.0, 0.08):
            ang = base_ang + da
            extra_x.append(0.141 + u_left * math.cos(ang))
            extra_y.append(0.059 + u_left * math.sin(ang))

    if math.isfinite(u_right) and 0.02 <= u_right < ultra_max_range - 0.02:
        base_ang = -math.pi / 4.0
        for da in (-0.08, 0.0, 0.08):
            ang = base_ang + da
            extra_x.append(0.141 + u_right * math.cos(ang))
            extra_y.append(-0.059 + u_right * math.sin(ang))

    if not extra_x:
        return pts_lidar
    extra = np.column_stack((extra_x, extra_y))
    if len(pts_lidar) == 0:
        return extra
    return np.vstack((pts_lidar, extra))


def transform_body_to_world(pts_body: np.ndarray, x: float, y: float, yaw: float) -> np.ndarray:
    """Transformação rígida SE(2) do referencial do corpo (base_link) para o mundo (odom)."""
    if len(pts_body) == 0:
        return np.empty((0, 2), dtype=float)
    c = math.cos(yaw)
    s = math.sin(yaw)
    wx = x + c * pts_body[:, 0] - s * pts_body[:, 1]
    wy = y + s * pts_body[:, 0] + c * pts_body[:, 1]
    return np.column_stack((wx, wy))


def build_pointcloud2_msg(pts_xy: np.ndarray, labels, frame_id: str, stamp) -> PointCloud2:
    """
    Constrói uma mensagem padrão `sensor_msgs/msg/PointCloud2` com campos
    (x, y, z, intensity) em float32 little-endian, onde intensity = cluster_id + 1.
    """
    msg = PointCloud2()
    msg.header.stamp = stamp
    msg.header.frame_id = frame_id
    msg.height = 1
    msg.width = int(len(pts_xy))
    msg.is_bigendian = False
    msg.is_dense = True
    msg.fields = [
        PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
        PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1),
        PointField(name='z', offset=8, datatype=PointField.FLOAT32, count=1),
        PointField(name='intensity', offset=12, datatype=PointField.FLOAT32, count=1),
    ]
    msg.point_step = 16
    msg.row_step = msg.point_step * msg.width

    if msg.width == 0:
        msg.data = b''
        return msg

    buf = bytearray(msg.row_step)
    z_val = 0.11
    for i in range(msg.width):
        inten = float(labels[i] + 1) if labels is not None and i < len(labels) else 1.0
        struct.pack_into('<ffff', buf, i * 16, float(pts_xy[i, 0]), float(pts_xy[i, 1]), z_val, inten)
    msg.data = bytes(buf)
    return msg
