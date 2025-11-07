import json
import time
import os
import numpy as np
from nuscenes.nuscenes import NuScenes
from pyquaternion import Quaternion
from nuscenes.map_expansion.map_api import NuScenesMap
from shapely.geometry import Polygon
import matplotlib.pyplot as plt
import random
import re
import torch
import traceback
import pickle

# parse the matches into a list of tuples
def trajs_str_to_trajs(trajs_str, mode):
    try:
        trajs_str = trajs_str[trajs_str.find("<PLANNING>") + len("<PLANNING>"):trajs_str.find("</PLANNING>")]
        
        # use regex to extract the trajectory points
        pattern = r'\[([^\]]+)\]'
        matches = re.findall(pattern, trajs_str)

        if 'displacement, theta' in matches:
            matches.remove('displacement, theta')
            
        if 'dx, dy' in matches:
            matches.remove('dx, dy')
            
        if 'distance, curvature' in matches:
            matches.remove('distance, curvature')
            
        if 'distance, polar angle' in matches:
            matches.remove('distance, polar angle')
        
        if 'x, y' in matches:
            matches.remove('x, y')
        
        traj_reps = []
        for match in matches:
            point = tuple(map(float, match.split(',')))
            traj_reps.append(point)
        traj_reps = torch.tensor(np.array(traj_reps))[:6, :2]

        if mode == "dist-dtheta":
            # if there are 'displacement and theta in matches, drop them
            vel, dtheta = traj_reps[:, 0], traj_reps[:, 1]
            trajs = compute_vel_dtheta_to_traj(vel, dtheta,)  # after cumsum, [6, 2]
        elif mode == "dist-theta":
            dist, theta = traj_reps[:, 0], traj_reps[:, 1]
            trajs = compute_vel_theta_to_traj(dist, theta)
            
        elif mode == "dist-curvature":
            dist, curvature = traj_reps[:, 0], traj_reps[:, 1] / 100
            trajs = compute_vel_curvature_to_traj(dist, curvature)
        
        elif mode == "polar":
            dist, angle = traj_reps[:, 0], traj_reps[:, 1]
            trajs = compute_polar_to_traj(dist, angle)
            
        elif mode == "dx-dy":
            dx, dy = traj_reps[:, 0], traj_reps[:, 1]
            trajs = compute_dx_dy_to_traj(dx, dy)
        
        elif mode == 'x-y':
            forward, leftward = traj_reps[:, 0], traj_reps[:, 1]
            trajs = torch.concatenate([-leftward[..., None], forward[..., None]], dim=-1)  # [6, 2]
            # 这里和之前处理prompt时对齐，需要把预测出来的轨迹坐标再转回标准lidar坐标系下表示
      
        else:
            raise NotImplementedError(f"Mode {self.mode} not implemented.")
        
        # if < 6 points, pad last point
        if trajs.shape[0] < 6:
            pad = trajs[-1:, :].repeat(6 - trajs.shape[0], 1)
            trajs = torch.cat([trajs, pad], dim=0)
        
        trajs = trajs[None, ...]  # [1, 6, 2]
        trajs = torch.tensor(trajs)
        
    except:
        trajs = torch.zeros(1, 6, 2)
        traceback.print_exc()
        print(f"Error parsing trajectory: {trajs_str}")
    return trajs

def draw_traj_on_map_patch(scene_token, frame_token, traj_offset, nusc, map_folder, seconds=3.0, freq=2.0):

    sample = nusc.get('sample', frame_token)
    lidar_sd = nusc.get('sample_data', sample['data']['LIDAR_TOP'])
    ego_pose = nusc.get('ego_pose', lidar_sd['ego_pose_token'])
    calib_lidar = nusc.get('calibrated_sensor', lidar_sd['calibrated_sensor_token'])

    ego2global_t = np.array(ego_pose['translation'])
    ego2global_r = Quaternion(ego_pose['rotation'])
    lidar2ego_t = np.array(calib_lidar['translation'])
    lidar2ego_r = Quaternion(calib_lidar['rotation'])

    lidar2global_t = ego2global_t + ego2global_r.rotate(lidar2ego_t)
    lidar2global_r = ego2global_r * lidar2ego_r

    # traj_offset -> global traj
    traj_offset = np.array(traj_offset).cumsum(axis=0)
    abs_pos = [lidar2global_t[:2]]
    for step in traj_offset:
        cur = np.array([step[0], step[1], 0.0])
        pt_global = lidar2global_t + lidar2global_r.rotate(cur)
        abs_pos.append(pt_global[:2])
    abs_pos = np.array(abs_pos)

    # 获取 ground truth ego pose 轨迹（每 0.5 秒 = 2Hz）
    timestamps = []
    sample_cur = sample
    gt_traj = np.zeros((int(seconds * freq) + 1, 2))
    for i in range(int(seconds * freq) + 1):
        lidar_sd_gt = nusc.get('sample_data', sample_cur['data']['LIDAR_TOP'])
        ego_pose_gt = nusc.get('ego_pose', lidar_sd_gt['ego_pose_token'])
        calib_sensor_gt = nusc.get('calibrated_sensor', lidar_sd_gt['calibrated_sensor_token'])
        pos_gt = np.array(ego_pose_gt['translation']) + Quaternion(ego_pose_gt['rotation']).rotate(
            np.array(calib_sensor_gt['translation'])
        )
        gt_traj[i] = pos_gt[:2]
        timestamps.append(ego_pose_gt['timestamp'])  # 微秒数
        if sample_cur['next'] == '':
            gt_traj[i+1:] = gt_traj[i]
            break
        sample_cur = nusc.get('sample', sample_cur['next'])

    # 打印时间间隔检查
    print("timestamp(ms):", [(ts - timestamps[0]) / 1e3 for ts in timestamps])
    print("time length(s):", (timestamps[-1] - timestamps[0]) / 1e6)
    # 地图渲染
    map_name = nusc.get('log', nusc.get('scene', sample['scene_token'])['log_token'])['location']
    nusc_map = NuScenesMap(dataroot=map_folder, map_name=map_name)
    center = abs_pos[0]
    patch_radius = 10
    xmin, ymin = center[0] - patch_radius, center[1] - patch_radius
    xmax, ymax = center[0] + patch_radius, center[1] + patch_radius
    patch_polygon = Polygon([[xmin, ymin], [xmax, ymin], [xmax, ymax], [xmin, ymax]])

    fig, ax = plt.subplots(figsize=(10, 10))
    for layer_name in ['road_segment', 'lane', 'road_block']:
        records = getattr(nusc_map, layer_name)
        for record in records:
            if record['polygon_token'] == '':
                continue
            polygon = nusc_map.extract_polygon(record['polygon_token'])
            if polygon.intersects(patch_polygon):
                x, y = polygon.exterior.xy
                ax.plot(x, y, linewidth=1, alpha=0.6, color='black')


    # 红线：预测轨迹
    ax.plot(abs_pos[:, 0], abs_pos[:, 1], color='red', linewidth=2, label='Pred')

    # 蓝点：真实轨迹
    ax.plot(gt_traj[:, 0], gt_traj[:, 1], color='blue', linestyle='--', label='GT')

    ax.set_title(f"scene token: {scene_token[:6]} sample token: {frame_token[:6]}")
    ax.legend()
    ax.axis('off')
    plt.axis('equal')
    plt.grid(False)
    fig.canvas.draw()
    plt.tight_layout()
    # plt.show()
    save_name = frame_token
    save_dir = 'output/vis/0820-2'
    os.makedirs(save_dir, exist_ok=True)
    plt.savefig(
        f'{save_dir}/{save_name}.png',
        dpi=300,
        bbox_inches='tight',
        transparent=True,
        facecolor='white'
    )
    plt.close(fig)

def draw_traj_on_map_patch_with_gt_trajs(scene_token, frame_token, traj_offset, nusc, map_folder, label_trajs, seconds=3.0, freq=2.0):

    sample = nusc.get('sample', frame_token)
    lidar_sd = nusc.get('sample_data', sample['data']['LIDAR_TOP'])
    ego_pose = nusc.get('ego_pose', lidar_sd['ego_pose_token'])
    calib_lidar = nusc.get('calibrated_sensor', lidar_sd['calibrated_sensor_token'])

    ego2global_t = np.array(ego_pose['translation'])
    ego2global_r = Quaternion(ego_pose['rotation'])
    lidar2ego_t = np.array(calib_lidar['translation'])
    lidar2ego_r = Quaternion(calib_lidar['rotation'])

    lidar2global_t = ego2global_t + ego2global_r.rotate(lidar2ego_t)
    lidar2global_r = ego2global_r * lidar2ego_r

    # traj_offset -> global traj
    # traj_offset = np.array(traj_offset).cumsum(axis=0)
    traj_offset = traj_offset[0]
    label_offset = label_trajs[0]

    abs_pos = [lidar2global_t[:2]]
    for step in traj_offset:
        cur = np.array([step[0], step[1], 0.0])
        pt_global = lidar2global_t + lidar2global_r.rotate(cur)
        abs_pos.append(pt_global[:2])
    abs_pos = np.array(abs_pos)

    label_pos = [lidar2global_t[:2]]
    for step in label_offset:
        cur = np.array([step[0], step[1], 0.0])
        pt_global = lidar2global_t + lidar2global_r.rotate(cur)
        label_pos.append(pt_global[:2])
    label_pos = np.array(label_pos)

    # 获取 ground truth ego pose 轨迹（每 0.5 秒 = 2Hz）
    timestamps = []
    sample_cur = sample
    gt_traj = np.zeros((int(seconds * freq) + 1, 2))
    for i in range(int(seconds * freq) + 1):
        lidar_sd_gt = nusc.get('sample_data', sample_cur['data']['LIDAR_TOP'])
        ego_pose_gt = nusc.get('ego_pose', lidar_sd_gt['ego_pose_token'])
        calib_sensor_gt = nusc.get('calibrated_sensor', lidar_sd_gt['calibrated_sensor_token'])
        pos_gt = np.array(ego_pose_gt['translation']) + Quaternion(ego_pose_gt['rotation']).rotate(
            np.array(calib_sensor_gt['translation'])
        )
        gt_traj[i] = pos_gt[:2]
        timestamps.append(ego_pose_gt['timestamp'])  # 微秒数
        if sample_cur['next'] == '':
            gt_traj[i+1:] = gt_traj[i]
            break
        sample_cur = nusc.get('sample', sample_cur['next'])

    # 打印时间间隔检查
    print("timestamp(ms):", [(ts - timestamps[0]) / 1e3 for ts in timestamps])
    print("time length(s):", (timestamps[-1] - timestamps[0]) / 1e6)
    # 地图渲染
    map_name = nusc.get('log', nusc.get('scene', sample['scene_token'])['log_token'])['location']
    nusc_map = NuScenesMap(dataroot=map_folder, map_name=map_name)
    center = abs_pos[0]

    # print(f"Map name: {map_name}")
    # print(f"Center coordinates: {center}")
    # print(f"Center type: {type(center)}, shape: {getattr(center, 'shape', 'No shape')}")
    # print(f"Map bounds: {nusc_map.bounds}")

    patch_radius = 10
    xmin, ymin = max(0, center[0] - patch_radius), max(0, center[1] - patch_radius)
    xmax, ymax = center[0] + patch_radius, center[1] + patch_radius
    patch_polygon = Polygon([[xmin, ymin], [xmax, ymin], [xmax, ymax], [xmin, ymax]])

    fig, ax = plt.subplots(figsize=(10, 10))
    for layer_name in ['road_segment', 'lane']:
        records = getattr(nusc_map, layer_name)
        for record in records:
            if record['polygon_token'] == '':
                continue
            polygon = nusc_map.extract_polygon(record['polygon_token'])
            if polygon.intersects(patch_polygon):
                x, y = polygon.exterior.xy
                ax.plot(x, y, linewidth=1, alpha=0.6, color='black')


    # 红线：真实轨迹
    ax.plot(gt_traj[:, 0], gt_traj[:, 1], color='red', linewidth=2, label='GT')
    # label trajs
    # ax.plot(label_pos[:, 0], label_pos[:, 1], color='red', linewidth=2, label='GT')

    # 蓝点：预测轨迹
    ax.plot(abs_pos[:, 0], abs_pos[:, 1], color='blue', linestyle='--', label='Pred')

    ax.set_title(f"scene token: {scene_token[:6]} sample token: {frame_token[:6]}")
    ax.legend()
    ax.axis('off')
    plt.axis('equal')
    plt.grid(False)
    fig.canvas.draw()
    plt.tight_layout()
    # plt.show()
    save_name = frame_token
    save_dir = '/home/xingao/code/Impromptu-VLA/output/vis/1106-2'
    os.makedirs(save_dir, exist_ok=True)
    plt.savefig(
        f'{save_dir}/{save_name}.png',
        dpi=300,
        bbox_inches='tight',
        transparent=True,
        facecolor='white'
    )
    plt.close(fig)

def add_nuscenes_token_to_impromptu_pred(pred_data, impromptu_infos):
    impromptu_data = []
    for p, i in zip(pred_data, impromptu_infos):
        pred_trajs = trajs_str_to_trajs(p['predict'], "x-y")
        gt_trajs = trajs_str_to_trajs(p['label'], "x-y")
        scene_token = i['scene_token']
        frame_token = i['token']
        impromptu_data.append({"pred_trajs": pred_trajs, "gt_trajs": gt_trajs, "scene_token": scene_token, "frame_token": frame_token})

    return impromptu_data

# 设置路径
impromptu_result_path = "/home/xingao/code/Impromptu-VLA/output/inference/trajs/test50_AD_finetune.jsonl"
impromptu_info_path = "/home/xingao/code/Impromptu-VLA/data_qa_generate/data_engine/data_storage/cached_responses/nuscenes_infos_val50.pkl"
nusc_root = "/home/xingao/code/Impromptu-VLA/data_qa_generate/data_engine/data_storage/external_datasets/nuscenes"
map_folder = "/home/xingao/code/Impromptu-VLA/data_qa_generate/data_engine/data_storage/external_datasets/nuscenes"
nusc = NuScenes(version='v1.0-trainval', dataroot=nusc_root)

# 加载 .jsonl
pred_data = []
with open(impromptu_result_path, "r", encoding="utf-8") as f:
    for line in f:
        if line.strip():
            pred_data.append(json.loads(line))

impromptu_infos = pickle.load(open(impromptu_info_path, 'rb'))

pred_data = add_nuscenes_token_to_impromptu_pred(pred_data, impromptu_infos)


random.seed(0)

# pred_data = random.sample(pred_data, 5)

for i, data in enumerate(pred_data):
    draw_traj_on_map_patch_with_gt_trajs(data['scene_token'], data['frame_token'], data['pred_trajs'], nusc, map_folder, data['gt_trajs'])

