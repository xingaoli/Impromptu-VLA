import pickle
import json
import re
import numpy as np


# pred = pickle.load(open("../output/format_data/b2d_impromptu_pred.pkl", 'rb'))
# gt = pickle.load(open("../output/format_data/b2d_infos_val_vis_format_w_id.pkl", 'rb'))
#
# print()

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
        traj_reps = np.array(traj_reps)[:6, :2]

        if mode == "dist-dtheta":
            # if there are 'displacement and theta in matches, drop them
            vel, dtheta = traj_reps[:, 0], traj_reps[:, 1]
            trajs = compute_vel_dtheta_to_traj(vel, dtheta, )  # after cumsum, [6, 2]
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
            x, y = traj_reps[:, 0], traj_reps[:, 1]
            trajs = np.stack([-y, x]).transpose(1, 0)

        else:
            raise NotImplementedError(f"Mode {self.mode} not implemented.")

        # if < 6 points, pad last point
        if trajs.shape[0] < 6:
            pad = trajs[-1:, :].repeat(6 - trajs.shape[0], 1)
            trajs = torch.cat([trajs, pad], dim=0)

        trajs = trajs.reshape(1, 6, 2)

    except:
        trajs = torch.zeros(1, 6, 2)
        traceback.print_exc()
        print(f"Error parsing trajectory: {trajs_str}")
    return trajs

gt_data = pickle.load(open("../output/format_data/b2d_infos_val_vis_format_w_id.pkl", "rb"))
# 加载 .jsonl
b2d_pred_data = []
with open("../output/inference/trajs/test_b2d_one_scenario_AD_finetune.jsonl", "r", encoding="utf-8") as f:
    for line in f:
        if line.strip():
            b2d_pred_data.append(json.loads(line))

for i in range(len(gt_data)):
    assert b2d_pred_data[i]['id'] == gt_data[i]['sample_token']

    traj = trajs_str_to_trajs(b2d_pred_data[i]['predict'], 'x-y')[0]
    gt_data[i]['ego_fut_trajs'] = traj

with open("../output/format_data/b2d_impromptu_pred.pkl", 'wb') as f:
    pickle.dump(gt_data, f)