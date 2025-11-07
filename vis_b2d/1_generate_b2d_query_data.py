import json
import pickle
import numpy as np

def convert_status(status, can_bus) -> str:
    acc_x, acc_y = round(can_bus[10], 2), round(can_bus[11], 2)
    vel_x, vel_y = round(can_bus[7], 2), round(can_bus[8], 2)
    steering_angle = round(status[8], 2)
    return f"Acceleration: X {acc_x}, Y {acc_y} m/s^2, Velocity: X {vel_x}, Steering angle: {steering_angle} (positive: left turn, negative: right turn)"

query_prefix =  "You are an autonomous driving agent. You have access to a front view camera image of a vehicle <image>. Your task is to do your best to predict future waypoints for the vehicle over the next 3 timesteps, given the vehicle's intent inferred from the images. \
Provided are the previous ego vehicle status recorded over the last 0.0 seconds (at 0.5-second intervals). This includes the x and y coordinates of the ego vehicle. Positive x means forward direction while positive y means leftwards. The data is presented in the format [x, y]: "

answer_prefix = "<PLANNING>Predicted future movement details for the next 3 seconds (sampled at 0.5-second intervals), including BEV location in x and y directions (in meters). Positive x means forward direction while positive y means leftwards. The output is formatted as [x, y]: {}</PLANNING>"

b2d_infos = pickle.load(open("b2d_infos_val_vis_format_w_id.pkl", "rb"))

b2d_query_data = []

for i, v in enumerate(b2d_infos):

    # history cumsum
    ego_his_trajs = -v['ego_his_trajs']
    ego_his_trajs = ego_his_trajs[::-1].cumsum(axis=0)
    ego_his_trajs = ego_his_trajs[::-1]
    # future cumsum
    ego_fut_trajs = v['ego_fut_trajs'].cumsum(axis=0)

    # let x to forward
    x, y = ego_his_trajs[:, 0], ego_his_trajs[:, 1]
    ego_his_trajs = np.stack([y, -x]).transpose(1, 0)

    x, y = ego_fut_trajs[:, 0], ego_fut_trajs[:, 1]
    ego_fut_trajs = np.stack([y, -x]).transpose(1, 0)

    query = query_prefix
    # for j in range(len(ego_his_trajs)):
    #     query += f"(t-{1 - j * 0.5}s) [{round(float(ego_his_trajs[j][0]), 2)}, {round(float(ego_his_trajs[j][1]), 2)}], {convert_status(v['ego_lcf_feat'], v['can_bus'])}"
    #     query += ", "

    query += f"(t-0.0s) [0.0, 0.0], {convert_status(v['ego_lcf_feat'], v['can_bus'])}"
    query += "\n"

    fut_trajs_str = ""
    for i in range(len(ego_fut_trajs)):
        fut_trajs_str += f"[{round(float(ego_fut_trajs[i][0]), 2)}, {round(float(ego_fut_trajs[i][1]), 2)}]"
        if i != len(ego_fut_trajs) - 1:
            fut_trajs_str += ", "

    answer = answer_prefix.format(fut_trajs_str)

    messages = [{"role": "user",
                 "content": query},
                {"role": "assistant",
                 "content": answer}]

    input_info = {"id": v["sample_token"],
                  "images": "bench2drive/" + v['sensors']['CAM_FRONT']['data_path'],
                  "messages": messages}

    b2d_query_data.append(input_info)

with open("test_b2d_one_scenario.json", "w") as f:
    json.dump(b2d_query_data, f, indent=4)