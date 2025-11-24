import json
import os
import random
import shutil
# os.chdir("..")
# print(os.curdir)

# trajs_train = json.load(open('data/ImpromptuData/json/train/q1.json', 'r'))
# images_name_list = [i['images'] for i in trajs_train]

# cnt_nusc = 0
# cnt_argo = 0
# cnt_idd = 0
# cnt_kitti = 0
# cnt_map = 0
# cnt_navsim = 0
# cnt_once = 0
# cnt_waymo = 0

# for i in images_name_list:
#     if "0_nuScenes" in i[0]:
#         cnt_nusc += 1
#     elif "argo" in i[0]:
#         cnt_argo += 1
#     elif "idd" in i[0]:
#         cnt_idd += 1
#     elif "map" in i[0]:
#         cnt_map += 1
#     elif "navsim" in i[0]:
#         cnt_navsim += 1
#     elif "once" in i[0]:
#         cnt_once += 1
#     elif "waymo" in i[0]:
#         cnt_waymo += 1

#     if "kit" in i[0]:
#         cnt_kitti += 1

# print(cnt_nusc, cnt_argo, cnt_idd, cnt_kitti, cnt_map, cnt_navsim, cnt_once, cnt_waymo)


root = 'data/ImpromptuData'
impromptu_nuscenes_trajs_answer_files = []
for dataset in sorted(os.listdir(root)):
    print(f"Processing {dataset}...")
    if dataset == "kitti":
        dataset_path = os.path.join(root, dataset)
        # for tar_file in sorted(os.listdir(dataset_path)):
        # tar_file_path = os.path.join(dataset_path, tar_file)
        for file in sorted(os.listdir(dataset_path)):
            if 'q7_answer.txt' in file:
                # print(f"Processing {file}...")
                try:
                    with open(os.path.join(dataset_path, file), 'r', encoding='utf-8') as f:
                        first_line = f.readline()
                        if len(first_line) != 0:
                            # print(os.path.join(tar_file_path, file))
                            impromptu_nuscenes_trajs_answer_files.append(os.path.join(dataset_path, file))
                except:
                    raise "error"

print(len(impromptu_nuscenes_trajs_answer_files))

for impromptu_answer_file_path in impromptu_nuscenes_trajs_answer_files:
    prefix = impromptu_answer_file_path.split('.')[0]
    original_img_path = prefix + '.original_image_paths.txt'
    with open(original_img_path, 'r', encoding='utf-8') as f:
        first_line = f.readline().strip()
        original_img_file_path = first_line.split(':')[0].strip()
    original_img_file_path = prefix + ".image02.jpg"
    if random.random() < 0.1:
        shutil.copy(original_img_file_path, "output/select_image")