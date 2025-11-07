import json
import os

nuscenes_trajs_train = json.load(open('data/nuscenes/nuscenes_train.json', 'r'))
nuscenes_trajs_test = json.load(open('data/nuscenes/nuscenes_test.json', 'r'))

extra_trajs_train = []
count = 0
for nuscenes_trajs_train_sample in nuscenes_trajs_train:
    if nuscenes_trajs_train_sample['images'][0] not in extra_trajs_train:
        extra_trajs_train.append(nuscenes_trajs_train_sample['images'][0])
    else:
        pass
        # print(nuscenes_trajs_train_sample['images'])

extra_trajs_test = []
for nuscenes_trajs_test_sample in nuscenes_trajs_test:
    if nuscenes_trajs_test_sample['images'][0] not in extra_trajs_test:
        extra_trajs_test.append(nuscenes_trajs_test_sample['images'][0])
    else:
        pass
        # print(nuscenes_trajs_test_sample['images'])

root = 'data/ImpromptuData'
impromptu_nuscenes_trajs_answer_files = []
for dataset in sorted(os.listdir(root)):
    print(f"Processing {dataset}...")
    if dataset == "0_nuScenes":
        dataset_path = os.path.join(root, dataset)
        for tar_file in sorted(os.listdir(dataset_path)):
            tar_file_path = os.path.join(dataset_path, tar_file)
            for file in sorted(os.listdir(tar_file_path)):
                if 'q7_answer.txt' in file:
                    # print(f"Processing {file}...")
                    try:
                        with open(os.path.join(tar_file_path, file), 'r', encoding='utf-8') as f:
                            first_line = f.readline()
                            if len(first_line) != 0:
                                # print(os.path.join(tar_file_path, file))
                                impromptu_nuscenes_trajs_answer_files.append(os.path.join(tar_file_path, file))
                    except:
                        raise "error"

cnt1 = 0
cnt2 = 0
for impromptu_answer_file_path in impromptu_nuscenes_trajs_answer_files:
    prefix = impromptu_answer_file_path.split('.')[0]
    original_img_path = prefix + '.original_image_paths.txt'
    with open(original_img_path, 'r', encoding='utf-8') as f:
        first_line = f.readline().strip()
        original_img_file_path = first_line.split(':')[1].strip()
        if original_img_file_path in extra_trajs_train:
            cnt1+=1
            print(impromptu_answer_file_path)
            print(original_img_file_path)
            break
        if original_img_file_path in extra_trajs_test:
            cnt2+=1
            # print(original_img_file_path)

print(cnt1, cnt2)

with open('data/ImpromptuData/0_nuScenes/nuScenes_train_shard_0000/nuScences_17_272.q7_question.txt', 'r', encoding='utf-8') as f:
    first_line = f.readline().strip()
    print(first_line)

print('----------------------------')
with open('data/ImpromptuData/0_nuScenes/nuScenes_train_shard_0000/nuScences_17_272.q7_answer.txt', 'r', encoding='utf-8') as f:
    first_line = f.readline().strip()
    print(first_line)


print('----------------------------')

for nuscenes_trajs_train_sample in nuscenes_trajs_train:
    if nuscenes_trajs_train_sample['images'][0] == "nuscenes/samples/CAM_FRONT/n015-2018-07-18-11-07-57+0800__CAM_FRONT__1531883531412477.jpg":
        print(nuscenes_trajs_train_sample)
    else:
        pass
        # print(nuscenes_trajs_train_sample['images'])