## 目前这个项目做过的一些功能
1. 使用impromptu的nuscenes数据来训VLM模型
```shell
bash script/train.sh
```

2. 微调后的模型使用vllm或者sglang批量推理得到结果：
```shell
bash script/inference_vllm.sh
bash script/inference_sglang.sh
```

3. nuscenes上的推理结果用来测试轨迹生成的评价指标
```shell
bash script/eval_nuscenes_trajs.sh
```

4. 部署Qwen2.5-VL-72B-AWQ-4bit来提取高级语义标签
```shell
python tools/generate_semantic_category_vllm.py
```

5. 将生成结果进行聚类
```shell
# 这个文件在4070ti本地机器上
python tools/category_cluster.py
```

6. 使用impromptu模型去测试B2D的场景
```shell
# 这个功能的文件都在4070ti本地
# 1. 先根据b2d的信息生成符合impromptu的query数据（这里现在仅支持位置，不支持过去的速度和加速度等信息）
python vis_b2d/1_generate_b2d_query_data.py
# 2. 调用模型推理得到输出轨迹
bash vis_b2d/2_inference_vllm.sh
# 3. 把原来b2d pkl文件的gt traj更换为pred，方便拿来直接去可视化
python vis_b2d/3_replace_gt_traj_to_pred.py
```

## 还有一些待探索和实现的功能

1. 这个项目主要是提出了数据集，那关于数据集的生成在data_qa_generate下边有许多代码可以探索一下，现在直接就利用这些代码生成了最终用于训练的数据

2. data_qa_generate/data_engine/datasets下除了nuscenes的评测代码，其实还有一部分navsim的评测代码。这部分作者说可能运行不起来，但是navsim是一个很新的benchmark，有空可以研究下。

3. neuroncap_evaluation是一个闭环的评测，暂时不感兴趣。