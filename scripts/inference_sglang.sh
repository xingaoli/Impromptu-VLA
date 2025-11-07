export NCCL_P2P_DISABLE="1"
export NCCL_IB_DISABLE="1"
export CUDA_VISIBLE_DEVICES="1"

python train/inference_scripts/sglang_infer.py \
  --model_name_or_path ckpts/ImpromptuVLAModel/7B_AD \
  --dataset nuscenes_test500 \
  --save_name output/inference/trajs/test500_AD.json \
  --template qwen2_vl \
  --tensor_parallel_size 1 \
  --data_parallel_size 1 \
  --disable_cuda_graph False
