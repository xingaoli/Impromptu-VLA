export NCCL_P2P_DISABLE="1"
export NCCL_IB_DISABLE="1"
export CUDA_VISIBLE_DEVICES="0"
# export DISABLE_VERSION_CHECK="1"

python train/inference_scripts/vllm_infer.py \
  --model_name_or_path ckpts/ImpromptuVLAModel/7B_AD_finetune \
  --dataset nuscenes_test50 \
  --save_name output/inference/trajs/test50_AD_finetune.jsonl \
  --template qwen2_vl \
  --pipeline_parallel_size 1
