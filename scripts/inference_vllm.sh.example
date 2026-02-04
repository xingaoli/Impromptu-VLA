
export DISABLE_VERSION_CHECK=1

python train/inference_scripts/vllm_infer.py \
  --model_name_or_path ckpts/ImpromptuVLAModel/3B_AD_finetune \
  --dataset test_b2d_one_scenario \
  --save_name output/inference/trajs/test_b2d_one_scenario_AD_finetune.jsonl \
  --template qwen2_vl \
  --pipeline_parallel_size 1