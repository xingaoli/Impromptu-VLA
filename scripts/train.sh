export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1
export DISABLE_VERSION_CHECK=1
export CUDA_VISIBLE_DEVICES="0, 1"
llamafactory-cli train train/Qwen2_5-VL/example/3B_full_QA_train_bs8_b2_lora.yaml
