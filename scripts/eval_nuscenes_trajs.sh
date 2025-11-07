
cd data_qa_generate/

python -m data_engine.datasets.nuscenes.scripts.evaluation_nuscenes \
    --mode x-y \
    --jsonl_file ../output/inference/trajs/test_AD_finetune.jsonl  \
    --output_file ../output/metrics/trajs/test_AD_finetune.json