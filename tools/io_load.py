import json

# 保存为 .jsonl
with open("results.jsonl", "w", encoding="utf-8") as f:
    for text, pred, label in zip(all_prompts, all_preds, all_labels):
        f.write(json.dumps({"prompt": text, "predict": pred, "label": label}, ensure_ascii=False) + "\n")

# 加载 .jsonl
data = []
with open("results.jsonl", "r", encoding="utf-8") as f:
    for line in f:
        if line.strip():
            data.append(json.loads(line))