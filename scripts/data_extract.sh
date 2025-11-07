#!/bin/bash

WORK_DIR="/home/xingao/code/Impromptu-VLA/data/ImpromptuData/once"

cd "$WORK_DIR" || exit 1

echo "当前目录: $(pwd)"
echo "找到以下tar文件:"
ls *.tar

# 确认操作
read -p "确定要解压并删除这些文件吗？(y/N): " confirm
if [[ ! $confirm =~ ^[Yy]$ ]]; then
    echo "操作取消"
    exit 0
fi

# 逐个处理文件
for tar_file in *.tar; do
    if [[ -f "$tar_file" ]]; then
        echo "处理: $tar_file"

        # 解压并检查结果
        if tar -xf "$tar_file" && [ $? -eq 0 ]; then
            rm -f "$tar_file"
            echo "✅ 完成: $tar_file"
        else
            echo "❌ 失败: $tar_file"
        fi
    fi
done

echo "操作完成！"