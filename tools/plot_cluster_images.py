import json
import matplotlib.pyplot as plt
import random
import os
import sys
import PIL.Image as Image
import numpy as np
# os.chdir("..")


def plot_images_vertical(image_paths, output_path="vertical_collage.png"):
    """
    将图片路径列表中的图片垂直排列在一张画布上

    参数:
    image_paths: 图片路径列表
    output_path: 输出图片的保存路径
    """
    # 如果图片数量超过8张，随机选择8张
    if len(image_paths) > 6:
        selected_paths = random.sample(image_paths, 6)
    else:
        selected_paths = image_paths

    num_images = len(selected_paths)

    # 如果没有图片，直接返回
    if num_images == 0:
        print("没有可用的图片")
        return

    print(f"将显示 {num_images} 张图片")

    # 替换为横排布局（2行4列）
    rows = 2
    cols = 3
    fig, axes = plt.subplots(rows, cols, figsize=(15, 8), constrained_layout=True)

    # 替换为展平axes数组
    axes = axes.flatten()

    # 替换为（因为现在axes是固定8个，但图片可能不足8张）
    for i, img_path in enumerate(selected_paths):
        ax = axes[i]
        try:
            # 检查文件是否存在
            if not os.path.exists(img_path):
                print(f"警告: 文件不存在 - {img_path}")
                continue

            with Image.open(img_path) as img_pil:
                img = np.array(img_pil)

            ax.imshow(img)
            ax.set_aspect('auto')
            # ax.set_title(f"image {i+1}", fontsize=12)
            ax.axis('off')  # 关闭坐标轴

        except Exception as e:
            print(f"加载图片时出错 {img_path}: {e}")
            # 显示错误信息
            ax.text(0.5, 0.5, f"无法加载图片\n{os.path.basename(img_path)}",
                   ha='center', va='center', transform=ax.transAxes, fontsize=10)
            ax.axis('off')

    # # 替换为（增加更多间距）
    # plt.tight_layout(pad=0.5)

    #  # ✅ 新增：精确控制子图间距
    # plt.subplots_adjust(hspace=0.05, wspace=0.05)

    # 隐藏多余的子图（如果图片不足8张）
    for i in range(len(selected_paths), rows * cols):
        axes[i].axis('off')

    # 保存图片
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"图片已保存到: {output_path}")

    # 显示图片
    # plt.show()

# 使用示例
if __name__ == "__main__":

    data = []
    with open("output/qa_generate/train_q5_subset4000.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))

    images_path_list = [data[i]['images'] for i in range(len(data))]
    merge_list = json.load(open("output/qa_generate/cluster_merge_list.json", "r"))

    for k, v in merge_list.items():
        sample_idx = random.sample(v, 6)
        images_path_sample_list = [images_path_list[i][0] for i in sample_idx]
        # 调用函数
        plot_images_vertical(images_path_sample_list, f"output/vis/1127-1/cluster_{k}_show.png")
        plt.close()