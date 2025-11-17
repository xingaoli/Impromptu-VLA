import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
import umap
import hdbscan
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import warnings
import json
import random
import copy

# 方法2：指定具体字体文件
plt.rcParams['font.sans-serif'].insert(0, "AR PL UMing CN")
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
warnings.filterwarnings('ignore')


class SemanticCategoryCluster:
    def __init__(self, model_name='all-MiniLM-L6-v2'):
        self.model = SentenceTransformer(model_name)
        self.embeddings = None
        self.clusterer = None
        self.umap_embeddings = None

    def encode_categories(self, categories):
        print("正在生成语义向量...")
        self.embeddings = self.model.encode(categories,
                                            show_progress_bar=True,
                                            convert_to_tensor=False)
        self.categories = categories
        return self.embeddings

    def reduce_dimensionality(self, n_neighbors=15, min_dist=0.1, n_components=5):
        print("正在降维...")
        n_neighbors = min(n_neighbors, len(self.categories) - 1)

        umap_reducer = umap.UMAP(
            n_neighbors=n_neighbors,
            min_dist=min_dist,
            n_components=min(n_components, len(self.categories) - 1),
            metric='cosine',
            random_state=42
        )
        self.umap_embeddings = umap_reducer.fit_transform(self.embeddings)
        return self.umap_embeddings

    def perform_clustering(self, min_cluster_size=2, min_samples=1):
        print("正在进行语义聚类...")
        n_samples = len(self.umap_embeddings)

        # 自动计算合理参数
        min_cluster_size = max(5, n_samples // 100)  # 样本数的1%或至少10个
        min_samples = max(2, min_cluster_size // 3)  # 最小簇大小的1/3

        print(f"样本数量: {n_samples}")
        print(f"自动设置 min_cluster_size: {min_cluster_size}")
        print(f"自动设置 min_samples: {min_samples}")

        self.clusterer = hdbscan.HDBSCAN(
            min_cluster_size=min_cluster_size,
            min_samples=min_samples,
            metric='euclidean',
            cluster_selection_method='eom'
        )
        self.cluster_labels = self.clusterer.fit_predict(self.umap_embeddings)

        self._analyze_clustering_results()

        return self.cluster_labels

    def _analyze_clustering_results(self):
        """分析聚类结果质量"""
        unique_labels = set(self.cluster_labels)
        n_clusters = len(unique_labels) - (1 if -1 in unique_labels else 0)
        n_noise = np.sum(self.cluster_labels == -1)

        print(f"\n=== 聚类结果分析 ===")
        print(f"总样本数: {len(self.cluster_labels)}")
        print(f"聚类数量: {n_clusters}")
        print(f"噪声点数量: {n_noise} ({n_noise / len(self.cluster_labels) * 100:.1f}%)")

        # 统计簇大小分布
        cluster_sizes = []
        for label in unique_labels:
            if label != -1:
                size = np.sum(self.cluster_labels == label)
                cluster_sizes.append(size)

        if cluster_sizes:
            print(f"簇大小统计: 最小{min(cluster_sizes)}, 最大{max(cluster_sizes)}, 平均{np.mean(cluster_sizes):.1f}")

    def _generate_cluster_categories_text(self, unique_labels):
        """
        生成每个簇的类别信息文本
        """
        text_str = "各簇主要类别:\n\n"

        # 过滤掉噪声点
        valid_labels = [label for label in unique_labels if label != -1]

        # 如果簇数量超过30，只取前30个
        if len(valid_labels) > 30:
            valid_labels = valid_labels[:30]
            text_str += f"(显示前30个簇，共{len(unique_labels) - 1}个簇)\n\n"

        for label in sorted(valid_labels):
            # 获取该簇的所有样本索引
            cluster_indices = np.where(self.cluster_labels == label)[0]

            if len(cluster_indices) == 0:
                continue

            # 从该簇中随机选择几个类别作为代表（避免显示太多）
            cluster_categories = []
            for idx in cluster_indices:
                if idx < len(self.categories):
                    cluster_categories.append(self.categories[idx])

            # 去重并选择代表性类别
            unique_cluster_categories = list(set(cluster_categories))

            # 如果类别太多，只显示前几个
            if len(unique_cluster_categories) > 3:
                display_categories = unique_cluster_categories[:3]
                remaining = len(unique_cluster_categories) - 3
                display_text = ", ".join(display_categories) + f" ...等{remaining}个类别"
            else:
                display_text = ", ".join(unique_cluster_categories)

            # 截断过长的文本
            if len(display_text) > 50:
                display_text = display_text[:47] + "..."

            text_str += f"簇 {label}:\n{display_text}\n\n"

        # 如果有噪声点，也显示一些噪声点的类别
        if -1 in unique_labels:
            noise_indices = np.where(self.cluster_labels == -1)[0]
            if len(noise_indices) > 0:
                # 从噪声点中随机取几个类别
                noise_categories = []
                for idx in noise_indices[:5]:  # 只取前5个
                    if idx < len(self.categories):
                        noise_categories.append(self.categories[idx])

                if noise_categories:
                    unique_noise_categories = list(set(noise_categories))
                    display_noise = ", ".join(unique_noise_categories[:3])
                    if len(unique_noise_categories) > 3:
                        display_noise += f" ...等{len(unique_noise_categories) - 3}个类别"

                    text_str += f"\n噪声点示例:\n{display_noise}"

        return text_str

    def visualize_clusters(self, save_path=None):
        """
        修复后的可视化函数
        """
        if self.umap_embeddings is None:
            raise ValueError("请先执行降维")

        n_samples = len(self.umap_embeddings)
        print(f"正在可视化 {n_samples} 个样本...")

        # 动态选择降维方法
        if n_samples < 5:
            print("样本数量太少，使用原始坐标进行可视化")
            vis_embeddings = self.umap_embeddings[:, :2]  # 取前两个维度
        else:
            # 根据样本数量动态调整perplexity
            if n_samples < 100:
                perplexity = min(30, max(5, n_samples // 3))
            elif n_samples < 1000:
                perplexity = 30  # 标准值
            elif n_samples < 10000:
                perplexity = 50  # 4000样本
            else:
                perplexity = 100  # 较大数据集使用更大的perplexity

            print(f"使用t-SNE进行最终可视化，perplexity={perplexity}")

            try:
                tsne = TSNE(n_components=2, random_state=42, perplexity=perplexity,
                            max_iter=1000, learning_rate='auto')  # 增加迭代次数
                vis_embeddings = tsne.fit_transform(self.umap_embeddings)
            except Exception as e:
                print(f"t-SNE失败: {e}，使用PCA")
                pca = PCA(n_components=2, random_state=42)
                vis_embeddings = pca.fit_transform(self.umap_embeddings)

        # 创建更大的画布来容纳文本
        fig, ax = plt.subplots(figsize=(16, 10))

        unique_labels = set(self.cluster_labels)
        colors = plt.cm.Spectral(np.linspace(0, 1, len(unique_labels)))

        # 统计每个簇的大小
        cluster_sizes = {label: np.sum(self.cluster_labels == label) for label in unique_labels}

        for i, label in enumerate(unique_labels):
            if label == -1:
                color = 'gray'
                label_name = f'噪声点 ({cluster_sizes[label]}个)'
                marker = 'x'
                alpha = 0.6
                s = 60
            else:
                color = colors[i]
                label_name = f'簇 {label} ({cluster_sizes[label]}个)'
                marker = 'o'
                alpha = 0.7
                s = 80

            mask = self.cluster_labels == label

            ax.scatter(vis_embeddings[mask, 0], vis_embeddings[mask, 1],
                       c=[color], label=label_name, alpha=alpha, s=s, marker=marker,
                       edgecolors='black', linewidth=0.5)

        ax.set_title(f'驾驶场景语义类别聚类可视化\n(共{len(self.categories)}个类别，{len(unique_labels)}个簇)',
                     fontsize=14)

        # 添加类别信息可视化
        text_str = self._generate_cluster_categories_text(unique_labels)

        # 在图表右侧添加类别信息 - 使用annotate而不是figtext
        ax.annotate(text_str, xy=(1.05, 0.5), xycoords='axes fraction',
                    fontsize=9, bbox=dict(boxstyle="round,pad=0.5", facecolor='lightgray', alpha=0.8),
                    verticalalignment='center', horizontalalignment='left')

        # 调整布局，为右侧文本留出空间
        plt.subplots_adjust(right=0.7)  # 为右侧文本留出30%的空间

        # 将图例放在左侧或其他位置，避免与文本重叠
        ax.legend(bbox_to_anchor=(0, 1), loc='upper left')

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()

    def analyze_clusters(self):
        """
        分析聚类结果，生成归并建议
        """
        if self.cluster_labels is None:
            raise ValueError("请先执行聚类")

        results = []
        unique_clusters = set(self.cluster_labels)

        print("\n" + "=" * 50)
        print("聚类分析结果")
        print("=" * 50)

        for cluster_id in sorted(unique_clusters):
            if cluster_id == -1:
                cluster_categories = [self.categories[i] for i in range(len(self.categories))
                                      if self.cluster_labels[i] == cluster_id]
                print(f"\n📌 噪声点 ({len(cluster_categories)}个):")
                for category in cluster_categories:
                    print(f"   - {category}")
                continue

            cluster_indices = np.where(self.cluster_labels == cluster_id)[0]
            cluster_categories = [self.categories[i] for i in cluster_indices]
            cluster_embeddings = self.embeddings[cluster_indices]

            # 计算簇内相似度
            centroid = cluster_embeddings.mean(axis=0)
            similarities = []
            for emb in cluster_embeddings:
                sim = np.dot(centroid, emb) / (np.linalg.norm(centroid) * np.linalg.norm(emb))
                similarities.append(sim)

            avg_similarity = np.mean(similarities)

            # 推荐代表类别（最接近质心的）
            centroid_similarities = [np.dot(centroid, emb) /
                                     (np.linalg.norm(centroid) * np.linalg.norm(emb))
                                     for emb in cluster_embeddings]
            representative_idx = cluster_indices[np.argmax(centroid_similarities)]
            representative = self.categories[representative_idx]

            print(f"\n🎯 簇 {cluster_id} (共{len(cluster_categories)}个类别, 平均相似度: {avg_similarity:.3f}):")
            print(f"   🏷️  代表类别: {representative}")
            print(f"   📋 包含类别:")
            for category in cluster_categories:
                print(f"      - {category}")

            results.append({
                'cluster_id': cluster_id,
                'size': len(cluster_categories),
                'avg_similarity': avg_similarity,
                'representative': representative,
                'categories': cluster_categories
            })

        return results

    def get_merge_recommendations(self, similarity_threshold=0.7):
        """
        生成具体的归并建议
        """
        analysis = self.analyze_clusters()

        print("\n" + "=" * 50)
        print("语义类别归并建议")
        print("=" * 50)

        merge_count = 0
        for cluster_info in analysis:
            if cluster_info['cluster_id'] == -1:
                continue

            if cluster_info['avg_similarity'] > similarity_threshold and cluster_info['size'] > 1:
                merge_count += 1
                print(
                    f"\n✅ 建议 {merge_count}: 将以下 {cluster_info['size']} 个类别归并为 '{cluster_info['representative']}':")
                for category in cluster_info['categories']:
                    if category != cluster_info['representative']:
                        print(f"   🔄 {category} → {cluster_info['representative']}")
            else:
                print(
                    f"\n⚠️  簇 {cluster_info['cluster_id']} 相似度较低({cluster_info['avg_similarity']:.3f})，建议手动审核:")
                for category in cluster_info['categories']:
                    print(f"   📝 {category}")

    def get_merge_list(self, categories):
        unique_label = set(self.cluster_labels)
        cluster_label2sample_idx = {}
        for v in unique_label:
            cluster_label2sample_idx.update({int(v): []})

        for i, v in enumerate(self.cluster_labels):
            cluster_label2sample_idx[v].append(int(i))

        cluster_label2sample = copy.deepcopy(cluster_label2sample_idx)
        for k, v in cluster_label2sample.items():
            cluster_label2sample[k] = [categories[i] for i in v]

        return cluster_label2sample_idx


# 使用示例
def main():
    # 您的驾驶场景类别
    categories = json.load(open("../output/qa_generate/semantic_category_analysis4000.json", 'r'))

    # 初始化聚类器
    cluster_analyzer = SemanticCategoryCluster(model_name='../ckpts/all-mpnet-base-v2')

    # 执行完整流程
    embeddings = cluster_analyzer.encode_categories(categories)
    reduced_embeddings = cluster_analyzer.reduce_dimensionality(n_components=min(5, len(categories) - 1))
    cluster_labels = cluster_analyzer.perform_clustering(min_cluster_size=2)

    merge_list = cluster_analyzer.get_merge_list(categories)

    # json.dump(merge_list, open("../output/qa_generate/cluster_merge_list.json", "w"), indent=4)

    # # 可视化结果
    # cluster_analyzer.visualize_clusters(save_path='output/vis/driving_clusters_w_analysis.png')
    #
    # # 生成归并建议
    # cluster_analyzer.get_merge_recommendations(similarity_threshold=0.6)


if __name__ == "__main__":
    main()