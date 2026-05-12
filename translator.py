#!/usr/bin/env python3
"""
神经翻译器框架

核心设计:
- 差值矩阵不是随机生成的"假数据"
- 而是在"电极→神经网络→差值→储存地区→电刺激+AR反馈"的闭环中自然形成
- AR眼镜显示词汇 + 电刺激输入 → 大脑产生对应神经模式 → 固化差值矩阵
- 翻译网络在真实闭环中逐渐学习，而非预训练

本文件提供翻译接口，实际学习发生在闭环运行中
"""

import numpy as np
from typing import List, Tuple, Dict, Optional
import json
import os


# ====== 汉语词汇表 ======
CHARS = list("检测到高温区域热源强度较低中心点位置边缘信号")
CHARS += list("系统处于均衡状态数值快速上升缓慢下降波动幅度")
CHARS += list("光照强烈红外辐射变化平缓突变左右两侧前后")
CHARS += list("上下温度不同为正趋于稳定源")
VOCAB_SIZE = len(CHARS)
char2idx = {c: i for i, c in enumerate(CHARS)}
idx2char = {i: c for i, c in enumerate(CHARS)}


# ====== 语义模板: 差值矩阵特征 → 汉语 ======
# 这里不"训练"，而是定义"矩阵语言"到汉语的映射规则
# 真正的"学习"发生在闭环中，每次循环都在强化某个映射
SEMANTIC_TEMPLATES = {
    "center_high": {
        "pattern": "中心区域数值显著高于边缘",
        "matrix_sig": "中心强，边缘弱",
        "chinese": "检测到中心高温区域"
    },
    "center_low": {
        "pattern": "中心区域数值显著低于边缘",
        "matrix_sig": "中心弱，边缘强",
        "chinese": "检测到边缘热源区域"
    },
    "left_high": {
        "pattern": "左侧数值高于右侧",
        "matrix_sig": "左强右弱",
        "chinese": "左侧信号强度较高"
    },
    "rising": {
        "pattern": "数值从左到右递增",
        "matrix_sig": "梯度上升",
        "chinese": "检测到数值上升趋势"
    },
    "falling": {
        "pattern": "数值从左到右递减",
        "matrix_sig": "梯度下降",
        "chinese": "检测到数值下降趋势"
    },
    "oscillate": {
        "pattern": "数值呈现周期性波动",
        "matrix_sig": "震荡模式",
        "chinese": "检测到信号震荡"
    },
    "stable": {
        "pattern": "数值接近零且波动很小",
        "matrix_sig": "平稳",
        "chinese": "系统处于均衡状态"
    },
    "spike": {
        "pattern": "局部出现突刺状峰值",
        "matrix_sig": "尖峰",
        "chinese": "检测到信号突变"
    },
    "ir_radiation": {
        "pattern": "呈现辐射状分布",
        "matrix_sig": "辐射模式",
        "chinese": "检测到红外辐射源"
    },
}


# ====== 记忆库: 存储闭环中形成的"差值矩阵-词汇"映射 ======
class MemoryBank:
    """
    记忆库
    每次闭环运行后，存储 (差值矩阵特征向量, 词汇) 对
    这些是在真实电刺激+AR反馈中固化下来的映射
    """

    def __init__(self, memory_file: str = "memory.json"):
        self.memory_file = memory_file
        self.memories: List[Dict] = []
        self.load()

    def add(self, matrix: np.ndarray, word: str, confidence: float = 1.0):
        """
        添加一条记忆
        confidence: 固化程度（闭环次数越多，confidence越高）
        """
        feature = self.extract_feature(matrix)
        self.memories.append({
            "feature": feature.tolist(),
            "word": word,
            "confidence": confidence,
        })
        self.save()

    def find(self, matrix: np.ndarray, top_k: int = 3) -> List[Tuple[str, float]]:
        """
        查找最相似的已有记忆
        返回: [(词汇, 相似度), ...]
        """
        if not self.memories:
            return []

        query = self.extract_feature(matrix)
        results = []

        for mem in self.memories:
            mem_vec = np.array(mem["feature"])
            sim = self.cosine_similarity(query, mem_vec)
            weight = sim * mem["confidence"]  # 考虑固化程度
            results.append((mem["word"], weight))

        results.sort(key=lambda x: x[1], reverse=True)
        return results[:top_k]

    def extract_feature(self, matrix: np.ndarray) -> np.ndarray:
        """提取矩阵特征向量 (32维)"""
        # 分块统计
        features = []
        for i in range(0, 100, 25):
            for j in range(0, 100, 25):
                block = matrix[i:i+25, j:j+25]
                features.extend([
                    np.mean(block),
                    np.std(block),
                    np.max(block),
                    np.min(block),
                ])

        # 全局统计
        features.extend([
            np.mean(matrix),
            np.std(matrix),
            np.max(matrix),
            np.min(matrix),
            np.median(matrix),
        ])

        return np.array(features)

    def cosine_similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        norm = np.linalg.norm(a) * np.linalg.norm(b)
        if norm == 0:
            return 0.0
        return float(np.dot(a, b) / norm)

    def save(self):
        with open(self.memory_file, "w", encoding="utf-8") as f:
            json.dump(self.memories, f, ensure_ascii=False, indent=2)

    def load(self):
        if os.path.exists(self.memory_file):
            with open(self.memory_file, "r", encoding="utf-8") as f:
                self.memories = json.load(f)


# ====== 翻译器: 基于记忆库+规则混合翻译 ======
class NeuralTranslator:
    """
    神经翻译器

    翻译策略:
    1. 先查记忆库: 之前闭环中固化的映射
    2. 再匹配语义模板: 基于矩阵特征的规则翻译
    3. 组合输出最终汉语句子
    """

    def __init__(self):
        self.memory = MemoryBank()

    def translate(self, matrix: np.ndarray) -> Dict:
        """
        将差值矩阵翻译为汉语

        Returns:
            {
                "source": "差值矩阵 (100x100)",
                "tokens": [识别的模式列表],
                "memory_match": [(词汇, 相似度), ...],
                "sentence": "最终汉语翻译"
            }
        """
        # 1. 矩阵分词: 识别局部模式
        tokens = self.matrix_tokenize(matrix)

        # 2. 查记忆库
        memory_results = self.memory.find(matrix, top_k=3)

        # 3. 语义匹配
        semantic = self.match_semantic(matrix, tokens)

        # 4. 组合生成句子
        sentence = self.compose_sentence(tokens, memory_results, semantic)

        return {
            "source": "差值矩阵 (100x100)",
            "tokens": tokens,
            "memory_match": memory_results,
            "semantic_match": semantic,
            "sentence": sentence
        }

    def matrix_tokenize(self, matrix: np.ndarray) -> List[str]:
        """矩阵分词: 识别局部模式"""
        tokens = []

        # 中心 vs 边缘
        center = matrix[40:60, 40:60]
        edge_top = matrix[0:20, :]
        edge_bottom = matrix[80:100, :]
        edge_left = matrix[:, 0:20]
        edge_right = matrix[:, 80:100]

        center_mean = np.mean(center)
        edge_mean = np.mean([np.mean(edge_top), np.mean(edge_bottom),
                            np.mean(edge_left), np.mean(edge_right)])

        if center_mean > edge_mean + 0.2:
            tokens.append("center_high")
        elif center_mean < edge_mean - 0.2:
            tokens.append("center_low")

        # 左右对比
        left_mean = np.mean(matrix[:, :50])
        right_mean = np.mean(matrix[:, 50:])
        if left_mean > right_mean + 0.2:
            tokens.append("left_high")
        elif right_mean > left_mean + 0.2:
            tokens.append("right_high")

        # 梯度趋势
        row_means = [np.mean(matrix[i, :]) for i in range(100)]
        if np.corrcoef(range(100), row_means)[0, 1] > 0.5:
            tokens.append("rising")
        elif np.corrcoef(range(100), row_means)[0, 1] < -0.5:
            tokens.append("falling")

        # 波动性
        if np.std(matrix) > 0.3 and np.mean(np.abs(matrix)) < 0.2:
            tokens.append("oscillate")
        elif np.std(matrix) < 0.05:
            tokens.append("stable")

        # 尖峰检测
        if np.max(np.abs(matrix)) > 0.8:
            tokens.append("spike")

        if not tokens:
            tokens.append("stable")

        return tokens

    def match_semantic(self, matrix: np.ndarray, tokens: List[str]) -> List[str]:
        """匹配语义模板"""
        matched = []
        for token in tokens:
            if token in SEMANTIC_TEMPLATES:
                matched.append(SEMANTIC_TEMPLATES[token]["chinese"])
        return matched

    def compose_sentence(self, tokens: List[str], memory: List[Tuple[str, float]], semantic: List[str]) -> str:
        """组合生成最终句子"""
        # 优先使用记忆库中的高置信度映射
        if memory and memory[0][1] > 0.8:
            return f"【记忆】{memory[0][0]}"

        # 否则使用语义模板
        if semantic:
            return "，".join(semantic[:2])

        # 默认
        return "检测到未识别信号模式"

    def learn(self, matrix: np.ndarray, word: str):
        """
        学习: 在闭环中固化新的映射
        当用户确认"这个差值矩阵 = 这个词汇"时调用
        """
        self.memory.add(matrix, word)
        print(f"[学习] 已固化映射: 差值矩阵特征 → '{word}'")


# ====== 完整闭环接口 ======
def run_closed_loop_translation(
    input_matrix: List[List[float]],
    output_matrix: List[List[float]],
    text: str = "红外线",
    ar_feedback: bool = True
) -> Dict:
    """
    完整闭环翻译流程

    流程:
    1. 计算差值矩阵
    2. 储存地区处理 (差值矩阵 + 词汇 → 新矩阵)
    3. 发送命令到设备A (开启AR)
    4. 新矩阵作为电刺激输入
    5. AR显示词汇 + 电刺激 → 大脑产生对应模式
    6. 差值矩阵被固化
    7. 翻译器识别并输出汉语
    """
    from displacement import calculate_displacement_matrix
    from storage import process_with_text
    from stimulation import apply_stimulation

    # 1. 差值矩阵
    displacement = calculate_displacement_matrix(input_matrix, output_matrix)
    disp_arr = np.array(displacement)

    # 2. 储存地区处理
    new_matrix = process_with_text(displacement, text, epochs=50)

    # 3. 发送AR命令
    if ar_feedback:
        print(f"\n[AR反馈] 眼镜显示词汇: '{text}'")
        print("[AR反馈] 用户看到词汇，大脑产生对应神经模式")

    # 4. 电刺激反馈
    stimulated = apply_stimulation(new_matrix.tolist())
    print("[电刺激] 新矩阵作为电刺激输入电极")
    print("[闭环] 电刺激 + AR视觉 → 固化差值矩阵-词汇映射")

    # 5. 翻译
    translator = NeuralTranslator()
    result = translator.translate(disp_arr)

    # 6. 学习固化 (模拟)
    translator.learn(disp_arr, text)

    return result


def main():
    print("=" * 60)
    print("神经翻译器 (闭环版)")
    print("=" * 60)
    print("""
设计说明:
1. 不使用随机生成的"假数据"训练
2. 差值矩阵在"电极→神经网络→储存地区→电刺激+AR"闭环中自然形成
3. 每次闭环都在强化"差值矩阵-词汇"映射
4. 翻译器查询记忆库中的固化映射，输出汉语
""")

    # 模拟一次闭环运行
    from electrode_matrix import generate_electrode_matrix, NeuralNetwork

    print("\n模拟闭环运行...")
    input_matrix = generate_electrode_matrix()
    nn = NeuralNetwork()
    output_matrix = nn.process_matrix(input_matrix)

    result = run_closed_loop_translation(
        input_matrix, output_matrix, text="红外线", ar_feedback=True
    )

    print("\n" + "=" * 60)
    print("翻译结果")
    print("=" * 60)
    print(f"输入: {result['source']}")
    print(f"识别模式: {result['tokens']}")
    print(f"记忆匹配: {result['memory_match']}")
    print(f"语义匹配: {result['semantic_match']}")
    print(f"\n最终翻译: {result['sentence']}")

    print("\n" + "=" * 60)
    print("记忆库状态")
    print("=" * 60)
    translator = NeuralTranslator()
    print(f"已固化映射数: {len(translator.memory.memories)}")
    for mem in translator.memory.memories:
        print(f"  '{mem['word']}' (置信度: {mem['confidence']})")


if __name__ == "__main__":
    main()
