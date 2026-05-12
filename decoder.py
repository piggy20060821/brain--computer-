#!/usr/bin/env python3
"""
矩阵解码器
将差值矩阵翻译成 token，再翻译成人话
"""

import numpy as np
from typing import List, Dict

# 基础词汇表 (50个常用词)
VOCAB = [
    "红", "外", "线", "热", "光", "温", "度", "高", "低", "强",
    "弱", "大", "小", "上", "下", "左", "右", "前", "后", "中",
    "心", "边", "角", "点", "面", "体", "深", "浅", "远", "近",
    "快", "慢", "稳", "变", "化", "增", "减", "升", "降", "平",
    "均", "差", "异", "同", "相", "反", "正", "负", "零", "一"
]

# 语义模板 (token组合 → 人话)
SENTENCE_PATTERNS = {
    ("红", "外", "线"): "检测到红外线辐射",
    ("热", "度", "高"): "热源强度较高",
    ("温", "度", "低"): "区域温度偏低",
    ("强", "光", "照"): "强光照射区域",
    ("变", "化", "大"): "信号变化幅度大",
    ("上", "升", "快"): "数值快速上升",
    ("下", "降", "慢"): "数值缓慢下降",
    ("中", "心", "点"): "中心点位置",
    ("边", "缘", "弱"): "边缘信号较弱",
    ("均", "衡", "态"): "系统处于均衡状态",
}


def extract_matrix_features(matrix: List[List[float]]) -> np.ndarray:
    """
    从差值矩阵提取特征向量
    """
    arr = np.array(matrix)
    
    # 提取32维特征
    features = np.concatenate([
        np.mean(arr, axis=1)[:10],    # 前10行均值
        np.std(arr, axis=1)[:10],     # 前10行标准差
        [
            np.mean(arr),              # 全局均值
            np.std(arr),               # 全局标准差
            np.max(arr),               # 最大值
            np.min(arr),               # 最小值
            np.median(arr),            # 中位数
            np.percentile(arr, 25),    # 25分位数
            np.percentile(arr, 75),    # 75分位数
        ]
    ])
    
    return features  # 32维


def features_to_tokens(features: np.ndarray, num_tokens: int = 5) -> List[str]:
    """
    将特征向量映射为 token 序列
    类似大语言模型的 token 生成机制
    """
    # 特征归一化到词汇表索引范围
    f_min, f_max = np.min(features), np.max(features)
    normalized = (features - f_min) / (f_max - f_min + 1e-8)
    
    # 生成 token 索引序列
    indices = (normalized[:num_tokens] * (len(VOCAB) - 1)).astype(int)
    indices = np.clip(indices, 0, len(VOCAB) - 1)
    
    tokens = [VOCAB[i] for i in indices]
    return tokens


def tokens_to_sentence(tokens: List[str]) -> str:
    """
    将 token 序列翻译成人话
    """
    # 去重相邻token
    deduped = [tokens[0]]
    for t in tokens[1:]:
        if t != deduped[-1]:
            deduped.append(t)
    
    # 尝试匹配3元组模板
    if len(deduped) >= 3:
        triple = tuple(deduped[:3])
        if triple in SENTENCE_PATTERNS:
            return SENTENCE_PATTERNS[triple]
    
    # 尝试匹配2元组
    if len(deduped) >= 2:
        pair = tuple(deduped[:2])
        for pattern, sentence in SENTENCE_PATTERNS.items():
            if pattern[:2] == pair:
                return sentence
    
    # 基于token语义组合
    semantic_map = {
        "红": "红外",
        "外": "外部",
        "线": "信号",
        "热": "热源",
        "光": "光照",
        "温": "温度",
        "高": "偏高",
        "低": "偏低",
        "强": "强烈",
        "弱": "微弱",
        "大": "较大",
        "小": "较小",
        "变": "变化",
        "上": "上升",
        "下": "下降",
        "中": "中心",
        "心": "核心",
        "边": "边缘",
        "快": "快速",
        "慢": "缓慢",
        "均": "平均",
        "差": "差异",
        "增": "增加",
        "减": "减少",
    }
    
    words = [semantic_map.get(t, t) for t in deduped]
    return "检测到" + "".join(words) + "区域"


def decode_matrix(matrix: List[List[float]]) -> Dict:
    """
    将差值矩阵解码为人话
    
    流程:
    差值矩阵 → 特征提取 → token序列 → 人话句子
    
    Returns:
        {
            "features": 特征向量,
            "tokens": token列表,
            "sentence": 人话句子
        }
    """
    features = extract_matrix_features(matrix)
    tokens = features_to_tokens(features)
    sentence = tokens_to_sentence(tokens)
    
    return {
        "features": features.tolist(),
        "tokens": tokens,
        "sentence": sentence
    }


def main():
    """测试解码器"""
    from electrode_matrix import generate_electrode_matrix, NeuralNetwork
    from displacement import calculate_displacement_matrix
    
    print("=" * 50)
    print("矩阵解码器测试")
    print("=" * 50)
    
    # 生成数据
    input_matrix = generate_electrode_matrix()
    nn = NeuralNetwork()
    output_matrix = nn.process_matrix(input_matrix)
    displacement = calculate_displacement_matrix(input_matrix, output_matrix)
    
    # 解码
    result = decode_matrix(displacement)
    
    print(f"\n特征维度: {len(result['features'])}")
    print(f"Token序列: {result['tokens']}")
    print(f"翻译结果: {result['sentence']}")


if __name__ == "__main__":
    main()
