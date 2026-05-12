#!/usr/bin/env python3
"""
矩阵语言翻译系统
把差值矩阵视为一种新语言，建立与汉语的双向翻译
"""

import numpy as np
from typing import List, Tuple, Dict
from collections import Counter


# ====== 矩阵语言的"字典" ======
# 将矩阵局部模式定义为"词汇"
MATRIX_WORDS = {
    "rising": "上升",
    "falling": "下降",
    "stable": "平稳",
    "spike": "尖峰",
    "valley": "谷底",
    "wave": "波动",
    "flat": "平缓",
    "steep_up": "陡升",
    "steep_down": "陡降",
    "oscillate": "震荡",
}

# 矩阵"语法规则"：相邻模式的组合产生语义
GRAMMAR_RULES = {
    ("rising", "rising"): "持续上升",
    ("falling", "falling"): "持续下降",
    ("spike", "falling"): "先突增后回落",
    ("valley", "rising"): "先触底后反弹",
    ("oscillate", "stable"): "震荡后趋于稳定",
    ("steep_up", "flat"): "急剧上升后平稳",
    ("steep_down", "flat"): "急剧下降后平稳",
    ("wave", "wave"): "持续波动",
}


# ====== 矩阵分词器：将矩阵切分为"词汇" ======
def matrix_tokenizer(matrix: List[List[float]], window: int = 10) -> List[str]:
    """
    将矩阵切分为token序列（类似中文分词）
    每个窗口提取一个"词"（局部模式）
    """
    arr = np.array(matrix)
    tokens = []
    
    # 滑动窗口分析局部模式
    for i in range(0, 100, window):
        for j in range(0, 100, window):
            patch = arr[i:i+window, j:j+window]
            if patch.size == 0:
                continue
            
            # 分析这个窗口的"词义"
            word = analyze_patch(patch)
            tokens.append(word)
    
    return tokens


def analyze_patch(patch: np.ndarray) -> str:
    """
    分析矩阵局部块的语义（单个"词汇"）
    """
    # 计算局部特征
    mean_val = np.mean(patch)
    std_val = np.std(patch)
    max_val = np.max(patch)
    min_val = np.min(patch)
    range_val = max_val - min_val
    
    # 计算主梯度方向
    if patch.shape[0] > 1 and patch.shape[1] > 1:
        gy, gx = np.gradient(patch)
        grad_mean = np.mean(np.sqrt(gx**2 + gy**2))
    else:
        grad_mean = 0
    
    # 模式识别（词汇匹配）- 按优先级判断
    if std_val < 0.1:
        return "flat"
    elif grad_mean > 0.15 and mean_val > 0.1:
        return "steep_up"
    elif grad_mean > 0.15 and mean_val < -0.1:
        return "steep_down"
    elif std_val > 0.2 and abs(mean_val) < 0.05:
        return "oscillate"
    elif mean_val > 0.3:
        return "rising"
    elif mean_val < -0.3:
        return "falling"
    elif range_val > 1.5 and max_val > 0.5:
        return "spike"
    elif range_val > 1.5 and min_val < -0.5:
        return "valley"
    elif std_val > 0.15:
        return "wave"
    else:
        return "stable"


# ====== 句法分析：将tokens组合成"句子" ======
def syntax_analyzer(tokens: List[str]) -> List[Tuple[str, ...]]:
    """
    分析token序列的语法结构
    将连续的token组合成短语
    """
    phrases = []
    i = 0
    while i < len(tokens):
        # 尝试匹配2元组语法规则
        if i + 1 < len(tokens):
            pair = (tokens[i], tokens[i+1])
            if pair in GRAMMAR_RULES:
                phrases.append(pair)
                i += 2
                continue
        
        # 单token作为独立词
        phrases.append((tokens[i],))
        i += 1
    
    return phrases


# ====== 翻译引擎：矩阵语言 → 汉语 ======
def translate_to_chinese(phrases: List[Tuple[str, ...]]) -> str:
    """
    将矩阵语言的短语翻译为汉语
    """
    parts = []
    
    for phrase in phrases:
        if phrase in GRAMMAR_RULES:
            # 直接匹配语法规则
            parts.append(GRAMMAR_RULES[phrase])
        elif len(phrase) == 1:
            # 单字翻译
            word = phrase[0]
            if word in MATRIX_WORDS:
                parts.append(MATRIX_WORDS[word])
        else:
            # 逐字翻译
            translated = [MATRIX_WORDS.get(w, w) for w in phrase]
            parts.append("".join(translated))
    
    # 组合成通顺的句子
    if not parts:
        return "无明显特征"
    
    sentence = "，".join(parts[:5])  # 取前5个短语
    return f"检测到{sentence}"


# ====== 反向翻译：汉语 → 矩阵语言 ======
def chinese_to_matrix_language(text: str) -> List[str]:
    """
    将汉语关键词翻译回矩阵语言token
    """
    # 建立反向映射
    reverse_dict = {v: k for k, v in MATRIX_WORDS.items()}
    
    tokens = []
    for char in text:
        if char in reverse_dict:
            tokens.append(reverse_dict[char])
    
    return tokens


# ====== 主接口 ======
def decode_matrix_language(matrix: List[List[float]]) -> Dict:
    """
    将差值矩阵作为新语言解码
    
    流程:
    差值矩阵 → 分词 → 句法分析 → 翻译为汉语
    """
    # 1. 分词：矩阵 → token序列
    tokens = matrix_tokenizer(matrix)
    
    # 2. 句法分析：tokens → 短语结构
    phrases = syntax_analyzer(tokens)
    
    # 3. 翻译：矩阵语言 → 汉语
    sentence = translate_to_chinese(phrases)
    
    return {
        "tokens": tokens,
        "phrases": [list(p) for p in phrases],
        "sentence": sentence,
        "token_count": len(tokens),
        "unique_tokens": list(set(tokens))
    }


def main():
    """测试矩阵语言翻译"""
    from electrode_matrix import generate_electrode_matrix, NeuralNetwork
    from displacement import calculate_displacement_matrix
    
    print("=" * 50)
    print("矩阵语言翻译系统")
    print("=" * 50)
    
    # 生成数据
    input_matrix = generate_electrode_matrix()
    nn = NeuralNetwork()
    output_matrix = nn.process_matrix(input_matrix)
    displacement = calculate_displacement_matrix(input_matrix, output_matrix)
    
    print("\n原始电极矩阵 (有正有负，更丰富):")
    for i, row in enumerate(input_matrix[:3]):
        print(f"  行{i+1}: [{', '.join(f'{v:6.3f}' for v in row[:5])} ...]")
    
    # 翻译原始矩阵（展示丰富模式）
    print("\n" + "-" * 40)
    print("【翻译原始矩阵 - 模式丰富】")
    result = decode_matrix_language(input_matrix)
    print(f"Token分布: {Counter(result['tokens']).most_common()}")
    print(f"翻译: {result['sentence']}")
    
    # 翻译差值矩阵
    print("\n" + "-" * 40)
    print("【翻译差值矩阵 - 新语言】")
    result = decode_matrix_language(displacement)
    
    print(f"\n分词结果 (共{result['token_count']}个token):")
    print(f"  前20个: {result['tokens'][:20]}")
    
    print(f"\n词汇统计:")
    counter = Counter(result['tokens'])
    for word, count in counter.most_common(5):
        print(f"  {word}: {MATRIX_WORDS.get(word, word)} ({count}次)")
    
    print(f"\n句法结构 (前5个短语):")
    for phrase in result['phrases'][:5]:
        print(f"  {phrase}")
    
    print(f"\n翻译结果:")
    print(f"  {result['sentence']}")


if __name__ == "__main__":
    main()
