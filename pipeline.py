#!/usr/bin/env python3
"""
完整工作流
电极矩阵 → 神经网络 → 差值矩阵 → 储存地区 → 电刺激 → 矩阵语言翻译
"""

from electrode_matrix import generate_electrode_matrix, NeuralNetwork
from displacement import calculate_displacement_matrix
from storage import process_with_text
from stimulation import apply_stimulation
from matrix_language import decode_matrix_language


def run_full_pipeline():
    print("=" * 60)
    print("完整工作流")
    print("=" * 60)

    # 1. 生成电极矩阵
    print("\n[1/6] 生成电极矩阵 (100x100)")
    input_matrix = generate_electrode_matrix()
    print(f"  值范围: [{min(min(r) for r in input_matrix):.3f}, {max(max(r) for r in input_matrix):.3f}]")

    # 2. 10层神经网络
    print("\n[2/6] 10层神经网络处理")
    nn = NeuralNetwork(input_size=100, hidden_size=100, num_layers=10)
    output_matrix = nn.process_matrix(input_matrix)

    # 3. 差值矩阵
    print("\n[3/6] 计算差值矩阵")
    displacement = calculate_displacement_matrix(input_matrix, output_matrix)
    print(f"  值范围: [{min(min(r) for r in displacement):.3f}, {max(max(r) for r in displacement):.3f}]")

    # 4. 储存地区: 差值矩阵 + "红外线" → 新神经网络 → 新矩阵
    print("\n[4/6] 储存地区处理 (词汇: 红外线)")
    new_matrix = process_with_text(displacement, "红外线", epochs=50)
    print(f"  新矩阵维度: {new_matrix.shape}")

    # 5. 电刺激反馈
    print("\n[5/6] 电刺激反馈")
    stimulated = apply_stimulation(new_matrix.tolist())
    print(f"  刺激后响应已生成")

    # 6. 矩阵语言翻译
    print("\n[6/6] 矩阵语言翻译 (差值矩阵 → 汉语)")
    result = decode_matrix_language(displacement)
    print(f"  识别到 {len(set(result['tokens']))} 种模式")
    print(f"  Token分布: {result['unique_tokens']}")
    print(f"  翻译结果: {result['sentence']}")

    print("\n" + "=" * 60)
    print("工作流完成")
    print("=" * 60)


if __name__ == "__main__":
    run_full_pipeline()
