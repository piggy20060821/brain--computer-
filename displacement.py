#!/usr/bin/env python3
"""
位移变化量矩阵
计算电极矩阵经过神经网络前后的位移变化（矩阵形式）
"""

import numpy as np
from typing import List
from electrode_matrix import generate_electrode_matrix, NeuralNetwork


def calculate_displacement_matrix(input_matrix: List[List[float]], output_matrix: List[List[float]]) -> List[List[float]]:
    """
    计算位移变化量矩阵

    Args:
        input_matrix: 原始电极矩阵 (100x100)
        output_matrix: 神经网络输出矩阵 (100x100)

    Returns:
        位移变化量矩阵 (100x100)，每个元素 = 输出 - 输入
    """
    input_arr = np.array(input_matrix)
    output_arr = np.array(output_matrix)
    displacement = output_arr - input_arr
    return displacement.tolist()


def main():
    # 生成电极矩阵
    print("生成电极矩阵...")
    input_matrix = generate_electrode_matrix()

    # 神经网络处理
    print("神经网络处理...")
    nn = NeuralNetwork(input_size=100, hidden_size=100, num_layers=10)
    output_matrix = nn.process_matrix(input_matrix)

    # 计算位移变化量矩阵
    print("计算位移变化量矩阵...")
    displacement_matrix = calculate_displacement_matrix(input_matrix, output_matrix)

    # 输出
    print(f"\n位移变化量矩阵维度: {len(displacement_matrix)} x {len(displacement_matrix[0])}")
    print("\n前3行预览:")
    for i, row in enumerate(displacement_matrix[:3]):
        print(f"  行{i+1}: [{', '.join(f'{v:8.4f}' for v in row[:5])} ...]")


if __name__ == "__main__":
    main()
