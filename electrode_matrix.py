#!/usr/bin/env python3
"""
电极矩阵生成器
100个电极，每秒探测100次，生成100x100矩阵，经过10层神经网络输出新矩阵
"""

import random
from typing import List
import numpy as np


class NeuralNetwork:
    """10层神经网络，每层100个神经元"""

    def __init__(self, input_size: int = 100, hidden_size: int = 100, num_layers: int = 10):
        self.layers = []
        self.hidden_size = hidden_size

        # 初始化10层权重和偏置
        for i in range(num_layers):
            if i == 0:
                # 第一层
                w = np.random.randn(input_size, hidden_size) * 0.1
                b = np.zeros(hidden_size)
            else:
                # 隐藏层
                w = np.random.randn(hidden_size, hidden_size) * 0.1
                b = np.zeros(hidden_size)
            self.layers.append((w, b))

    def relu(self, x: np.ndarray) -> np.ndarray:
        return np.maximum(0, x)

    def relu_derivative(self, x: np.ndarray) -> np.ndarray:
        return (x > 0).astype(float)

    def forward(self, x: np.ndarray) -> np.ndarray:
        """前向传播"""
        for i, (w, b) in enumerate(self.layers):
            x = x @ w + b
            if i < len(self.layers) - 1:
                x = self.relu(x)
        return x

    def process_matrix(self, matrix: List[List[float]]) -> List[List[float]]:
        """处理整个矩阵"""
        input_array = np.array(matrix)
        output_array = self.forward(input_array)
        return output_array.tolist()


def generate_electrode_matrix(
    num_electrodes: int = 100,
    samples_per_second: int = 100
) -> List[List[float]]:
    """
    生成电极探测矩阵

    Args:
        num_electrodes: 电极数量，默认100
        samples_per_second: 每秒采样次数，默认100

    Returns:
        100x100的矩阵
    """
    matrix = []
    for _ in range(samples_per_second):
        row = [random.uniform(-1, 1) for _ in range(num_electrodes)]
        matrix.append(row)
    return matrix


def main():
    # 生成电极矩阵
    print("生成电极矩阵...")
    electrode_matrix = generate_electrode_matrix()

    print(f"电极矩阵维度: {len(electrode_matrix)} x {len(electrode_matrix[0])}")
    print(f"电极矩阵前3行预览:")
    for i, row in enumerate(electrode_matrix[:3]):
        print(f"  行{i+1}: [{', '.join(f'{v:.4f}' for v in row[:5])} ...]")

    # 初始化神经网络
    print("\n初始化10层神经网络...")
    nn = NeuralNetwork(input_size=100, hidden_size=100, num_layers=10)

    # 处理矩阵
    print("神经网络处理中...")
    output_matrix = nn.process_matrix(electrode_matrix)

    print(f"\n输出矩阵维度: {len(output_matrix)} x {len(output_matrix[0])}")
    print(f"输出矩阵前3行预览:")
    for i, row in enumerate(output_matrix[:3]):
        print(f"  行{i+1}: [{', '.join(f'{v:.4f}' for v in row[:5])} ...]")


if __name__ == "__main__":
    main()
