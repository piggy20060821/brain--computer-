#!/usr/bin/env python3
"""
电刺激反馈
将反向传播后的新矩阵作为电刺激重新输入电极系统
"""

import numpy as np
from typing import List
from electrode_matrix import generate_electrode_matrix, NeuralNetwork
from displacement import calculate_displacement_matrix
from storage import process_with_text


def apply_stimulation(stimulus_matrix: List[List[float]]) -> List[List[float]]:
    """
    将刺激矩阵作为电刺激应用到电极，产生新的电极响应矩阵
    模拟: 新响应 = 刺激信号 + 随机噪声
    """
    stim_arr = np.array(stimulus_matrix)
    # 添加生物噪声模拟真实电极响应
    noise = np.random.randn(100, 100) * 0.02
    response = stim_arr + noise
    return response.tolist()


def main():
    print("=" * 50)
    print("闭环反馈系统")
    print("=" * 50)

    # 步骤1: 生成初始电极矩阵
    print("\n步骤1: 生成初始电极矩阵")
    input_matrix = generate_electrode_matrix()

    # 步骤2: 10层神经网络处理
    print("\n步骤2: 10层神经网络处理")
    nn = NeuralNetwork(input_size=100, hidden_size=100, num_layers=10)
    output_matrix = nn.process_matrix(input_matrix)

    # 步骤3: 计算差值矩阵
    print("\n步骤3: 计算差值矩阵")
    displacement_matrix = calculate_displacement_matrix(input_matrix, output_matrix)

    # 步骤4: 储存地区处理 → 获得新矩阵
    text = "红外线"
    print(f"\n步骤4: 储存地区处理 (词汇: '{text}')")
    new_matrix = process_with_text(displacement_matrix, text, epochs=50)

    # 步骤5: 将新矩阵作为电刺激重新输入
    print(f"\n{'=' * 50}")
    print("步骤5: 电刺激反馈")
    print("=" * 50)
    print("将反向传播后的新矩阵作为电刺激重新输入电极...")

    stimulated_matrix = apply_stimulation(new_matrix.tolist())

    print(f"\n刺激后电极响应矩阵维度: {len(stimulated_matrix)} x {len(stimulated_matrix[0])}")
    print("刺激后电极响应前3行预览:")
    for i, row in enumerate(stimulated_matrix[:3]):
        print(f"  行{i+1}: [{', '.join(f'{v:8.4f}' for v in row[:5])} ...]")

    print(f"\n{'=' * 50}")
    print("闭环完成: 电极 → 神经网络 → 差值 → 词汇训练 → 新矩阵 → 电刺激")
    print("=" * 50)


if __name__ == "__main__":
    main()
