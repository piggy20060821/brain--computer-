#!/usr/bin/env python3
"""
储存地区
左侧: 差值矩阵
右侧: 词汇token → 目标矩阵
差值矩阵输入新神经网络，与token目标矩阵计算loss，反向传播获得新矩阵
"""

import numpy as np
from typing import List, Tuple
from electrode_matrix import generate_electrode_matrix, NeuralNetwork
from displacement import calculate_displacement_matrix


def tokenize(text: str) -> List[str]:
    """将文本分词（按字符）"""
    return list(text.strip())


def token_to_matrix(token: str, size: int = 100) -> np.ndarray:
    """
    将单个token映射为一个size×size矩阵
    使用token的ord值作为种子生成确定性矩阵
    """
    seed = sum(ord(c) for c in token)
    np.random.seed(seed)
    matrix = np.random.randn(size, size) * 0.1
    np.random.seed(None)
    return matrix


class MappingNetwork:
    """映射网络: 输入差值矩阵，输出接近token目标矩阵"""

    def __init__(self, input_size: int = 10000, hidden_size: int = 5000, output_size: int = 10000):
        # 三层网络: 输入层 -> 隐藏层 -> 输出层
        self.w1 = np.random.randn(input_size, hidden_size) * 0.01
        self.b1 = np.zeros(hidden_size)
        self.w2 = np.random.randn(hidden_size, output_size) * 0.01
        self.b2 = np.zeros(output_size)

        # 缓存中间结果用于反向传播
        self.x = None
        self.z1 = None
        self.a1 = None
        self.z2 = None
        self.output = None

    def relu(self, x: np.ndarray) -> np.ndarray:
        return np.maximum(0, x)

    def relu_derivative(self, x: np.ndarray) -> np.ndarray:
        return (x > 0).astype(float)

    def forward(self, x: np.ndarray) -> np.ndarray:
        """前向传播"""
        self.x = x
        self.z1 = x @ self.w1 + self.b1
        self.a1 = self.relu(self.z1)
        self.z2 = self.a1 @ self.w2 + self.b2
        self.output = self.z2
        return self.output

    def backward(self, target: np.ndarray, lr: float = 0.001) -> None:
        """反向传播更新权重"""
        m = self.x.shape[0]

        # 输出层误差
        dz2 = self.output - target
        dw2 = (self.a1.T @ dz2) / m
        db2 = np.mean(dz2, axis=0)
        da1 = dz2 @ self.w2.T

        # 隐藏层误差
        dz1 = da1 * self.relu_derivative(self.z1)
        dw1 = (self.x.T @ dz1) / m
        db1 = np.mean(dz1, axis=0)

        # 更新权重
        self.w2 -= lr * dw2
        self.b2 -= lr * db2
        self.w1 -= lr * dw1
        self.b1 -= lr * db1

    def train_step(self, x: np.ndarray, target: np.ndarray, lr: float = 0.001) -> float:
        """单步训练: 前向 + 反向"""
        output = self.forward(x)
        loss = np.mean((output - target) ** 2)
        self.backward(target, lr)
        return float(loss)


def process_with_text(displacement_matrix: List[List[float]], text: str, epochs: int = 100) -> np.ndarray:
    """
    将差值矩阵与词汇结合，通过新神经网络训练获得新矩阵

    Args:
        displacement_matrix: 差值矩阵 (100x100)
        text: 词汇文本（如"红外线"）
        epochs: 训练轮数

    Returns:
        新矩阵 (100x100)
    """
    # 分词
    tokens = tokenize(text)
    print(f"词汇: '{text}' → tokens: {tokens}")

    # 差值矩阵展平为输入向量
    disp_arr = np.array(displacement_matrix)
    x = disp_arr.flatten().reshape(1, -1)  # (1, 10000)

    # 取第一个token生成目标矩阵
    target_token = tokens[0] if tokens else "X"
    target_matrix = token_to_matrix(target_token)
    target = target_matrix.flatten().reshape(1, -1)  # (1, 10000)

    print(f"目标token: '{target_token}' → 目标矩阵已生成")

    # 创建映射网络
    net = MappingNetwork(input_size=10000, hidden_size=500, output_size=10000)

    # 训练
    print(f"\n开始训练 {epochs} 轮...")
    for i in range(epochs):
        loss = net.train_step(x, target, lr=0.05)
        if (i + 1) % 10 == 0:
            print(f"  轮次 {i+1}/{epochs}, loss: {loss:.6f}")

    # 最终前向传播获得新矩阵
    final_output = net.forward(x)
    new_matrix = final_output.reshape(100, 100)

    # 新矩阵计算完毕，立刻发送命令到设备A开启红外视角
    send_command_to_device_a()

    return new_matrix


def send_command_to_device_a():
    """发送命令到设备A，开启红外视角"""
    print("\n[命令已发送] → 设备A: 开启红外视角")
    # 实际场景中这里会通过串口/网络发送指令
    # 例如: serial.write(b'IR_MODE_ON') 或 socket.send('DEVICE_A:IR_ON')


def main():
    # 生成电极矩阵
    print("=" * 50)
    print("步骤1: 生成电极矩阵")
    print("=" * 50)
    input_matrix = generate_electrode_matrix()

    # 神经网络处理
    print("\n步骤2: 10层神经网络处理")
    nn = NeuralNetwork(input_size=100, hidden_size=100, num_layers=10)
    output_matrix = nn.process_matrix(input_matrix)

    # 计算差值矩阵
    print("\n步骤3: 计算差值矩阵")
    displacement_matrix = calculate_displacement_matrix(input_matrix, output_matrix)
    print(f"差值矩阵维度: {len(displacement_matrix)} x {len(displacement_matrix[0])}")

    # 输入词汇，通过新网络训练获得新矩阵
    text = "红外线"
    print(f"\n{'=' * 50}")
    print(f"步骤4: 储存地区处理")
    print(f"{'=' * 50}")
    print(f"输入词汇: '{text}'")
    print(f"左侧: 差值矩阵")
    print(f"右侧: 词汇token → 目标矩阵")

    new_matrix = process_with_text(displacement_matrix, text, epochs=50)

    # 输出新矩阵
    print(f"\n{'=' * 50}")
    print("步骤5: 获得新矩阵")
    print("=" * 50)
    print(f"新矩阵维度: {new_matrix.shape[0]} x {new_matrix.shape[1]}")
    print("\n新矩阵前3行预览:")
    for i in range(min(3, new_matrix.shape[0])):
        row = new_matrix[i, :5]
        print(f"  行{i+1}: [{', '.join(f'{v:8.4f}' for v in row)} ...]")


if __name__ == "__main__":
    main()
