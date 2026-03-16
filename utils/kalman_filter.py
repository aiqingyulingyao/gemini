"""
卡尔曼滤波器 - 用于预测后处理
主要功能：校正预测的系统性偏差，融合模型预测趋势和历史观测基线
"""

import numpy as np


class KalmanFilter:
    """
    1D卡尔曼滤波器，用于时序预测后处理

    状态向量: x = [value, bias]
    - value: 当前真实值
    - bias: 系统预测偏差（模型倾向于低估/高估的量）

    预测方程: x_k = F @ x_{k-1} + B @ u_k + w_k
    观测方程: z_k = H @ x_k + v_k
    """

    def __init__(self, process_noise=0.01, measurement_noise=0.05, initial_bias=0.0):
        """
        初始化卡尔曼滤波器

        Args:
            process_noise: 过程噪声Q（预测不确定性）
            measurement_noise: 观测噪声R（观测可靠性）
            initial_bias: 初始偏差估计
        """
        # 状态转移矩阵 F
        self.F = np.array([
            [1.0, 1.0],  # value_k = value_{k-1} + bias_{k-1}
            [0.0, 0.95]   # bias_k = 0.95 * bias_{k-1} (偏差缓慢衰减)
        ])

        # 控制矩阵 B (用于融合模型预测的相对变化)
        self.B = np.array([
            [1.0],  # 模型预测的变化量直接影响value
            [0.0]   # 不影响bias
        ])

        # 观测矩阵 H
        self.H = np.array([[1.0, 0.0]])  # 只观测value

        # 过程噪声协方差 Q
        self.Q = np.array([
            [process_noise, 0.0],
            [0.0, process_noise * 0.1]  # bias变化更慢
        ])

        # 观测噪声协方差 R
        self.R = np.array([[measurement_noise]])

        # 状态估计 [value, bias]
        self.x = np.array([0.0, initial_bias])

        # 估计协方差 P
        self.P = np.array([
            [1.0, 0.0],
            [0.0, 0.5]
        ])

    def predict(self, model_delta):
        """
        预测步：根据模型预测的相对变化更新状态

        Args:
            model_delta: 模型预测的相对变化量 (pred[k] - pred[k-1])

        Returns:
            predicted_value: 预测的真实值
        """
        # 控制输入
        u = np.array([model_delta])

        # 状态预测: x_k|k-1 = F @ x_k-1 + B @ u_k
        self.x = self.F @ self.x + self.B @ u

        # 协方差预测: P_k|k-1 = F @ P_k-1 @ F^T + Q
        self.P = self.F @ self.P @ self.F.T + self.Q

        return self.x[0]  # 返回预测的value

    def update(self, measurement):
        """
        更新步：融合观测值（如果有的话）

        Args:
            measurement: 真实观测值
        """
        # 创新 (innovation): y = z - H @ x
        y = measurement - self.H @ self.x

        # 创新协方差: S = H @ P @ H^T + R
        S = self.H @ self.P @ self.H.T + self.R

        # 卡尔曼增益: K = P @ H^T @ S^{-1}
        K = self.P @ self.H.T @ np.linalg.inv(S)

        # 状态更新: x_k = x_k|k-1 + K @ y
        self.x = self.x + K @ y

        # 协方差更新: P_k = (I - K @ H) @ P_k|k-1
        I = np.eye(2)
        self.P = (I - K @ self.H) @ self.P

    def get_bias(self):
        """获取当前估计的系统偏差"""
        return self.x[1]


def kalman_correction(predictions, history_actual, horizon=24):
    """
    使用卡尔曼滤波校正预测

    Args:
        predictions: dict, 包含 'lower', 'median', 'upper' 三条预测曲线
        history_actual: np.array, 历史实际值（最近的观测）
        horizon: int, 预测时域（默认24小时）

    Returns:
        corrected_predictions: dict, 校正后的预测
    """
    # 计算初始偏差（基于最后观测值）
    if len(history_actual) > 0:
        last_actual = history_actual[-1]
        initial_bias = last_actual - predictions['median'][0]
    else:
        initial_bias = 0.0

    # 初始化三个卡尔曼滤波器（分别用于下界、中值、上界）
    kf_lower = KalmanFilter(
        process_noise=0.005,
        measurement_noise=0.02,
        initial_bias=initial_bias
    )
    kf_median = KalmanFilter(
        process_noise=0.01,
        measurement_noise=0.05,
        initial_bias=initial_bias
    )
    kf_upper = KalmanFilter(
        process_noise=0.015,
        measurement_noise=0.08,
        initial_bias=initial_bias
    )

    # 如果有历史观测，用最后一个值初始化状态
    if len(history_actual) > 0:
        kf_lower.x[0] = last_actual
        kf_median.x[0] = last_actual
        kf_upper.x[0] = last_actual

    # 校正每条曲线
    corrected = {
        'lower': np.zeros(horizon),
        'median': np.zeros(horizon),
        'upper': np.zeros(horizon)
    }

    for k in range(horizon):
        # 计算模型预测的相对变化
        if k == 0:
            # 第一步：相对于最后观测值的变化
            if len(history_actual) > 0:
                delta_lower = predictions['lower'][0] - predictions['lower'][0]  # 0
                delta_median = predictions['median'][0] - predictions['median'][0]
                delta_upper = predictions['upper'][0] - predictions['upper'][0]
            else:
                delta_lower = delta_median = delta_upper = 0
        else:
            # 后续步：相对于前一步的变化
            delta_lower = predictions['lower'][k] - predictions['lower'][k-1]
            delta_median = predictions['median'][k] - predictions['median'][k-1]
            delta_upper = predictions['upper'][k] - predictions['upper'][k-1]

        # 卡尔曼预测步
        corrected['lower'][k] = kf_lower.predict(delta_lower)
        corrected['median'][k] = kf_median.predict(delta_median)
        corrected['upper'][k] = kf_upper.predict(delta_upper)

    return corrected


def simple_bias_correction(predictions, history_actual):
    """
    简化版偏差校正（鲁棒统计基线方案）
    使用历史窗口统计特征计算偏移量，整体平移预测曲线

    Args:
        predictions: dict, 原始预测
        history_actual: np.array, 历史实际值

    Returns:
        corrected_predictions: dict, 校正后的预测
    """
    if len(history_actual) == 0:
        return predictions

    # === 【最终修复】使用起点连续性校正 ===
    # 预测起点应该紧接历史终点（时间连续性）
    last_actual = history_actual[-1]  # 历史最后观测值
    first_pred = predictions['median'][0]  # 预测第一个值（t=0时刻）

    # 计算偏移量：确保预测起点 = 历史终点
    bias = last_actual - first_pred

    print(f"[DEBUG] 偏差校正详情（起点连续性）:")
    print(f"  历史终点值 t=-1: {last_actual:.3f} MW")
    print(f"  预测起点值 t=0:  {first_pred:.3f} MW")
    print(f"  校正偏移量: {bias:.3f} MW")
    print(f"  → 校正后起点: {first_pred + bias:.3f} MW (应等于历史终点)")

    # 整体平移
    corrected = {
        'lower': predictions['lower'] + bias,
        'median': predictions['median'] + bias,
        'upper': predictions['upper'] + bias
    }

    return corrected
