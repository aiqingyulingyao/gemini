"""
联邦学习客户端
基于Flower框架的客户端实现
"""

import numpy as np
from typing import Dict, Tuple, List
import flwr as fl
from flwr.common import NDArrays, Scalar


class PowerGridFLClient(fl.client.NumPyClient):
    """配电网联邦学习客户端"""

    def __init__(self, client_id: str, model, train_data, val_data=None):
        """
        初始化FL客户端

        Args:
            client_id: 客户端ID (network_a/network_b/network_c)
            model: 预测模型(Autoformer或其他)
            train_data: 训练数据
            val_data: 验证数据(可选)
        """
        self.client_id = client_id
        self.model = model
        self.train_data = train_data
        self.val_data = val_data

        print(f"[{self.client_id}] FL客户端初始化完成")

    def get_parameters(self, config: Dict[str, Scalar]) -> NDArrays:
        """
        获取模型参数

        Args:
            config: 配置字典

        Returns:
            模型参数列表
        """
        # 从模型提取参数
        parameters = self.model.get_model_parameters()

        # 转换为列表格式
        params_list = [param for param in parameters.values()]

        print(f"[{self.client_id}] 发送 {len(params_list)} 个参数")

        return params_list

    def set_parameters(self, parameters: NDArrays) -> None:
        """
        设置模型参数

        Args:
            parameters: 参数列表
        """
        # 转换为字典格式
        param_keys = list(self.model.get_model_parameters().keys())
        params_dict = {key: parameters[i] for i, key in enumerate(param_keys)}

        # 更新模型参数
        self.model.set_model_parameters(params_dict)

        print(f"[{self.client_id}] 接收并更新 {len(parameters)} 个参数")

    def fit(self, parameters: NDArrays, config: Dict[str, Scalar]) -> Tuple[NDArrays, int, Dict[str, Scalar]]:
        """
        训练模型

        Args:
            parameters: 全局模型参数
            config: 训练配置

        Returns:
            (updated_parameters, num_examples, metrics)
        """
        print(f"[{self.client_id}] 开始本地训练...")

        # 设置全局参数
        self.set_parameters(parameters)

        # 本地训练
        self.model.fit(self.train_data, self.val_data, target_col='net_power_mw')

        # 获取更新后的参数
        updated_params = self.get_parameters(config={})

        # 训练样本数
        num_examples = len(self.train_data)

        # 计算训练指标
        metrics = {
            "train_samples": float(num_examples),
        }

        print(f"[{self.client_id}] 本地训练完成, 样本数: {num_examples}")

        return updated_params, num_examples, metrics

    def evaluate(self, parameters: NDArrays, config: Dict[str, Scalar]) -> Tuple[float, int, Dict[str, Scalar]]:
        """
        评估模型

        Args:
            parameters: 模型参数
            config: 评估配置

        Returns:
            (loss, num_examples, metrics)
        """
        print(f"[{self.client_id}] 开始评估...")

        # 设置参数
        self.set_parameters(parameters)

        # 如果没有验证集,使用训练集
        eval_data = self.val_data if self.val_data is not None else self.train_data

        # 预测
        try:
            predictions = self.model.predict(eval_data, target_col='net_power_mw')
            actuals = eval_data['net_power_mw'].values[-len(predictions):]

            # 计算损失(MSE)
            loss = float(np.mean((predictions - actuals) ** 2))

            # 计算其他指标
            mae = float(np.mean(np.abs(predictions - actuals)))
            rmse = float(np.sqrt(loss))

            metrics = {
                "mae": mae,
                "rmse": rmse,
            }

            print(f"[{self.client_id}] 评估完成: Loss={loss:.4f}, MAE={mae:.4f}")

        except Exception as e:
            print(f"[{self.client_id}] 评估失败: {e}")
            loss = 1000.0
            metrics = {}

        num_examples = len(eval_data)

        return loss, num_examples, metrics


def create_fl_client(client_id: str, model, train_data, val_data=None):
    """
    创建FL客户端工厂函数

    Args:
        client_id: 客户端ID
        model: 模型
        train_data: 训练数据
        val_data: 验证数据

    Returns:
        客户端实例
    """
    return PowerGridFLClient(client_id, model, train_data, val_data)


if __name__ == "__main__":
    # 测试FL客户端
    import pandas as pd
    from prediction_layer.autoformer_module import AutoformerPredictor

    print("="*60)
    print("测试联邦学习客户端")
    print("="*60)

    # 创建模拟数据
    dates = pd.date_range('2023-01-01', periods=500, freq='H')
    net_power = np.sin(np.arange(500) * 2 * np.pi / 24) * 50 + np.random.randn(500) * 10

    train_df = pd.DataFrame({
        'net_power_mw': net_power[:400]
    }, index=dates[:400])

    val_df = pd.DataFrame({
        'net_power_mw': net_power[400:]
    }, index=dates[400:])

    # 创建模型
    model = AutoformerPredictor()
    model.create_model()

    # 创建客户端
    client = create_fl_client(
        client_id="network_a",
        model=model,
        train_data=train_df,
        val_data=val_df
    )

    # 测试获取参数
    print("\n测试获取参数:")
    params = client.get_parameters(config={})
    print(f"参数数量: {len(params)}")

    # 测试训练
    print("\n测试训练:")
    updated_params, num_samples, metrics = client.fit(params, config={})
    print(f"训练样本数: {num_samples}")
    print(f"训练指标: {metrics}")

    # 测试评估
    print("\n测试评估:")
    loss, num_samples, eval_metrics = client.evaluate(updated_params, config={})
    print(f"评估损失: {loss:.4f}")
    print(f"评估指标: {eval_metrics}")
