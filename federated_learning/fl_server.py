"""
联邦学习服务器
基于Flower框架的服务器实现,使用FedAvg聚合策略
"""

import flwr as fl
from flwr.server.strategy import FedAvg
from flwr.common import Metrics
from typing import List, Tuple, Optional, Dict
import numpy as np
import yaml


class FederatedPredictionServer:
    """联邦预测服务器"""

    def __init__(self, config_path: str = "utils/config.yaml"):
        """
        初始化联邦服务器

        Args:
            config_path: 配置文件路径
        """
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)

        self.fed_config = self.config['federated']

        self.num_rounds = self.fed_config['num_rounds']
        self.num_clients = self.fed_config['num_clients']

        self.strategy = None

    def weighted_average(self, metrics: List[Tuple[int, Metrics]]) -> Metrics:
        """
        加权平均聚合指标

        Args:
            metrics: [(num_examples, metrics_dict), ...]

        Returns:
            聚合后的指标字典
        """
        # 提取样本数
        total_examples = sum([num for num, _ in metrics])

        # 计算加权平均
        aggregated = {}

        # 获取所有指标键
        if metrics:
            metric_keys = metrics[0][1].keys()

            for key in metric_keys:
                weighted_sum = sum([num * m[key] for num, m in metrics if key in m])
                aggregated[key] = weighted_sum / total_examples

        print(f"[Server] 聚合指标: {aggregated}")

        return aggregated

    def create_strategy(self):
        """创建联邦学习策略"""

        self.strategy = FedAvg(
            fraction_fit=self.fed_config['fraction_fit'],
            fraction_evaluate=self.fed_config['fraction_evaluate'],
            min_fit_clients=self.fed_config['min_fit_clients'],
            min_evaluate_clients=self.fed_config['min_evaluate_clients'],
            min_available_clients=self.fed_config['min_available_clients'],
            evaluate_metrics_aggregation_fn=self.weighted_average,
            fit_metrics_aggregation_fn=self.weighted_average,
        )

        print(f"[Server] 创建FedAvg策略:")
        print(f"  训练轮次: {self.num_rounds}")
        print(f"  客户端数: {self.num_clients}")
        print(f"  最小训练客户端: {self.fed_config['min_fit_clients']}")

    def start_server(self, server_address: str = "localhost:8080"):
        """
        启动联邦学习服务器

        Args:
            server_address: 服务器地址
        """
        if self.strategy is None:
            self.create_strategy()

        print(f"[Server] 启动联邦学习服务器于 {server_address}")
        print(f"[Server] 等待 {self.num_clients} 个客户端连接...")

        # 启动服务器
        fl.server.start_server(
            server_address=server_address,
            config=fl.server.ServerConfig(num_rounds=self.num_rounds),
            strategy=self.strategy,
        )

        print(f"[Server] 联邦学习完成!")

    def start_simulation(self, client_fn):
        """
        启动联邦学习仿真(本地模拟多客户端)

        Args:
            client_fn: 客户端工厂函数 client_fn(cid) -> Client
        """
        if self.strategy is None:
            self.create_strategy()

        print(f"[Server] 启动联邦学习仿真")
        print(f"[Server] 客户端数: {self.num_clients}")
        print(f"[Server] 训练轮次: {self.num_rounds}")

        # 启动仿真
        history = fl.simulation.start_simulation(
            client_fn=client_fn,
            num_clients=self.num_clients,
            config=fl.server.ServerConfig(num_rounds=self.num_rounds),
            strategy=self.strategy,
        )

        print(f"[Server] 联邦学习仿真完成!")

        return history


def run_federated_prediction(train_datasets: Dict,
                             val_datasets: Dict,
                             model_factory,
                             config_path: str = "utils/config.yaml"):
    """
    运行联邦预测训练

    Args:
        train_datasets: 训练数据集字典 {network_id: dataframe}
        val_datasets: 验证数据集字典
        model_factory: 模型工厂函数
        config_path: 配置路径

    Returns:
        训练历史
    """
    from federated_learning.fl_client import PowerGridFLClient

    print("="*60)
    print("启动联邦预测训练")
    print("="*60)

    # 创建客户端工厂函数
    def client_fn(cid: str):
        """创建客户端实例"""
        # 映射客户端ID到网络
        network_map = {
            "0": "network_a",
            "1": "network_b",
            "2": "network_c"
        }

        network_id = network_map.get(cid, "network_a")

        # 获取数据
        train_data = train_datasets[network_id]
        val_data = val_datasets.get(network_id, None)

        # 创建模型
        model = model_factory()

        # 创建客户端
        client = PowerGridFLClient(
            client_id=network_id,
            model=model,
            train_data=train_data,
            val_data=val_data
        )

        return client

    # 创建并启动服务器
    server = FederatedPredictionServer(config_path)
    history = server.start_simulation(client_fn=client_fn)

    # 打印结果
    print("\n" + "="*60)
    print("联邦学习训练历史")
    print("="*60)

    if history and hasattr(history, 'losses_distributed'):
        losses = history.losses_distributed
        print(f"轮次数: {len(losses)}")
        if losses:
            print(f"初始损失: {losses[0][1]:.4f}")
            print(f"最终损失: {losses[-1][1]:.4f}")

    return history


if __name__ == "__main__":
    # 测试联邦学习服务器
    import pandas as pd
    from prediction_layer.autoformer_module import AutoformerPredictor

    print("="*60)
    print("测试联邦学习服务器(仿真模式)")
    print("="*60)

    # 创建三个网络的模拟数据
    np.random.seed(42)
    dates = pd.date_range('2023-01-01', periods=500, freq='H')

    # 网络A数据
    net_a_power = 100 + np.sin(np.arange(500) * 2 * np.pi / 24) * 30 + np.random.randn(500) * 10
    train_a = pd.DataFrame({'net_power_mw': net_a_power[:400]}, index=dates[:400])
    val_a = pd.DataFrame({'net_power_mw': net_a_power[400:]}, index=dates[400:])

    # 网络B数据
    net_b_power = 60 + np.sin(np.arange(500) * 2 * np.pi / 24) * 20 + np.random.randn(500) * 8
    train_b = pd.DataFrame({'net_power_mw': net_b_power[:400]}, index=dates[:400])
    val_b = pd.DataFrame({'net_power_mw': net_b_power[400:]}, index=dates[400:])

    # 网络C数据
    net_c_power = 40 + np.sin(np.arange(500) * 2 * np.pi / 24) * 15 + np.random.randn(500) * 5
    train_c = pd.DataFrame({'net_power_mw': net_c_power[:400]}, index=dates[:400])
    val_c = pd.DataFrame({'net_power_mw': net_c_power[400:]}, index=dates[400:])

    # 数据集字典
    train_datasets = {
        'network_a': train_a,
        'network_b': train_b,
        'network_c': train_c
    }

    val_datasets = {
        'network_a': val_a,
        'network_b': val_b,
        'network_c': val_c
    }

    # 模型工厂
    def create_model():
        model = AutoformerPredictor()
        model.create_model()
        return model

    # 运行联邦学习
    history = run_federated_prediction(
        train_datasets=train_datasets,
        val_datasets=val_datasets,
        model_factory=create_model
    )

    print("\n联邦学习测试完成!")


class FedAttStrategy(FedAvg):
    """
    FedAtt: 多头注意力联邦聚合策略
    基于客户端模型参数相似度的注意力加权聚合
    """

    def __init__(self,
                 num_heads: int = 4,
                 embed_dim: int = 128,
                 temperature: float = 0.1,
                 **kwargs):
        """
        初始化FedAtt策略

        Args:
            num_heads: 注意力头数
            embed_dim: 嵌入维度
            temperature: 注意力温度系数（越小越sharp）
            **kwargs: FedAvg参数
        """
        super().__init__(**kwargs)
        self.num_heads = num_heads
        self.embed_dim = embed_dim
        self.temperature = temperature

        # 注意：使用真实参数相似度，不使用随机初始化投影矩阵

        print(f"[FedAtt] 初始化多头注意力聚合策略:")
        print(f"  注意力头数: {num_heads}")
        print(f"  嵌入维度: {embed_dim}")
        print(f"  温度系数: {temperature}")
        print(f"  方法: 基于真实参数余弦相似度（无随机初始化）")

    def aggregate_fit(self,
                     server_round: int,
                     results: List[Tuple],
                     failures: List[Tuple]) -> Tuple:
        """
        聚合客户端参数（覆写FedAvg方法）

        Args:
            server_round: 当前轮次
            results: [(client, (parameters, num_examples)), ...]
            failures: 失败的客户端

        Returns:
            (aggregated_parameters, metrics)
        """
        if not results:
            return None, {}

        # 1. 提取参数和样本数
        weights_results = [
            (parameters, num_examples)
            for _, (parameters, num_examples) in results
        ]

        # 2. 如果只有1个客户端，直接返回
        if len(weights_results) == 1:
            return weights_results[0][0], {}

        # 3. 计算多头注意力权重
        try:
            attention_weights = self._compute_attention_weights(weights_results)

            # 4. 基于注意力的加权聚合
            aggregated_params = self._attention_weighted_aggregate(
                weights_results,
                attention_weights
            )

            print(f"[FedAtt Round {server_round}] 注意力权重: {attention_weights.flatten()[:3]}...")

        except Exception as e:
            print(f"[FedAtt] 注意力计算失败，回退到FedAvg: {e}")
            # 回退到标准FedAvg
            aggregated_params = self._fedavg_aggregate(weights_results)

        return aggregated_params, {}

    def _compute_attention_weights(self,
                                   weights_results: List[Tuple]) -> np.ndarray:
        """
        计算基于真实参数相似度的注意力权重（无随机投影）

        Args:
            weights_results: [(parameters, num_examples), ...]

        Returns:
            attention_weights: [num_clients, num_clients] 注意力矩阵
        """
        num_clients = len(weights_results)

        # 1. 提取并标准化真实参数向量
        param_vectors = []
        for params, _ in weights_results:
            # 将参数列表展平为一维向量
            flat_params = self._flatten_parameters(params)

            # 截断或填充到embed_dim维度
            if len(flat_params) > self.embed_dim:
                param_vec = flat_params[:self.embed_dim]
            else:
                param_vec = np.pad(flat_params, (0, self.embed_dim - len(flat_params)))

            # L2标准化（单位向量，用于余弦相似度）
            norm = np.linalg.norm(param_vec) + 1e-8
            param_vec = param_vec / norm

            param_vectors.append(param_vec)

        param_matrix = np.array(param_vectors)  # [num_clients, embed_dim]

        # 2. 计算真实参数的余弦相似度矩阵
        # similarity[i,j] = param_i · param_j (已标准化，直接点积即余弦相似度)
        similarity_matrix = param_matrix @ param_matrix.T  # [num_clients, num_clients]

        # 3. 温度缩放 + Softmax得到注意力权重
        attention_weights = self._softmax(similarity_matrix / self.temperature, axis=1)

        return attention_weights  # [num_clients, num_clients]

    def _attention_weighted_aggregate(self,
                                     weights_results: List[Tuple],
                                     attention_weights: np.ndarray):
        """
        基于注意力权重的参数聚合

        Args:
            weights_results: [(parameters, num_examples), ...]
            attention_weights: [num_clients, num_clients]

        Returns:
            aggregated_parameters
        """
        num_clients = len(weights_results)

        # 对每个客户端，使用其对应的注意力权重聚合所有客户端参数
        # 简化：使用平均注意力权重
        avg_attention = attention_weights.mean(axis=0)  # [num_clients]

        # 归一化注意力权重
        avg_attention = avg_attention / avg_attention.sum()

        # 加权聚合
        aggregated = []

        # 遍历每一层参数
        num_layers = len(weights_results[0][0])

        for layer_idx in range(num_layers):
            # 提取该层的所有客户端参数
            layer_params = [params[layer_idx] for params, _ in weights_results]

            # 加权求和
            weighted_sum = np.zeros_like(layer_params[0])
            for client_idx, params in enumerate(layer_params):
                weighted_sum += avg_attention[client_idx] * params

            aggregated.append(weighted_sum)

        return aggregated

    def _fedavg_aggregate(self, weights_results: List[Tuple]):
        """
        标准FedAvg聚合（回退方法）

        Args:
            weights_results: [(parameters, num_examples), ...]

        Returns:
            aggregated_parameters
        """
        # 计算总样本数
        total_examples = sum([num for _, num in weights_results])

        # 加权平均
        aggregated = []
        num_layers = len(weights_results[0][0])

        for layer_idx in range(num_layers):
            weighted_sum = np.zeros_like(weights_results[0][0][layer_idx])

            for params, num_examples in weights_results:
                weight = num_examples / total_examples
                weighted_sum += weight * params[layer_idx]

            aggregated.append(weighted_sum)

        return aggregated

    @staticmethod
    def _flatten_parameters(params) -> np.ndarray:
        """
        展平参数列表为一维向量（增强版，支持多种输入格式）

        Args:
            params: 参数列表、字典或其他可迭代对象

        Returns:
            flat_params: 一维numpy数组
        """
        flat_list = []

        # 处理字典类型（兼容旧版本）
        if isinstance(params, dict):
            params = list(params.values())

        # 处理列表或其他可迭代类型
        if hasattr(params, '__iter__'):
            for p in params:
                if isinstance(p, np.ndarray):
                    flat_list.append(p.flatten())
                elif hasattr(p, 'detach'):  # PyTorch Tensor
                    flat_list.append(p.detach().cpu().numpy().flatten())
                elif isinstance(p, (list, tuple)):  # 嵌套列表
                    for sub_p in p:
                        if isinstance(sub_p, np.ndarray):
                            flat_list.append(sub_p.flatten())

        # 如果仍然为空，抛出详细错误信息
        if len(flat_list) == 0:
            raise ValueError(
                f"[FedAtt] 无法展平参数！\n"
                f"  参数类型: {type(params)}\n"
                f"  参数长度: {len(params) if hasattr(params, '__len__') else 'N/A'}\n"
                f"  第一个元素类型: {type(params[0]) if hasattr(params, '__getitem__') and len(params) > 0 else 'N/A'}\n"
                f"  建议检查 get_model_parameters() 的返回格式"
            )

        return np.concatenate(flat_list)

    @staticmethod
    def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
        """
        Softmax函数

        Args:
            x: 输入数组
            axis: 归一化轴

        Returns:
            softmax结果
        """
        exp_x = np.exp(x - np.max(x, axis=axis, keepdims=True))
        return exp_x / np.sum(exp_x, axis=axis, keepdims=True)
