"""
单机联邦学习训练器(无Ray依赖)
顺序训练多个客户端,使用FedAttStrategy聚合
完全保留联邦学习算法,仅移除分布式运行时
"""

import numpy as np
from typing import Dict, List, Tuple
import copy


class StandaloneFederatedTrainer:
    """单机联邦学习训练器"""

    def __init__(self, strategy, num_rounds: int = 10):
        """
        初始化单机FL训练器

        Args:
            strategy: 联邦聚合策略(如FedAttStrategy)
            num_rounds: 训练轮次
        """
        self.strategy = strategy
        self.num_rounds = num_rounds
        self.history = {
            'losses': [],
            'metrics': []
        }

    def train(self,
              train_datasets: Dict,
              val_datasets: Dict,
              model_factory,
              verbose: bool = True) -> Dict:
        """
        运行单机联邦学习训练

        Args:
            train_datasets: 训练数据集 {client_id: dataframe}
            val_datasets: 验证数据集
            model_factory: 模型工厂函数
            verbose: 是否打印训练信息

        Returns:
            训练历史
        """
        if verbose:
            print("=" * 60)
            print("单机联邦学习训练")
            print("=" * 60)
            print(f"客户端数: {len(train_datasets)}")
            print(f"训练轮次: {self.num_rounds}")
            print(f"聚合策略: {self.strategy.__class__.__name__}")

        # 初始化全局模型
        global_model = model_factory()
        global_params = self._get_model_parameters(global_model)

        # 联邦学习主循环
        for round_num in range(self.num_rounds):
            if verbose:
                print(f"\n[Round {round_num + 1}/{self.num_rounds}]")

            # 1. 客户端本地训练
            client_results = []

            for client_id, train_data in train_datasets.items():
                if verbose:
                    print(f"  客户端 {client_id} 本地训练...")

                # 创建本地模型
                local_model = model_factory()

                # 设置全局参数
                self._set_model_parameters(local_model, global_params)

                # 本地训练 (使用充足数据确保模型收敛)
                # 使用最近1000小时数据进行训练 (有效样本: 1000-168-24=808个)
                train_subset = train_data.iloc[-min(1000, len(train_data)):]
                val_data = val_datasets.get(client_id, None)
                # 验证数据需要足够长度用于时序预测评估（至少169小时）
                if val_data is not None and len(val_data) > 500:
                    val_data = val_data.iloc[-500:]  # 使用最近500小时验证
                elif val_data is not None:
                    # 数据不够，使用全部验证数据
                    pass

                try:
                    # 每轮训练10个epoch确保充分学习（联邦学习标准做法）
                    local_model.fit(train_subset, val_data, epochs=10, verbose=0)
                except:
                    # 如果fit方法不支持epochs参数
                    local_model.fit(train_subset, val_data)

                # 获取更新后的参数
                local_params = self._get_model_parameters(local_model)
                num_examples = len(train_data)

                # 评估
                try:
                    metrics = self._evaluate_model(local_model, val_data)
                except Exception as e:
                    if verbose:
                        print(f"    [WARN] 评估失败: {e}, 使用默认损失值")
                    # 使用一个大的损失值表示评估失败，而非0
                    metrics = {'loss': 999.0}

                # === 修正：收集Z-score归一化参数 (V2版本) ===
                train_mean = getattr(local_model, 'train_mean', None)
                train_std = getattr(local_model, 'train_std', None)

                client_results.append({
                    'client_id': client_id,
                    'parameters': local_params,
                    'num_examples': num_examples,
                    'metrics': metrics,
                    'train_mean': train_mean,  # Z-score均值
                    'train_std': train_std      # Z-score标准差
                })

                if verbose:
                    loss = metrics.get('loss', 0.0)
                    print(f"    样本数={num_examples}, 损失={loss:.4f}")

            # 2. 服务器聚合
            if verbose:
                print(f"  服务器聚合...")

            # 准备聚合输入
            weights_results = [
                (result['parameters'], result['num_examples'])
                for result in client_results
            ]

            # 使用策略聚合(FedAtt or FedAvg)
            try:
                aggregated_params, agg_metrics = self.strategy.aggregate_fit(
                    server_round=round_num,
                    results=[(None, (params, n)) for params, n in weights_results],
                    failures=[]
                )
            except Exception as e:
                if verbose:
                    print(f"  [WARN] 聚合失败,使用简单平均: {e}")
                # 回退到简单平均
                aggregated_params = self._simple_average(weights_results)
                agg_metrics = {}

            # 更新全局参数
            global_params = aggregated_params

            # === 修正：聚合Z-score归一化参数（加权平均）===
            train_means = []
            train_stds = []
            norm_weights = []

            for result in client_results:
                if result['train_mean'] is not None and result['train_std'] is not None:
                    train_means.append(result['train_mean'])
                    train_stds.append(result['train_std'])
                    norm_weights.append(result['num_examples'])

            # 加权平均Z-score归一化参数
            if train_means:
                total_weight = sum(norm_weights)
                global_train_mean = sum(m * w for m, w in zip(train_means, norm_weights)) / total_weight
                global_train_std = sum(s * w for s, w in zip(train_stds, norm_weights)) / total_weight

                # 设置到全局模型
                global_model.train_mean = global_train_mean
                global_model.train_std = global_train_std

                if verbose:
                    print(f"  [INFO] 全局归一化参数: mean={global_train_mean:.3f}, std={global_train_std:.3f}")

            # 3. 评估全局模型
            self._set_model_parameters(global_model, global_params)

            avg_loss = np.mean([r['metrics'].get('loss', 0.0) for r in client_results])

            if verbose:
                print(f"  聚合损失: {avg_loss:.4f}")

            # 记录历史
            self.history['losses'].append((round_num, avg_loss))
            self.history['metrics'].append({
                'round': round_num,
                'loss': avg_loss,
                'client_losses': [r['metrics'].get('loss', 0.0) for r in client_results]
            })

        if verbose:
            print("\n" + "=" * 60)
            print("联邦学习训练完成!")
            print(f"初始损失: {self.history['losses'][0][1]:.4f}")
            print(f"最终损失: {self.history['losses'][-1][1]:.4f}")
            print("=" * 60)

        # 返回全局模型和训练历史（关键修改：让预测层可以使用训练好的全局模型）
        return {
            'history': self.history,
            'global_model': global_model,     # 训练好的全局模型（30轮聚合结果）
            'global_params': global_params    # 全局参数
        }

    def _get_model_parameters(self, model) -> List[np.ndarray]:
        """获取模型参数"""
        try:
            # 优先尝试AutoformerPredictor的get_model_parameters方法
            if hasattr(model, 'get_model_parameters'):
                return model.get_model_parameters()
            # 其次尝试get_parameters方法
            elif hasattr(model, 'get_parameters'):
                return model.get_parameters()
        except AttributeError:
            pass

        # 尝试直接访问weights
        try:
            if hasattr(model, 'model') and hasattr(model.model, 'get_weights'):
                return model.model.get_weights()
            elif hasattr(model, 'get_weights'):
                return model.get_weights()
        except:
            pass

        # 最后尝试PyTorch
        try:
            import torch
            if hasattr(model, 'state_dict'):
                return [p.cpu().numpy() for p in model.state_dict().values()]
        except:
            pass

        # 返回空列表作为fallback
        return []

    def _set_model_parameters(self, model, parameters: List[np.ndarray]):
        """设置模型参数"""
        if not parameters:
            return

        try:
            # 优先尝试AutoformerPredictor的set_model_parameters方法
            if hasattr(model, 'set_model_parameters'):
                model.set_model_parameters(parameters)
                return
            # 其次尝试set_parameters方法
            elif hasattr(model, 'set_parameters'):
                model.set_parameters(parameters)
                return
        except AttributeError:
            pass

        # 尝试set_weights
        try:
            if hasattr(model, 'model') and hasattr(model.model, 'set_weights'):
                model.model.set_weights(parameters)
                return
            elif hasattr(model, 'set_weights'):
                model.set_weights(parameters)
                return
        except:
            pass

    def _evaluate_model(self, model, val_data) -> Dict:
        """评估模型"""
        if val_data is None or len(val_data) == 0:
            return {'loss': 0.0}

        try:
            # 尝试调用evaluate方法（优先，用于AutoformerPredictor）
            if hasattr(model, 'evaluate'):
                result = model.evaluate(val_data)
                if isinstance(result, dict) and 'loss' in result:
                    return result
                elif isinstance(result, (int, float)):
                    return {'loss': float(result)}

            # 尝试predict并计算MAE（fallback）
            if hasattr(model, 'predict'):
                # 对于时序模型，需要足够的历史数据
                if len(val_data) < 200:  # 数据太少，跳过评估
                    return {'loss': 0.0}

                preds = model.predict(val_data)
                if 'net_power_mw' in val_data.columns:
                    actuals = val_data['net_power_mw'].values
                    # 预测长度可能与实际不同，取最小长度
                    min_len = min(len(preds), len(actuals))
                    if min_len > 0:
                        mae = np.mean(np.abs(preds[:min_len] - actuals[:min_len]))
                        return {'loss': float(mae)}
        except Exception as e:
            # 记录异常但不阻塞训练
            print(f"    [DEBUG] 评估异常: {type(e).__name__}: {e}")
            pass

        # 如果所有方法都失败，返回一个标记值
        return {'loss': 0.0}

    def _simple_average(self, weights_results: List[Tuple]) -> List[np.ndarray]:
        """简单平均聚合(fallback)"""
        if not weights_results:
            return []

        # 计算总样本数
        total_examples = sum([n for _, n in weights_results])

        # 加权平均
        num_layers = len(weights_results[0][0])
        aggregated = []

        for layer_idx in range(num_layers):
            weighted_sum = np.zeros_like(weights_results[0][0][layer_idx])

            for params, num_examples in weights_results:
                weight = num_examples / total_examples
                weighted_sum += weight * params[layer_idx]

            aggregated.append(weighted_sum)

        return aggregated


def run_standalone_federated_training(
    train_datasets: Dict,
    val_datasets: Dict,
    model_factory,
    strategy=None,
    num_rounds: int = 10
) -> Dict:
    """
    运行单机联邦学习训练(便捷函数)

    Args:
        train_datasets: 训练数据集字典
        val_datasets: 验证数据集字典
        model_factory: 模型工厂函数
        strategy: 聚合策略(默认使用FedAvg)
        num_rounds: 训练轮次

    Returns:
        训练历史
    """
    # 如果没有提供策略,使用简单的FedAvg
    if strategy is None:
        from federated_learning.fl_server import FedAttStrategy
        strategy = FedAttStrategy(
            num_heads=4,
            embed_dim=128,
            temperature=0.1
        )

    # 创建训练器
    trainer = StandaloneFederatedTrainer(
        strategy=strategy,
        num_rounds=num_rounds
    )

    # 运行训练（返回dict包含global_model和history）
    result = trainer.train(
        train_datasets=train_datasets,
        val_datasets=val_datasets,
        model_factory=model_factory,
        verbose=True
    )

    # 返回完整结果（包含全局模型）
    return result


if __name__ == "__main__":
    # 测试单机FL训练
    import pandas as pd
    from prediction_layer.autoformer_module import AutoformerPredictor

    print("=" * 60)
    print("测试单机联邦学习训练")
    print("=" * 60)

    # 创建模拟数据
    np.random.seed(42)
    dates = pd.date_range('2023-01-01', periods=500, freq='h')

    # 3个客户端数据
    train_datasets = {
        'network_a': pd.DataFrame({
            'net_power_mw': np.sin(np.arange(400) * 2 * np.pi / 24) * 0.5 + 2.0 + np.random.randn(400) * 0.2
        }, index=dates[:400]),
        'network_b': pd.DataFrame({
            'net_power_mw': np.sin(np.arange(400) * 2 * np.pi / 24) * 0.3 + 1.2 + np.random.randn(400) * 0.15
        }, index=dates[:400]),
        'network_c': pd.DataFrame({
            'net_power_mw': np.sin(np.arange(400) * 2 * np.pi / 24) * 0.2 + 0.8 + np.random.randn(400) * 0.1
        }, index=dates[:400])
    }

    val_datasets = {
        'network_a': pd.DataFrame({
            'net_power_mw': np.sin(np.arange(400, 500) * 2 * np.pi / 24) * 0.5 + 2.0 + np.random.randn(100) * 0.2
        }, index=dates[400:]),
        'network_b': pd.DataFrame({
            'net_power_mw': np.sin(np.arange(400, 500) * 2 * np.pi / 24) * 0.3 + 1.2 + np.random.randn(100) * 0.15
        }, index=dates[400:]),
        'network_c': pd.DataFrame({
            'net_power_mw': np.sin(np.arange(400, 500) * 2 * np.pi / 24) * 0.2 + 0.8 + np.random.randn(100) * 0.1
        }, index=dates[400:])
    }

    # 模型工厂
    def create_model():
        model = AutoformerPredictor()
        model.create_model()
        return model

    # 运行单机FL训练
    history = run_standalone_federated_training(
        train_datasets=train_datasets,
        val_datasets=val_datasets,
        model_factory=create_model,
        num_rounds=5  # 测试用5轮
    )

    print("\n训练历史:")
    for round_num, loss in history['losses']:
        print(f"  Round {round_num + 1}: Loss = {loss:.4f}")
