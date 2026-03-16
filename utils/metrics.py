"""
性能指标计算模块
提供预测、经济、安全等各类评估指标
"""

import numpy as np
from typing import Dict, List, Tuple
import pandas as pd


class PredictionMetrics:
    """预测性能指标"""

    @staticmethod
    def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """均方根误差"""
        return np.sqrt(np.mean((y_true - y_pred) ** 2))

    @staticmethod
    def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """平均绝对误差"""
        return np.mean(np.abs(y_true - y_pred))

    @staticmethod
    def mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """平均绝对百分比误差"""
        mask = y_true != 0
        return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100

    @staticmethod
    def quantile_coverage(y_true: np.ndarray, y_lower: np.ndarray, y_upper: np.ndarray) -> float:
        """
        分位数覆盖率

        Args:
            y_true: 真实值
            y_lower: 下界预测
            y_upper: 上界预测

        Returns:
            覆盖率(0-1之间)
        """
        coverage = np.mean((y_true >= y_lower) & (y_true <= y_upper))
        return coverage

    @staticmethod
    def interval_width(y_lower: np.ndarray, y_upper: np.ndarray) -> float:
        """预测区间平均宽度"""
        return np.mean(y_upper - y_lower)

    @staticmethod
    def evaluate_all(y_true: np.ndarray, y_pred: np.ndarray,
                     y_lower: np.ndarray = None, y_upper: np.ndarray = None) -> Dict[str, float]:
        """
        计算所有预测指标

        Args:
            y_true: 真实值
            y_pred: 预测值
            y_lower: 下界(可选)
            y_upper: 上界(可选)

        Returns:
            指标字典
        """
        metrics = {
            'RMSE': PredictionMetrics.rmse(y_true, y_pred),
            'MAE': PredictionMetrics.mae(y_true, y_pred),
            'MAPE': PredictionMetrics.mape(y_true, y_pred),
        }

        if y_lower is not None and y_upper is not None:
            metrics['Quantile_Coverage'] = PredictionMetrics.quantile_coverage(
                y_true, y_lower, y_upper)
            metrics['Interval_Width'] = PredictionMetrics.interval_width(
                y_lower, y_upper)

        return metrics


class EconomicMetrics:
    """经济性能指标"""

    @staticmethod
    def total_cost(generation_cost: float, purchase_cost: float,
                   loss_cost: float, penalty_cost: float = 0) -> float:
        """总成本"""
        return generation_cost + purchase_cost + loss_cost + penalty_cost

    @staticmethod
    def cost_reduction(baseline_cost: float, optimized_cost: float) -> float:
        """成本降低率(%)"""
        return ((baseline_cost - optimized_cost) / baseline_cost) * 100

    @staticmethod
    def revenue(price: np.ndarray, power_sold: np.ndarray) -> float:
        """售电收益"""
        return np.sum(price * power_sold)

    @staticmethod
    def net_profit(revenue: float, cost: float) -> float:
        """净收益"""
        return revenue - cost

    @staticmethod
    def evaluate_economic(results: Dict) -> Dict[str, float]:
        """
        计算经济指标

        Args:
            results: 包含成本、收益等信息的字典

        Returns:
            经济指标字典
        """
        metrics = {
            'Total_Cost': results.get('total_cost', 0),
            'Revenue': results.get('revenue', 0),
            'Net_Profit': results.get('revenue', 0) - results.get('total_cost', 0),
        }

        if 'baseline_cost' in results:
            metrics['Cost_Reduction_%'] = EconomicMetrics.cost_reduction(
                results['baseline_cost'], results['total_cost'])

        return metrics


class SafetyMetrics:
    """安全性能指标"""

    @staticmethod
    def voltage_violation_rate(voltages: np.ndarray, v_min: float = 0.95,
                                v_max: float = 1.05) -> float:
        """
        电压越界率

        Args:
            voltages: 电压序列(标幺值)
            v_min: 最低电压限制
            v_max: 最高电压限制

        Returns:
            越界率(%)
        """
        violations = np.sum((voltages < v_min) | (voltages > v_max))
        return (violations / len(voltages)) * 100

    @staticmethod
    def opf_success_rate(opf_results: List[bool]) -> float:
        """OPF成功率"""
        return (sum(opf_results) / len(opf_results)) * 100

    @staticmethod
    def convergence_rate(convergence_flags: List[bool]) -> float:
        """博弈收敛率"""
        return (sum(convergence_flags) / len(convergence_flags)) * 100

    @staticmethod
    def thermal_violation_rate(line_loading: np.ndarray, threshold: float = 1.0) -> float:
        """
        线路过载率

        Args:
            line_loading: 线路负载率序列
            threshold: 过载阈值

        Returns:
            过载率(%)
        """
        violations = np.sum(line_loading > threshold)
        return (violations / len(line_loading)) * 100

    @staticmethod
    def evaluate_safety(results: Dict) -> Dict[str, float]:
        """
        计算安全指标

        Args:
            results: 包含电压、潮流等信息的字典

        Returns:
            安全指标字典
        """
        metrics = {}

        if 'voltages' in results:
            metrics['Voltage_Violation_%'] = SafetyMetrics.voltage_violation_rate(
                results['voltages'])

        if 'opf_results' in results:
            metrics['OPF_Success_%'] = SafetyMetrics.opf_success_rate(
                results['opf_results'])

        if 'convergence_flags' in results:
            metrics['Convergence_%'] = SafetyMetrics.convergence_rate(
                results['convergence_flags'])

        if 'line_loading' in results:
            metrics['Thermal_Violation_%'] = SafetyMetrics.thermal_violation_rate(
                results['line_loading'])

        return metrics


class EfficiencyMetrics:
    """效率性能指标"""

    @staticmethod
    def average_iteration_time(iteration_times: List[float]) -> float:
        """平均迭代时间(秒)"""
        return np.mean(iteration_times)

    @staticmethod
    def total_simulation_time(start_time: float, end_time: float) -> float:
        """总仿真时间(秒)"""
        return end_time - start_time

    @staticmethod
    def convergence_iterations(iteration_counts: List[int]) -> float:
        """平均收敛迭代次数"""
        return np.mean(iteration_counts)

    @staticmethod
    def evaluate_efficiency(results: Dict) -> Dict[str, float]:
        """
        计算效率指标

        Args:
            results: 包含时间、迭代次数等信息的字典

        Returns:
            效率指标字典
        """
        metrics = {}

        if 'iteration_times' in results:
            metrics['Avg_Iteration_Time_s'] = EfficiencyMetrics.average_iteration_time(
                results['iteration_times'])

        if 'start_time' in results and 'end_time' in results:
            metrics['Total_Time_s'] = EfficiencyMetrics.total_simulation_time(
                results['start_time'], results['end_time'])

        if 'iteration_counts' in results:
            metrics['Avg_Convergence_Iterations'] = EfficiencyMetrics.convergence_iterations(
                results['iteration_counts'])

        return metrics


class MetricsEvaluator:
    """综合指标评估器"""

    def __init__(self):
        self.prediction_metrics = PredictionMetrics()
        self.economic_metrics = EconomicMetrics()
        self.safety_metrics = SafetyMetrics()
        self.efficiency_metrics = EfficiencyMetrics()

    def evaluate_all(self, results: Dict) -> Dict[str, Dict[str, float]]:
        """
        计算所有指标

        Args:
            results: 仿真结果字典

        Returns:
            分类指标字典
        """
        all_metrics = {}

        # 预测指标
        if 'y_true' in results and 'y_pred' in results:
            all_metrics['Prediction'] = self.prediction_metrics.evaluate_all(
                results['y_true'], results['y_pred'],
                results.get('y_lower'), results.get('y_upper')
            )

        # 经济指标
        all_metrics['Economic'] = self.economic_metrics.evaluate_economic(results)

        # 安全指标
        all_metrics['Safety'] = self.safety_metrics.evaluate_safety(results)

        # 效率指标
        all_metrics['Efficiency'] = self.efficiency_metrics.evaluate_efficiency(results)

        return all_metrics

    def print_metrics(self, metrics: Dict[str, Dict[str, float]]):
        """打印指标"""
        for category, values in metrics.items():
            print(f"\n{'='*50}")
            print(f"{category} Metrics:")
            print(f"{'='*50}")
            for metric_name, metric_value in values.items():
                print(f"{metric_name:30s}: {metric_value:10.4f}")

    def save_metrics(self, metrics: Dict[str, Dict[str, float]], filepath: str):
        """保存指标到CSV文件"""
        # 展平嵌套字典
        flat_metrics = {}
        for category, values in metrics.items():
            for metric_name, metric_value in values.items():
                flat_metrics[f"{category}_{metric_name}"] = metric_value

        # 转换为DataFrame并保存
        df = pd.DataFrame([flat_metrics])
        df.to_csv(filepath, index=False)
        print(f"Metrics saved to {filepath}")


if __name__ == "__main__":
    # 测试指标计算
    evaluator = MetricsEvaluator()

    # 模拟结果
    test_results = {
        'y_true': np.array([100, 150, 120, 180, 200]),
        'y_pred': np.array([95, 155, 115, 175, 205]),
        'y_lower': np.array([90, 145, 110, 170, 195]),
        'y_upper': np.array([105, 165, 125, 185, 215]),
        'total_cost': 82000,
        'revenue': 95000,
        'baseline_cost': 100000,
        'voltages': np.random.uniform(0.95, 1.05, 100),
        'opf_results': [True] * 45 + [False] * 5,
        'convergence_flags': [True] * 48 + [False] * 2,
        'iteration_times': np.random.uniform(0.5, 2.0, 50).tolist(),
        'start_time': 0.0,
        'end_time': 120.5,
    }

    metrics = evaluator.evaluate_all(test_results)
    evaluator.print_metrics(metrics)
