"""
分位数预测模块
使用分位数回归预测区间(上下界)而非点预测
增强版: 使用GradientBoosting + 丰富时间特征提升预测质量
"""

import numpy as np
import pandas as pd
from typing import Tuple, Dict
from sklearn.ensemble import GradientBoostingRegressor
import yaml


class QuantilePredictor:
    """分位数预测器 - 预测区间"""

    def __init__(self, config_path: str = "utils/config.yaml"):
        """
        初始化分位数预测器

        Args:
            config_path: 配置文件路径
        """
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)

        self.quantile_config = self.config['prediction']['quantile']

        self.lower_q = self.quantile_config['lower_quantile']  # 0.05
        self.upper_q = self.quantile_config['upper_quantile']  # 0.95

        self.model_lower = None
        self.model_upper = None
        self.model_median = None

        self.is_fitted = False
        self.history_hours = None  # 保存训练时使用的历史窗口
        self.use_time_features = None  # 保存是否使用时间特征

    def prepare_features(self, df: pd.DataFrame,
                         history_hours: int = 24) -> Tuple[np.ndarray, np.ndarray]:
        """
        准备特征和目标(增强版 - 添加丰富时间特征)

        Args:
            df: 输入数据
            history_hours: 历史窗口长度

        Returns:
            (X, y) - 特征矩阵和目标向量
        """
        target_col = 'net_power_mw' if 'net_power_mw' in df.columns else df.columns[0]
        y = df[target_col].values

        # 使用滞后特征
        X_list = []
        y_list = []

        for i in range(history_hours, len(y)):
            # 1. 历史值作为特征(多个滞后期)
            lag_features = []
            lag_features.extend(y[i-history_hours:i])  # 完整历史窗口

            # 2. 统计特征
            recent_window = y[i-24:i]  # 最近24小时
            lag_features.append(np.mean(recent_window))  # 均值
            lag_features.append(np.std(recent_window))   # 标准差
            lag_features.append(np.max(recent_window))   # 最大值
            lag_features.append(np.min(recent_window))   # 最小值

            # 3. 时间特征(增强版)
            if df.index[i].hour is not None:  # 使用时间索引
                time_idx = df.index[i]
                # 小时 (周期性编码)
                hour_sin = np.sin(2 * np.pi * time_idx.hour / 24)
                hour_cos = np.cos(2 * np.pi * time_idx.hour / 24)
                lag_features.extend([hour_sin, hour_cos])

                # 星期 (周期性编码)
                dow_sin = np.sin(2 * np.pi * time_idx.dayofweek / 7)
                dow_cos = np.cos(2 * np.pi * time_idx.dayofweek / 7)
                lag_features.extend([dow_sin, dow_cos])

                # 月份 (周期性编码)
                month_sin = np.sin(2 * np.pi * time_idx.month / 12)
                month_cos = np.cos(2 * np.pi * time_idx.month / 12)
                lag_features.extend([month_sin, month_cos])

                # 是否工作日
                is_weekend = 1.0 if time_idx.dayofweek >= 5 else 0.0
                lag_features.append(is_weekend)

            features = np.array(lag_features)
            X_list.append(features)
            y_list.append(y[i])

        X = np.array(X_list)
        y = np.array(y_list)

        return X, y

    def fit(self, train_df: pd.DataFrame, history_hours: int = 24):
        """
        训练三个分位数回归模型(下界/中位数/上界)
        使用GradientBoostingRegressor提升非线性建模能力

        Args:
            train_df: 训练数据
            history_hours: 历史窗口
        """
        print("训练分位数回归模型...")

        # 保存训练配置
        self.history_hours = history_hours
        self.use_time_features = True  # 始终使用时间特征

        # 准备数据
        X, y = self.prepare_features(train_df, history_hours)

        print(f"  训练样本数: {len(X)}")
        print(f"  特征维度: {X.shape[1]}")
        print(f"  使用时间特征: {self.use_time_features}")

        # 使用GradientBoosting训练三个分位数模型
        # 下分位数模型
        print(f"  训练下分位数模型 (q={self.lower_q})...")
        self.model_lower = GradientBoostingRegressor(
            loss='quantile',
            alpha=self.lower_q,
            n_estimators=200,
            max_depth=5,
            learning_rate=0.05,
            random_state=42
        )
        self.model_lower.fit(X, y)

        # 训练中位数模型
        print(f"  训练中位数模型 (q=0.5)...")
        self.model_median = GradientBoostingRegressor(
            loss='quantile',
            alpha=0.5,
            n_estimators=200,
            max_depth=5,
            learning_rate=0.05,
            random_state=42
        )
        self.model_median.fit(X, y)

        # 训练上分位数模型
        print(f"  训练上分位数模型 (q={self.upper_q})...")
        self.model_upper = GradientBoostingRegressor(
            loss='quantile',
            alpha=self.upper_q,
            n_estimators=200,
            max_depth=5,
            learning_rate=0.05,
            random_state=42
        )
        self.model_upper.fit(X, y)

        self.is_fitted = True
        print("分位数模型训练完成!")

    def predict_interval(self, history_df: pd.DataFrame,
                        history_hours: int = None) -> Dict[str, np.ndarray]:
        """
        预测区间(下界/中位数/上界)

        Args:
            history_df: 历史数据
            history_hours: 历史窗口(如果为None,使用训练时的值)

        Returns:
            包含lower/median/upper的字典
        """
        if not self.is_fitted:
            raise ValueError("模型尚未训练,请先调用fit()")

        # 使用训练时的配置
        if history_hours is None:
            history_hours = self.history_hours

        # 准备特征
        target_col = 'net_power_mw' if 'net_power_mw' in history_df.columns else history_df.columns[0]
        y_hist = history_df[target_col].values[-history_hours:]

        # 构建特征向量 - 必须与训练时一致
        lag_features = []

        # 1. 历史值
        lag_features.extend(y_hist)

        # 2. 统计特征
        recent_window = y_hist[-24:] if len(y_hist) >= 24 else y_hist
        lag_features.append(np.mean(recent_window))
        lag_features.append(np.std(recent_window))
        lag_features.append(np.max(recent_window))
        lag_features.append(np.min(recent_window))

        # 3. 时间特征(增强版)
        if history_df.index[-1].hour is not None:
            time_idx = history_df.index[-1]
            # 小时 (周期性编码)
            hour_sin = np.sin(2 * np.pi * time_idx.hour / 24)
            hour_cos = np.cos(2 * np.pi * time_idx.hour / 24)
            lag_features.extend([hour_sin, hour_cos])

            # 星期 (周期性编码)
            dow_sin = np.sin(2 * np.pi * time_idx.dayofweek / 7)
            dow_cos = np.cos(2 * np.pi * time_idx.dayofweek / 7)
            lag_features.extend([dow_sin, dow_cos])

            # 月份 (周期性编码)
            month_sin = np.sin(2 * np.pi * time_idx.month / 12)
            month_cos = np.cos(2 * np.pi * time_idx.month / 12)
            lag_features.extend([month_sin, month_cos])

            # 是否工作日
            is_weekend = 1.0 if time_idx.dayofweek >= 5 else 0.0
            lag_features.append(is_weekend)

        X_pred = np.array(lag_features).reshape(1, -1)

        # 预测三个分位数
        pred_lower = self.model_lower.predict(X_pred)[0]
        pred_median = self.model_median.predict(X_pred)[0]
        pred_upper = self.model_upper.predict(X_pred)[0]

        # 确保顺序正确: lower < median < upper
        pred_lower = min(pred_lower, pred_median)
        pred_upper = max(pred_upper, pred_median)

        return {
            'lower': pred_lower,
            'median': pred_median,
            'upper': pred_upper,
            'interval_width': pred_upper - pred_lower
        }

    def predict_multi_step(self, history_df: pd.DataFrame,
                          horizon: int = 24,
                          history_hours: int = None,
                          method: str = 'direct') -> Dict[str, np.ndarray]:
        """
        多步预测区间

        Args:
            history_df: 历史数据
            horizon: 预测步数
            history_hours: 历史窗口(如果为None,使用训练时的值)
            method: 'direct'(直接预测,推荐) 或 'recursive'(递归预测)

        Returns:
            包含lower/median/upper数组的字典
        """
        if method == 'direct':
            return self._predict_multi_step_direct(history_df, horizon, history_hours)
        else:
            return self._predict_multi_step_recursive(history_df, horizon, history_hours)

    def _predict_multi_step_direct(self, history_df: pd.DataFrame,
                                   horizon: int = 24,
                                   history_hours: int = None) -> Dict[str, np.ndarray]:
        """
        直接多步预测(推荐) - 为每个未来时刻单独预测,避免误差累积

        Args:
            history_df: 历史数据
            horizon: 预测步数
            history_hours: 历史窗口

        Returns:
            包含lower/median/upper数组的字典
        """
        # 使用训练时的配置
        if history_hours is None:
            history_hours = self.history_hours

        # 准备历史数据
        target_col = 'net_power_mw' if 'net_power_mw' in history_df.columns else history_df.columns[0]
        y_hist = history_df[target_col].values[-history_hours:]

        # 统计特征(在所有时段共享)
        recent_window = y_hist[-24:] if len(y_hist) >= 24 else y_hist
        stat_mean = np.mean(recent_window)
        stat_std = np.std(recent_window)
        stat_max = np.max(recent_window)
        stat_min = np.min(recent_window)

        lower_pred = []
        median_pred = []
        upper_pred = []

        last_time = history_df.index[-1]

        # 为每个未来时刻单独预测
        for step in range(horizon):
            # 计算未来时刻
            future_time = last_time + pd.Timedelta(hours=step+1)

            # 构建特征向量
            lag_features = []

            # 1. 历史值
            lag_features.extend(y_hist)

            # 2. 统计特征
            lag_features.extend([stat_mean, stat_std, stat_max, stat_min])

            # 3. 未来时刻的时间特征(关键改进!)
            hour_sin = np.sin(2 * np.pi * future_time.hour / 24)
            hour_cos = np.cos(2 * np.pi * future_time.hour / 24)
            lag_features.extend([hour_sin, hour_cos])

            dow_sin = np.sin(2 * np.pi * future_time.dayofweek / 7)
            dow_cos = np.cos(2 * np.pi * future_time.dayofweek / 7)
            lag_features.extend([dow_sin, dow_cos])

            month_sin = np.sin(2 * np.pi * future_time.month / 12)
            month_cos = np.cos(2 * np.pi * future_time.month / 12)
            lag_features.extend([month_sin, month_cos])

            is_weekend = 1.0 if future_time.dayofweek >= 5 else 0.0
            lag_features.append(is_weekend)

            X_pred = np.array(lag_features).reshape(1, -1)

            # 预测三个分位数
            pred_lower = self.model_lower.predict(X_pred)[0]
            pred_median = self.model_median.predict(X_pred)[0]
            pred_upper = self.model_upper.predict(X_pred)[0]

            # 确保顺序正确
            pred_lower = min(pred_lower, pred_median)
            pred_upper = max(pred_upper, pred_median)

            lower_pred.append(pred_lower)
            median_pred.append(pred_median)
            upper_pred.append(pred_upper)

        return {
            'lower': np.array(lower_pred),
            'median': np.array(median_pred),
            'upper': np.array(upper_pred)
        }

    def _predict_multi_step_recursive(self, history_df: pd.DataFrame,
                                      horizon: int = 24,
                                      history_hours: int = None) -> Dict[str, np.ndarray]:
        """
        递归多步预测(旧方法,保留用于对比)

        Args:
            history_df: 历史数据
            horizon: 预测步数
            history_hours: 历史窗口

        Returns:
            包含lower/median/upper数组的字典
        """
        # 使用训练时的配置
        if history_hours is None:
            history_hours = self.history_hours

        lower_pred = []
        median_pred = []
        upper_pred = []

        # 使用递归预测策略
        current_history = history_df.copy()

        for step in range(horizon):
            # 预测下一步
            interval = self.predict_interval(current_history, history_hours)

            lower_pred.append(interval['lower'])
            median_pred.append(interval['median'])
            upper_pred.append(interval['upper'])

            # 更新历史(使用中位数预测值)
            # 创建新的时间戳
            last_time = current_history.index[-1]
            new_time = last_time + pd.Timedelta(hours=1)

            # 添加预测值到历史
            new_row = pd.DataFrame({
                'net_power_mw': [interval['median']]
            }, index=[new_time])

            current_history = pd.concat([current_history, new_row])

        return {
            'lower': np.array(lower_pred),
            'median': np.array(median_pred),
            'upper': np.array(upper_pred)
        }

    def evaluate_coverage(self, y_true: np.ndarray,
                         pred_lower: np.ndarray,
                         pred_upper: np.ndarray) -> Dict[str, float]:
        """
        评估预测区间覆盖率

        Args:
            y_true: 真实值
            pred_lower: 预测下界
            pred_upper: 预测上界

        Returns:
            评估指标字典
        """
        # 计算覆盖率
        coverage = np.mean((y_true >= pred_lower) & (y_true <= pred_upper))

        # 计算平均区间宽度
        avg_width = np.mean(pred_upper - pred_lower)

        # 计算PICP (Prediction Interval Coverage Probability)
        # 理论覆盖率
        nominal_coverage = self.upper_q - self.lower_q

        return {
            'coverage': coverage,
            'nominal_coverage': nominal_coverage,
            'avg_interval_width': avg_width,
            'coverage_error': abs(coverage - nominal_coverage)
        }


class CombinedPredictor:
    """组合预测器 - 结合Autoformer点预测和分位数区间预测"""

    def __init__(self, autoformer_pred, quantile_pred):
        """
        初始化组合预测器

        Args:
            autoformer_pred: Autoformer预测器
            quantile_pred: 分位数预测器
        """
        self.autoformer = autoformer_pred
        self.quantile = quantile_pred

    def predict_with_interval(self, history_df: pd.DataFrame,
                              horizon: int = 24) -> Dict[str, np.ndarray]:
        """
        预测带区间的未来值

        Args:
            history_df: 历史数据
            horizon: 预测时长

        Returns:
            包含mean/lower/upper的预测字典
        """
        # Autoformer点预测
        mean_pred = self.autoformer.predict(history_df)

        # 分位数区间预测
        quantile_results = self.quantile.predict_multi_step(
            history_df, horizon=horizon
        )

        # 组合结果
        # 使用Autoformer作为均值,分位数区间调整宽度
        interval_width = quantile_results['upper'] - quantile_results['lower']

        # 以Autoformer预测为中心,用分位数宽度构建区间
        lower = mean_pred - interval_width / 2
        upper = mean_pred + interval_width / 2

        return {
            'mean': mean_pred,
            'lower': lower,
            'upper': upper,
            'quantile_lower': quantile_results['lower'],
            'quantile_median': quantile_results['median'],
            'quantile_upper': quantile_results['upper']
        }


if __name__ == "__main__":
    # 测试分位数预测器
    print("="*60)
    print("测试分位数预测器")
    print("="*60)

    # 创建模拟数据
    np.random.seed(42)
    dates = pd.date_range('2023-01-01', periods=1000, freq='H')
    net_power = 100 + np.sin(np.arange(1000) * 2 * np.pi / 24) * 30 + np.random.randn(1000) * 15

    df = pd.DataFrame({
        'net_power_mw': net_power,
        'hour': dates.hour,
        'day_of_week': dates.dayofweek,
        'month': dates.month
    }, index=dates)

    # 划分数据
    train_df = df.iloc[:800]
    test_df = df.iloc[800:]

    # 训练分位数模型
    predictor = QuantilePredictor()
    predictor.fit(train_df, history_hours=24)

    # 单步预测
    print("\n单步预测:")
    history = df.iloc[750:774]
    interval = predictor.predict_interval(history)
    print(f"  下界: {interval['lower']:.2f} MW")
    print(f"  中位数: {interval['median']:.2f} MW")
    print(f"  上界: {interval['upper']:.2f} MW")
    print(f"  区间宽度: {interval['interval_width']:.2f} MW")

    # 多步预测
    print("\n多步预测 (24小时):")
    multi_interval = predictor.predict_multi_step(history, horizon=24)
    print(f"  下界均值: {multi_interval['lower'].mean():.2f} MW")
    print(f"  中位数均值: {multi_interval['median'].mean():.2f} MW")
    print(f"  上界均值: {multi_interval['upper'].mean():.2f} MW")

    # 评估覆盖率
    y_true = test_df['net_power_mw'].values[:24]
    metrics = predictor.evaluate_coverage(
        y_true,
        multi_interval['lower'],
        multi_interval['upper']
    )
    print("\n覆盖率评估:")
    print(f"  实际覆盖率: {metrics['coverage']:.2%}")
    print(f"  理论覆盖率: {metrics['nominal_coverage']:.2%}")
    print(f"  覆盖率误差: {metrics['coverage_error']:.2%}")
    print(f"  平均区间宽度: {metrics['avg_interval_width']:.2f} MW")
