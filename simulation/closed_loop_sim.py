"""
闭环仿真引擎
整合预测层→博弈层→执行→反馈的完整闭环
支持日前24小时调度 + 日内1小时滚动优化
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
import yaml
from datetime import datetime, timedelta
import sys
sys.path.append('.')

# 预测层
from prediction_layer.autoformer_module import AutoformerPredictor
from prediction_layer.quantile_predictor import QuantilePredictor
from prediction_layer.opf_validator import OPFValidator

# 博弈层
from game_layer.stackelberg_game import StackelbergGame

# 网络模型 (MATPOWER版本)
from network_models.network_a_matpower import NetworkA_IEEE33
from network_models.network_b_matpower import NetworkB_CIGRE_MV
from network_models.network_c_matpower import NetworkC_Microgrid


class ClosedLoopSimulator:
    """闭环仿真引擎"""

    def __init__(self, config_path: str = "utils/config.yaml"):
        """
        初始化仿真引擎

        Args:
            config_path: 配置文件路径
        """
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)

        # 创建网络模型
        print("创建电网模型...")
        self.net_a = NetworkA_IEEE33(config_path)
        self.net_b = NetworkB_CIGRE_MV(config_path)
        self.net_c = NetworkC_Microgrid(config_path)

        self.net_a.build_network()
        self.net_b.build_network()
        self.net_c.build_network()

        # 创建预测模块
        print("创建预测模块...")
        self.predictor = None  # 延迟创建，训练时再初始化
        self.quantile_predictor = QuantilePredictor(config_path)

        # 创建博弈模块
        print("创建博弈模块...")
        self.game = StackelbergGame(config_path)

        # 仿真记录
        self.history = {
            'timestamps': [],
            'predictions': [],
            'game_results': [],
            'actual_values': [],
            'opf_results': []
        }

    def prepare_prediction_data(self, train_df: pd.DataFrame):
        """
        准备并训练预测模型

        Args:
            train_df: 训练数据 (包含net_power_mw列)
        """
        print("训练分位数预测器...")
        self.quantile_predictor.fit(train_df, history_hours=24)
        print("分位数预测器训练完成")

    def predict_next_period(self, history_df: pd.DataFrame) -> Dict:
        """
        预测下一时段(24小时)

        Args:
            history_df: 历史数据 (最近168小时)

        Returns:
            预测结果字典
        """
        horizon = 24

        # 存储预测结果
        load_pred = []
        load_lower = []
        load_upper = []

        # 滚动预测24小时
        current_history = history_df.copy()

        for h in range(horizon):
            # 使用分位数回归预测
            pred_interval = self.quantile_predictor.predict_interval(current_history)

            # 提取单步预测
            load_pred.append(pred_interval['median'])
            load_lower.append(pred_interval['lower'])
            load_upper.append(pred_interval['upper'])

            # 更新历史(将预测值作为下一步的输入)
            target_col = 'net_power_mw' if 'net_power_mw' in current_history.columns else current_history.columns[0]
            new_row = pd.DataFrame({
                target_col: [pred_interval['median']]
            }, index=[current_history.index[-1] + pd.Timedelta(hours=1)])
            current_history = pd.concat([current_history, new_row]).tail(168)

        # 转为数组
        load_pred = np.array(load_pred)
        load_lower = np.array(load_lower)
        load_upper = np.array(load_upper)

        # 简化: PV和风电预测使用类似的区间
        # 实际应用中应分别预测
        pv_pred = load_pred * 0.2  # 假设PV占20%
        pv_lower = pv_pred * 0.8
        pv_upper = pv_pred * 1.2

        wind_pred = load_pred * 0.3  # 假设风电占30%
        wind_lower = wind_pred * 0.7
        wind_upper = wind_pred * 1.3

        predictions = {
            'load': {
                'lower': load_lower,
                'median': load_pred,
                'upper': load_upper
            },
            'pv': {
                'lower': pv_lower,
                'median': pv_pred,
                'upper': pv_upper
            },
            'wind': {
                'lower': wind_lower,
                'median': wind_pred,
                'upper': wind_upper
            }
        }

        return predictions

    def run_day_ahead(self, current_time: datetime, history_df: pd.DataFrame) -> List[Dict]:
        """
        运行日前24小时调度

        Args:
            current_time: 当前时间
            history_df: 历史数据

        Returns:
            24小时调度计划
        """
        print(f"\n{'='*60}")
        print(f"日前调度: {current_time.strftime('%Y-%m-%d %H:%M')}")
        print(f"{'='*60}")

        # Step 1: 预测未来24小时
        print("预测未来24小时...")
        predictions = self.predict_next_period(history_df)

        schedule = []

        # Step 2: 对每个时段求解博弈
        for hour in range(24):
            future_time = current_time + timedelta(hours=hour)

            # 提取该时段的预测
            load_pred = (
                predictions['load']['lower'][hour],
                predictions['load']['median'][hour],
                predictions['load']['upper'][hour]
            )
            pv_pred = (
                predictions['pv']['lower'][hour],
                predictions['pv']['median'][hour],
                predictions['pv']['upper'][hour]
            )
            wind_pred = (
                predictions['wind']['lower'][hour],
                predictions['wind']['median'][hour],
                predictions['wind']['upper'][hour]
            )

            # 求解博弈
            game_result = self.game.solve_one_round(
                load_pred=load_pred,
                pv_pred=pv_pred,
                wind_pred=wind_pred
            )

            schedule.append({
                'time': future_time,
                'hour': hour,
                'predictions': {
                    'load': load_pred,
                    'pv': pv_pred,
                    'wind': wind_pred
                },
                'game_result': game_result
            })

            if hour % 6 == 0:  # 每6小时打印一次
                print(f"  {hour:02d}h: 电价={game_result['price']:.4f}元/kWh, "
                      f"负荷={load_pred[1]:.2f}MW")

        print(f"日前调度完成，共{len(schedule)}个时段")

        return schedule

    def run_intraday(self,
                     current_time: datetime,
                     history_df: pd.DataFrame,
                     actual_load: float,
                     actual_pv: float,
                     actual_wind: float) -> Dict:
        """
        运行日内1小时滚动优化

        Args:
            current_time: 当前时间
            history_df: 历史数据(含最新实际值)
            actual_load: 实际负荷 MW
            actual_pv: 实际PV MW
            actual_wind: 实际风电 MW

        Returns:
            日内调度结果
        """
        # 重新预测(基于最新数据)
        predictions = self.predict_next_period(history_df)

        # 只看第一个小时
        load_pred = (
            predictions['load']['lower'][0],
            predictions['load']['median'][0],
            predictions['load']['upper'][0]
        )
        pv_pred = (
            predictions['pv']['lower'][0],
            predictions['pv']['median'][0],
            predictions['pv']['upper'][0]
        )
        wind_pred = (
            predictions['wind']['lower'][0],
            predictions['wind']['median'][0],
            predictions['wind']['upper'][0]
        )

        # 求解博弈(日内调整)
        game_result = self.game.solve_one_round(
            load_pred=load_pred,
            pv_pred=pv_pred,
            wind_pred=wind_pred
        )

        # 对比预测与实际
        pred_error = actual_load - load_pred[1]

        result = {
            'time': current_time,
            'predictions': {'load': load_pred, 'pv': pv_pred, 'wind': wind_pred},
            'actuals': {'load': actual_load, 'pv': actual_pv, 'wind': actual_wind},
            'pred_error': pred_error,
            'game_result': game_result
        }

        return result

    def run_simulation(self,
                       start_time: datetime,
                       num_days: int,
                       train_df: pd.DataFrame,
                       test_df: pd.DataFrame) -> Dict:
        """
        运行完整闭环仿真

        Args:
            start_time: 仿真开始时间
            num_days: 仿真天数
            train_df: 训练数据(用于训练预测模型)
            test_df: 测试数据(作为实际值)

        Returns:
            仿真结果汇总
        """
        print(f"\n{'='*60}")
        print(f"开始闭环仿真")
        print(f"起始时间: {start_time.strftime('%Y-%m-%d')}")
        print(f"仿真天数: {num_days}")
        print(f"{'='*60}")

        # 训练预测模型
        self.prepare_prediction_data(train_df)

        # 初始化
        current_time = start_time
        history_df = train_df.tail(168).copy()  # 最近7天

        all_results = []

        for day in range(num_days):
            day_start = current_time + timedelta(days=day)

            print(f"\n第{day+1}天: {day_start.strftime('%Y-%m-%d')}")

            # 日前调度
            day_ahead_schedule = self.run_day_ahead(day_start, history_df)

            # 日内执行(简化: 使用测试数据作为实际值)
            for hour in range(24):
                hour_time = day_start + timedelta(hours=hour)

                # 获取实际值(从test_df)
                try:
                    actual_row = test_df.loc[hour_time]
                    actual_load = actual_row['net_power_mw']
                    actual_pv = actual_load * 0.2  # 简化
                    actual_wind = actual_load * 0.3
                except:
                    # 如果没有实际数据，使用预测值
                    actual_load = day_ahead_schedule[hour]['predictions']['load'][1]
                    actual_pv = day_ahead_schedule[hour]['predictions']['pv'][1]
                    actual_wind = day_ahead_schedule[hour]['predictions']['wind'][1]

                # 日内滚动优化
                intraday_result = self.run_intraday(
                    hour_time, history_df, actual_load, actual_pv, actual_wind
                )

                all_results.append(intraday_result)

                # 更新历史(添加实际值用于下一轮预测)
                new_row = pd.DataFrame({
                    'net_power_mw': [actual_load]
                }, index=[hour_time])
                history_df = pd.concat([history_df, new_row]).tail(168)

            # 每天总结
            day_prices = [r['game_result']['price'] for r in all_results[-24:]]
            avg_price = np.mean(day_prices)
            print(f"  平均电价: {avg_price:.4f}元/kWh")

        # 汇总结果
        summary = self._summarize_results(all_results)

        return summary

    def _summarize_results(self, results: List[Dict]) -> Dict:
        """
        汇总仿真结果

        Args:
            results: 所有时段结果

        Returns:
            汇总统计
        """
        # 提取数据
        prices = [r['game_result']['price'] for r in results]
        pred_errors = [r['pred_error'] for r in results]
        actual_loads = [r['actuals']['load'] for r in results]

        # 统计
        summary = {
            'total_periods': len(results),
            'price_avg': np.mean(prices),
            'price_std': np.std(prices),
            'price_min': np.min(prices),
            'price_max': np.max(prices),
            'pred_rmse': np.sqrt(np.mean([e**2 for e in pred_errors])),
            'pred_mae': np.mean([abs(e) for e in pred_errors]),
            'avg_load': np.mean(actual_loads),
            'total_energy': np.sum(actual_loads)  # MWh
        }

        return summary


if __name__ == "__main__":
    # 测试闭环仿真
    print("=" * 60)
    print("测试闭环仿真引擎")
    print("=" * 60)

    # 创建模拟数据
    np.random.seed(42)
    dates = pd.date_range('2023-01-01', periods=1000, freq='H')

    # 模拟负荷曲线(日周期)
    hours = np.arange(1000)
    daily_pattern = np.sin(hours * 2 * np.pi / 24) * 0.5 + 2.0
    noise = np.random.randn(1000) * 0.2

    net_power = daily_pattern + noise

    df = pd.DataFrame({
        'net_power_mw': net_power
    }, index=dates)

    # 划分训练/测试
    train_df = df.iloc[:800]
    test_df = df.iloc[800:900]

    # 创建仿真器
    sim = ClosedLoopSimulator()

    # 运行仿真(简化: 只仿真1天)
    start_time = pd.Timestamp('2023-01-01')
    results = sim.run_simulation(
        start_time=start_time,
        num_days=1,
        train_df=train_df,
        test_df=test_df
    )

    # 打印结果
    print("\n" + "=" * 60)
    print("仿真结果汇总")
    print("=" * 60)
    for key, value in results.items():
        print(f"{key}: {value}")
