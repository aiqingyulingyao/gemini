"""
Stackelberg博弈框架
Leader (网络A) 使用SAC制定电价
Followers (网络B, C) 优化响应
迭代求解主从博弈均衡
"""

import numpy as np
from typing import Dict, Tuple, List, Optional
import yaml
import sys
sys.path.append('.')

from game_layer.leader_sac import LeaderSACAgent
from game_layer.follower_optimizer import FollowerBOptimizer, FollowerCOptimizer


class StackelbergGame:
    """Stackelberg主从博弈"""

    def __init__(self, config_path: str = "utils/config.yaml"):
        """
        初始化博弈框架

        Args:
            config_path: 配置文件路径
        """
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)

        self.game_config = self.config.get('game', {}).get('stackelberg', {})

        # 博弈参数
        self.max_iterations = self.game_config.get('max_iterations', 30)
        self.convergence_threshold = self.game_config.get('convergence_threshold', 0.01)

        # 创建Followers
        self.follower_b = FollowerBOptimizer(config_path)
        self.follower_c = FollowerCOptimizer(config_path)

        # 创建Leader (暂时不创建SAC，因为需要先训练)
        self.leader = None
        self.use_sac = False

        # 博弈历史
        self.history = {
            'prices': [],
            'responses_b': [],
            'responses_c': [],
            'convergence': []
        }

    def enable_sac_leader(self, pretrained_model_path: Optional[str] = None):
        """
        启用SAC Leader

        Args:
            pretrained_model_path: 预训练模型路径
        """
        self.leader = LeaderSACAgent(
            follower_b_optimizer=self.follower_b,
            follower_c_optimizer=self.follower_c
        )

        if pretrained_model_path:
            self.leader.load(pretrained_model_path)
        else:
            print("警告: Leader SAC未预训练，建议先调用train_leader()")

        self.use_sac = True

    def train_leader(self,
                     total_timesteps: int = 10000,
                     prediction_data: Optional[Dict] = None):
        """
        训练Leader SAC（支持真实预测数据）

        Args:
            total_timesteps: 训练步数
            prediction_data: 可选，24小时预测数据
                           格式: {
                               'load': {'lower': [24], 'median': [24], 'upper': [24]},
                               'pv': {'lower': [24], 'median': [24], 'upper': [24]},
                               'wind': {'lower': [24], 'median': [24], 'upper': [24]},
                               'soc': float
                           }
                           如果提供，训练时会循环使用这24小时的真实数据

        Example:
            >>> game.train_leader(
            ...     total_timesteps=1000,
            ...     prediction_data={
            ...         'load': {'lower': [...], 'median': [...], 'upper': [...]},
            ...         'pv': {...},
            ...         'wind': {...},
            ...         'soc': 0.5
            ...     }
            ... )
        """
        if self.leader is None:
            self.enable_sac_leader()

        # === 如果提供了预测数据，设置到环境中 ===
        if prediction_data is not None:
            print(f"使用24小时真实预测数据训练Leader SAC...")
            self.leader.env.set_prediction_sequence(
                load_pred=prediction_data['load'],
                pv_pred=prediction_data['pv'],
                wind_pred=prediction_data['wind'],
                soc=prediction_data.get('soc', 0.5)
            )
        else:
            print("警告: 未提供预测数据，训练可能失败（环境需要真实数据）")

        print(f"开始训练 ({total_timesteps} 步)...")
        training_history = self.leader.train(total_timesteps)
        print("Leader训练完成")

        return training_history

    def solve_one_round(self,
                        load_pred: Tuple[float, float, float],
                        pv_pred: Tuple[float, float, float],
                        wind_pred: Tuple[float, float, float],
                        soc_a: float = 0.5,
                        soc_b: float = 0.5,
                        soc_c: float = 0.5,
                        use_fixed_price: Optional[float] = None) -> Dict:
        """
        求解单轮博弈

        Args:
            load_pred: 负荷预测区间 (lower, median, upper) MW
            pv_pred: PV预测区间 MW
            wind_pred: 风电预测区间 MW
            soc_a: A网储能SOC
            soc_b: B网储能SOC
            soc_c: C网储能SOC
            use_fixed_price: 如果提供，使用固定电价而非SAC

        Returns:
            博弈结果字典
        """
        # Step 1: Leader决策电价
        if use_fixed_price is not None:
            price = use_fixed_price
        elif self.use_sac and self.leader is not None:
            price = self.leader.predict_price(load_pred, pv_pred, wind_pred, soc_a)
        else:
            # 默认电价(如果没有SAC)
            price = 0.3  # 元/kWh

        # Step 2: Follower B响应（从config读取负荷分配比例）
        ratio_b = self.config['networks']['network_b']['load_allocation']
        result_b = self.follower_b.optimize(
            price=price,
            load=load_pred[1] * ratio_b,  # B网负荷比例从config读取
            pv_pred=pv_pred,
            wind_pred=wind_pred,
            soc_init=soc_b
        )

        # Step 3: Follower C响应（从config读取负荷分配比例）
        ratio_c = self.config['networks']['network_c']['load_allocation']
        result_c = self.follower_c.optimize(
            price=price,
            load=load_pred[1] * ratio_c,  # C网负荷比例从config读取
            pv_pred=pv_pred,
            wind_pred=wind_pred,  # 添加风电预测
            soc_init=soc_c,
            ev_available=True
        )

        # 汇总结果
        game_result = {
            'price': price,
            'load_total': load_pred[1],
            'pv_pred': pv_pred,
            'wind_pred': wind_pred,
            'follower_b': result_b,
            'follower_c': result_c,
            'feasible': result_b['feasible'] and result_c['feasible']
        }

        return game_result

    def solve_iterative(self,
                        load_pred: Tuple[float, float, float],
                        pv_pred: Tuple[float, float, float],
                        wind_pred: Tuple[float, float, float],
                        initial_price: float = 0.3) -> Dict:
        """
        迭代求解博弈均衡

        Args:
            load_pred: 负荷预测区间
            pv_pred: PV预测区间
            wind_pred: 风电预测区间
            initial_price: 初始电价

        Returns:
            收敛后的博弈结果
        """
        price = initial_price
        prev_price = price

        self.history = {'prices': [], 'responses_b': [], 'responses_c': [], 'convergence': []}

        for iteration in range(self.max_iterations):
            # 求解当前价格下的响应
            result = self.solve_one_round(
                load_pred, pv_pred, wind_pred,
                use_fixed_price=price
            )

            # 记录历史
            self.history['prices'].append(price)
            self.history['responses_b'].append(result['follower_b'])
            self.history['responses_c'].append(result['follower_c'])

            # 检查收敛
            convergence = abs(price - prev_price) / max(prev_price, 0.01)
            self.history['convergence'].append(convergence)

            if convergence < self.convergence_threshold:
                print(f"博弈收敛于第 {iteration+1} 轮, 电价={price:.4f}元/kWh")
                result['converged'] = True
                result['iterations'] = iteration + 1
                return result

            # 更新价格(简化: 基于Follower响应调整)
            # 如果需求高，提高价格；如果需求低，降低价格
            P_demand_b = result['follower_b']['P_buy'] - result['follower_b']['P_sell']
            P_demand_c = result['follower_c']['P_buy'] - result['follower_c']['P_sell']
            total_demand = P_demand_b + P_demand_c

            # 价格调整规则
            learning_rate = 0.05
            if total_demand > 0.5:  # 高需求，提价
                price = price * (1 + learning_rate)
            else:  # 低需求，降价
                price = price * (1 - learning_rate)

            # 限制价格范围
            price = np.clip(price, 0.05, 0.50)

            prev_price = price

        # 未收敛
        print(f"博弈未在 {self.max_iterations} 轮内收敛")
        result['converged'] = False
        result['iterations'] = self.max_iterations

        return result

    def get_game_summary(self, result: Dict) -> str:
        """
        获取博弈结果摘要

        Args:
            result: 博弈结果

        Returns:
            摘要字符串
        """
        summary = []
        summary.append("=" * 60)
        summary.append("Stackelberg博弈结果")
        summary.append("=" * 60)
        summary.append(f"电价: {result['price']:.4f} 元/kWh")
        summary.append(f"总负荷: {result['load_total']:.4f} MW")
        summary.append(f"可行性: {result['feasible']}")
        summary.append("")

        summary.append("Follower B (网络B):")
        fb = result['follower_b']
        summary.append(f"  购电: {fb['P_buy']:.4f} MW")
        summary.append(f"  售电: {fb['P_sell']:.4f} MW")
        summary.append(f"  柴油发电: {fb.get('P_diesel', 0):.4f} MW")
        summary.append(f"  储能: {fb['P_storage']:.4f} MW")
        summary.append(f"  成本: {fb['cost']:.4f} 元")
        summary.append("")

        summary.append("Follower C (网络C):")
        fc = result['follower_c']
        summary.append(f"  购电: {fc['P_buy']:.4f} MW")
        summary.append(f"  售电: {fc['P_sell']:.4f} MW")
        summary.append(f"  储能: {fc['P_storage']:.4f} MW")
        summary.append(f"  EV: {fc.get('P_ev', 0):.4f} MW")
        summary.append(f"  成本: {fc['cost']:.4f} 元")
        summary.append("")

        # 总体效益
        total_purchase = fb['P_buy'] + fc['P_buy']
        total_sale = fb['P_sell'] + fc['P_sell']
        leader_revenue = result['price'] * total_purchase - result['price'] * 0.8 * total_sale

        summary.append("Leader (网络A):")
        summary.append(f"  售电量: {total_purchase:.4f} MW")
        summary.append(f"  购电量: {total_sale:.4f} MW")
        summary.append(f"  收益: {leader_revenue:.4f} 元")

        summary.append("=" * 60)

        return "\n".join(summary)


if __name__ == "__main__":
    # 测试Stackelberg博弈
    print("=" * 60)
    print("测试Stackelberg博弈框架")
    print("=" * 60)

    game = StackelbergGame()

    # 场景: 高负荷时段
    load_pred = (3.0, 3.5, 4.0)  # MW
    pv_pred = (0.4, 0.6, 0.8)    # MW
    wind_pred = (0.5, 0.7, 0.9)  # MW

    print("\n场景1: 使用固定电价")
    result1 = game.solve_one_round(
        load_pred=load_pred,
        pv_pred=pv_pred,
        wind_pred=wind_pred,
        use_fixed_price=0.35
    )

    print(game.get_game_summary(result1))

    print("\n场景2: 迭代求解均衡")
    result2 = game.solve_iterative(
        load_pred=load_pred,
        pv_pred=pv_pred,
        wind_pred=wind_pred,
        initial_price=0.25
    )

    print(game.get_game_summary(result2))

    # 可选: 训练并测试SAC Leader
    print("\n场景3: 使用SAC Leader (快速训练)")
    game.enable_sac_leader()
    game.train_leader(total_timesteps=500)  # 快速训练

    result3 = game.solve_one_round(
        load_pred=load_pred,
        pv_pred=pv_pred,
        wind_pred=wind_pred
    )

    print(game.get_game_summary(result3))
