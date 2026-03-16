"""
Follower优化模型
网络B和C作为Follower，在给定Leader A的电价后优化自己的响应
使用cvxpy求解凸优化问题
"""

import numpy as np
import cvxpy as cp
from typing import Dict, Tuple, Optional
import yaml


class FollowerBOptimizer:
    """
    Follower B优化模型
    目标: 最小化成本 = 购电成本 + 柴油发电成本 - 售电收益
    """

    def __init__(self, config_path: str = "utils/config.yaml"):
        """
        初始化Follower B优化器

        Args:
            config_path: 配置文件路径
        """
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)

        self.game_config = self.config.get('game', {}).get('follower_b', {})

        # 容量参数（与config.yaml中的network_b保持一致）
        self.max_pv = 0.20  # MW (再降20%: 0.25→0.20)
        self.max_wind = 0.30  # MW (再降21%: 0.38→0.30)
        self.max_storage = 0.40  # MW (再降20%: 0.50→0.40)
        self.max_energy = 0.80  # MWh (再降20%: 1.00→0.80)
        self.max_diesel = self.game_config.get('diesel_max_mw', 2.0)  # MW

        # 成本参数 (提高柴油成本，促使Follower B转为购电)
        self.diesel_cost_a = self.game_config.get('diesel_cost_a', 0.8)  # 提高至0.8
        self.diesel_cost_b = self.game_config.get('diesel_cost_b', 1.0)  # 提高至1.0
        self.storage_degrade_cost = 0.005  # 元/kWh（从0.02降至0.005，鼓励储能调度）

        # 联络线容量
        self.max_tie_ab = 2.0  # MW (从A购电)
        self.tie_loss_rate = 0.02  # 2% 线损

    def optimize(self,
                 price: float,
                 load: float,
                 pv_pred: Tuple[float, float, float],  # (lower, median, upper)
                 wind_pred: Tuple[float, float, float],
                 soc_init: float = 0.5) -> Dict:
        """
        优化Follower B的响应

        Args:
            price: Leader A的电价 (元/kWh)
            load: 预测负荷 (MW)
            pv_pred: 光伏预测区间 (lower, median, upper) MW
            wind_pred: 风电预测区间 (lower, median, upper) MW
            soc_init: 初始SOC (0-1)

        Returns:
            优化结果字典
        """
        # 使用期望预测(中值) - 理论上更合理的预测值
        pv_available = pv_pred[1]  # 使用中值而非下界
        wind_available = wind_pred[1]

        # 决策变量
        P_buy = cp.Variable(nonneg=True)  # 从A购电 (MW)
        P_sell = cp.Variable(nonneg=True)  # 向A售电 (MW)
        P_diesel = cp.Variable(nonneg=True)  # 柴油发电 (MW)
        P_storage = cp.Variable()  # 储能功率 (充电为正，放电为负)
        P_pv = cp.Variable(nonneg=True)  # 实际光伏出力
        P_wind = cp.Variable(nonneg=True)  # 实际风电出力

        # 目标函数: 最小化总成本（方案A优化参数 + 防止过度售电）
        purchase_cost = price * P_buy * 1.2  # 购电成本系数
        # 柴油成本: a*P^2 + b*P (二次成本函数)
        diesel_cost = self.diesel_cost_a * cp.square(P_diesel) + self.diesel_cost_b * P_diesel
        storage_cost = self.storage_degrade_cost * cp.abs(P_storage)
        # 售电收益：适度提高，允许DER富余时售电
        sale_revenue = price * P_sell * 0.20  # 从0.05提升至0.20，允许合理售电
        # 过度售电惩罚：适度降低，但仍防止过度售电
        excessive_sale_penalty = 0.8 * cp.square(P_sell)  # 从3.0降至0.8
        # 可再生能源利用激励（降低以平衡购电成本）
        renewable_incentive = 0.03 * (P_pv + P_wind)  # 保持0.03

        objective = cp.Minimize(
            purchase_cost + diesel_cost + storage_cost + excessive_sale_penalty - sale_revenue - renewable_incentive
        )

        # 约束条件
        constraints = []

        # 1. 功率平衡约束
        constraints.append(
            P_pv + P_wind + P_diesel - P_storage + P_buy - P_sell == load
        )

        # 2. DER容量约束
        constraints.append(P_pv <= pv_available)
        constraints.append(P_pv <= self.max_pv)
        constraints.append(P_wind <= wind_available)
        constraints.append(P_wind <= self.max_wind)

        # 3. 储能约束
        constraints.append(P_storage <= self.max_storage)  # 充电
        constraints.append(P_storage >= -self.max_storage)  # 放电
        # 简化的SOC约束(假设1小时时段)
        soc_final = soc_init - P_storage / self.max_energy
        constraints.append(soc_final >= 0.1)  # SOC下限
        constraints.append(soc_final <= 0.9)  # SOC上限

        # 4. 柴油发电约束
        constraints.append(P_diesel <= self.max_diesel)

        # 5. 联络线约束
        constraints.append(P_buy <= self.max_tie_ab)
        constraints.append(P_sell <= self.max_tie_ab)
        # 不能同时购售电
        # 注意: cvxpy不支持逻辑约束，这里通过大M法实现
        # 简化处理: 假设购售不同时发生(在实际中通过价格机制保证)

        # 6. 电压和安全约束(简化为功率上限)
        total_gen = P_pv + P_wind + P_diesel - P_storage
        constraints.append(total_gen <= 2.0)  # 总出力上限

        # 求解优化问题
        problem = cp.Problem(objective, constraints)

        try:
            # 尝试多种求解器
            try:
                problem.solve(solver=cp.ECOS)
            except:
                try:
                    problem.solve(solver=cp.SCS)
                except:
                    problem.solve()  # 使用默认求解器

            if problem.status in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE]:
                result = {
                    'feasible': True,
                    'cost': problem.value,
                    'P_buy': P_buy.value,
                    'P_sell': P_sell.value,
                    'P_diesel': P_diesel.value,
                    'P_storage': P_storage.value,
                    'P_pv': P_pv.value,
                    'P_wind': P_wind.value,
                    'soc_final': soc_init - P_storage.value / self.max_energy,
                    'status': problem.status
                }
            else:
                # 不可行，返回保守解
                result = {
                    'feasible': False,
                    'cost': 1e6,
                    'P_buy': min(load, self.max_tie_ab),
                    'P_sell': 0.0,
                    'P_diesel': 0.0,
                    'P_storage': 0.0,
                    'P_pv': 0.0,
                    'P_wind': 0.0,
                    'soc_final': soc_init,
                    'status': problem.status
                }

        except Exception as e:
            print(f"Follower B优化失败: {e}")
            result = {
                'feasible': False,
                'cost': 1e6,
                'P_buy': min(load, self.max_tie_ab),
                'P_sell': 0.0,
                'P_diesel': 0.0,
                'P_storage': 0.0,
                'P_pv': 0.0,
                'P_wind': 0.0,
                'soc_final': soc_init,
                'status': 'error'
            }

        return result


class FollowerCOptimizer:
    """
    Follower C优化模型 (微网)
    目标: 最小化成本 = 购电成本 - 售电收益
    """

    def __init__(self, config_path: str = "utils/config.yaml"):
        """
        初始化Follower C优化器

        Args:
            config_path: 配置文件路径
        """
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)

        self.game_config = self.config.get('game', {}).get('follower_c', {})

        # 容量参数（与config.yaml中的network_c保持一致）
        self.max_pv = 0.45  # MW (大幅提升至0.45，白天光伏富余明显→售电)
        self.max_wind = 0.15  # MW (新增风电，实现风光互补)
        self.max_storage = 0.08  # MW (降至0.08，储能严重不足→晚上购电)
        self.max_energy = 0.16  # MWh (降至0.16，储能严重不足→晚上购电)
        self.max_ev = 0.05  # MW (V2G降至0.05，减少EV对购电的替代)

        # 成本参数 (方案A优化)
        self.storage_cost_a = self.game_config.get('storage_cost_a', 0.005)  # 从0.02降至0.005
        self.storage_cost_b = self.game_config.get('storage_cost_b', 0.05)  # 从0.1降至0.05
        self.soc_penalty = self.game_config.get('soc_penalty', 0.05)  # 从0.1降至0.05
        self.ev_degrade_cost = 0.05  # 从0.1降至0.05

        # 联络线容量
        self.max_tie_ca = 1.5  # MW
        self.tie_loss_rate = 0.02

    def optimize(self,
                 price: float,
                 load: float,
                 pv_pred: Tuple[float, float, float],
                 wind_pred: Tuple[float, float, float] = (0.0, 0.0, 0.0),
                 soc_init: float = 0.5,
                 ev_available: bool = True) -> Dict:
        """
        优化Follower C的响应

        Args:
            price: Leader A的电价
            load: 预测负荷
            pv_pred: 光伏预测区间
            wind_pred: 风电预测区间
            soc_init: 初始SOC
            ev_available: EV是否可用

        Returns:
            优化结果
        """
        # 使用期望预测(中值)
        pv_available = pv_pred[1]
        wind_available = wind_pred[1]

        # 决策变量
        P_buy = cp.Variable(nonneg=True)
        P_sell = cp.Variable(nonneg=True)
        P_storage = cp.Variable()
        P_ev = cp.Variable()  # V2G放电为正，充电为负
        P_pv = cp.Variable(nonneg=True)
        P_wind = cp.Variable(nonneg=True)

        # 目标函数（方案A优化参数 + 防止过度售电）
        purchase_cost = price * P_buy * 1.2
        # 储能成本: a*P^2 + b*|P|
        storage_cost = self.storage_cost_a * cp.square(P_storage) + self.storage_cost_b * cp.abs(P_storage)
        ev_cost = self.ev_degrade_cost * cp.abs(P_ev) if ev_available else 0
        sale_revenue = price * P_sell * 0.20  # 从0.05提升至0.20，允许合理售电
        excessive_sale_penalty = 0.8 * cp.square(P_sell)  # 从3.0降至0.8，适度惩罚
        # SOC偏差惩罚
        soc_final = soc_init - P_storage / self.max_energy
        soc_deviation_penalty = self.soc_penalty * cp.square(soc_final - 0.5)
        # 可再生能源利用激励（降低以平衡购电成本）
        renewable_incentive = 0.03 * (P_pv + P_wind)  # 风光联合激励

        objective = cp.Minimize(
            purchase_cost + storage_cost + ev_cost + soc_deviation_penalty + excessive_sale_penalty - sale_revenue - renewable_incentive
        )

        # 约束条件
        constraints = []

        # 1. 功率平衡（加入风电）
        constraints.append(
            P_pv + P_wind - P_storage + P_ev + P_buy - P_sell == load
        )

        # 2. 光伏约束
        constraints.append(P_pv <= pv_available)
        constraints.append(P_pv <= self.max_pv)

        # 3. 风电约束
        constraints.append(P_wind <= wind_available)
        constraints.append(P_wind <= self.max_wind)

        # 3. 储能约束
        constraints.append(P_storage <= self.max_storage)
        constraints.append(P_storage >= -self.max_storage)
        soc_final = soc_init - P_storage / self.max_energy
        constraints.append(soc_final >= 0.1)
        constraints.append(soc_final <= 0.9)

        # 4. EV约束
        if ev_available:
            constraints.append(P_ev <= self.max_ev)  # V2G放电
            constraints.append(P_ev >= -self.max_ev)  # 充电
        else:
            constraints.append(P_ev == 0)

        # 5. 联络线约束
        constraints.append(P_buy <= self.max_tie_ca)
        constraints.append(P_sell <= self.max_tie_ca)

        # 6. 功率上限
        total_gen = P_pv + P_wind - P_storage + P_ev
        constraints.append(total_gen <= 1.0)

        # 求解
        problem = cp.Problem(objective, constraints)

        try:
            # 尝试多种求解器
            try:
                problem.solve(solver=cp.ECOS)
            except:
                try:
                    problem.solve(solver=cp.SCS)
                except:
                    problem.solve()  # 使用默认求解器

            if problem.status in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE]:
                result = {
                    'feasible': True,
                    'cost': problem.value,
                    'P_buy': P_buy.value,
                    'P_sell': P_sell.value,
                    'P_storage': P_storage.value,
                    'P_ev': P_ev.value if ev_available else 0.0,
                    'P_pv': P_pv.value,
                    'P_wind': P_wind.value,
                    'soc_final': soc_init - P_storage.value / self.max_energy,
                    'status': problem.status
                }
            else:
                result = {
                    'feasible': False,
                    'cost': 1e6,
                    'P_buy': min(load, self.max_tie_ca),
                    'P_sell': 0.0,
                    'P_storage': 0.0,
                    'P_ev': 0.0,
                    'P_wind': 0.0,
                    'P_pv': 0.0,
                    'soc_final': soc_init,
                    'status': problem.status
                }

        except Exception as e:
            print(f"Follower C优化失败: {e}")
            result = {
                'feasible': False,
                'cost': 1e6,
                'P_buy': min(load, self.max_tie_ca),
                'P_sell': 0.0,
                'P_storage': 0.0,
                'P_ev': 0.0,
                'P_pv': 0.0,
                'P_wind': 0.0,
                'soc_final': soc_init,
                'status': 'error'
            }

        return result


if __name__ == "__main__":
    # 测试Follower优化器
    print("=" * 60)
    print("测试Follower B优化器")
    print("=" * 60)

    optimizer_b = FollowerBOptimizer()

    # 场景1: 高电价，倾向于少买多发
    result_b = optimizer_b.optimize(
        price=0.4,  # 元/kWh
        load=0.5,   # MW
        pv_pred=(0.2, 0.3, 0.4),
        wind_pred=(0.3, 0.4, 0.5),
        soc_init=0.6
    )

    print("\n场景1: 高电价 (0.4元/kWh)")
    print(f"  可行性: {result_b['feasible']}")
    print(f"  总成本: {result_b['cost']:.4f} 元")
    print(f"  购电: {result_b['P_buy']:.4f} MW")
    print(f"  售电: {result_b['P_sell']:.4f} MW")
    print(f"  柴油发电: {result_b['P_diesel']:.4f} MW")
    print(f"  储能功率: {result_b['P_storage']:.4f} MW")
    print(f"  光伏出力: {result_b['P_pv']:.4f} MW")
    print(f"  风电出力: {result_b['P_wind']:.4f} MW")

    # 场景2: 低电价，倾向于多买少发
    result_b2 = optimizer_b.optimize(
        price=0.1,
        load=0.5,
        pv_pred=(0.2, 0.3, 0.4),
        wind_pred=(0.3, 0.4, 0.5),
        soc_init=0.6
    )

    print("\n场景2: 低电价 (0.1元/kWh)")
    print(f"  可行性: {result_b2['feasible']}")
    print(f"  总成本: {result_b2['cost']:.4f} 元")
    print(f"  购电: {result_b2['P_buy']:.4f} MW")

    print("\n" + "=" * 60)
    print("测试Follower C优化器")
    print("=" * 60)

    optimizer_c = FollowerCOptimizer()

    result_c = optimizer_c.optimize(
        price=0.3,
        load=0.2,
        pv_pred=(0.15, 0.2, 0.25),
        soc_init=0.5,
        ev_available=True
    )

    print("\n微网优化结果:")
    print(f"  可行性: {result_c['feasible']}")
    print(f"  总成本: {result_c['cost']:.4f} 元")
    print(f"  购电: {result_c['P_buy']:.4f} MW")
    print(f"  售电: {result_c['P_sell']:.4f} MW")
    print(f"  储能功率: {result_c['P_storage']:.4f} MW")
    print(f"  EV功率: {result_c['P_ev']:.4f} MW")
    print(f"  光伏出力: {result_c['P_pv']:.4f} MW")
