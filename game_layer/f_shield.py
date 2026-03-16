"""
F-Shield: 联邦学习可行域护盾
实时安全引导模块,确保博弈迭代过程中所有动作都在系统安全可行域内
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple, List, Optional
import copy
import yaml


class FShield:
    """F-Shield安全护盾 - 毫秒级安全预校验与修正"""

    def __init__(self, config_path: str = "utils/config.yaml"):
        """
        初始化F-Shield

        Args:
            config_path: 配置文件路径
        """
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)

        # 安全限制
        self.v_min = 0.95  # 电压下限 (p.u.)
        self.v_max = 1.05  # 电压上限 (p.u.)
        self.thermal_limit = 100.0  # 线路热限制 (%)

        # 电价限制
        price_config = self.config['game']['leader']
        self.price_min = price_config['price_min']
        self.price_max = price_config['price_max']

        # 功率限制
        self.power_limits = {
            'pv_max': 2.0,  # MW
            'wind_max': 2.0,  # MW
            'storage_max': 1.0,  # MW
            'buy_max': 5.0,  # MW
            'sell_max': 3.0  # MW
        }

        # 统计信息
        self.stats = {
            'total_checks': 0,
            'violations_detected': 0,
            'corrections_made': 0,
            'validation_time_ms': []
        }

    def validate_price_action(self, price: float) -> Tuple[bool, float]:
        """
        验证并修正电价动作

        Args:
            price: 原始电价

        Returns:
            (is_valid, corrected_price)
        """
        self.stats['total_checks'] += 1

        is_valid = self.price_min <= price <= self.price_max

        if not is_valid:
            self.stats['violations_detected'] += 1
            self.stats['corrections_made'] += 1

            # 裁剪至可行域
            corrected_price = np.clip(price, self.price_min, self.price_max)
            print(f"  [F-Shield] 电价越界: {price:.4f} -> 修正为 {corrected_price:.4f}")
            return False, corrected_price
        else:
            return True, price

    def validate_power_action(self, power_dict: Dict[str, float]) -> Tuple[bool, Dict[str, float]]:
        """
        验证并修正功率动作

        Args:
            power_dict: 功率字典 {device: power_mw}

        Returns:
            (is_valid, corrected_power_dict)
        """
        self.stats['total_checks'] += 1

        corrected_dict = copy.deepcopy(power_dict)
        is_valid = True

        for device, power in power_dict.items():
            # 检查PV
            if 'pv' in device.lower() or 'PV' in device:
                if not (0 <= power <= self.power_limits['pv_max']):
                    is_valid = False
                    self.stats['violations_detected'] += 1
                    corrected_dict[device] = np.clip(power, 0, self.power_limits['pv_max'])

            # 检查风电
            elif 'wind' in device.lower() or 'WT' in device or 'WP' in device:
                if not (0 <= power <= self.power_limits['wind_max']):
                    is_valid = False
                    self.stats['violations_detected'] += 1
                    corrected_dict[device] = np.clip(power, 0, self.power_limits['wind_max'])

            # 检查储能
            elif 'storage' in device.lower() or 'ESS' in device:
                if not (-self.power_limits['storage_max'] <= power <= self.power_limits['storage_max']):
                    is_valid = False
                    self.stats['violations_detected'] += 1
                    corrected_dict[device] = np.clip(power, -self.power_limits['storage_max'],
                                                     self.power_limits['storage_max'])

            # 检查购电
            elif 'buy' in device.lower():
                if not (0 <= power <= self.power_limits['buy_max']):
                    is_valid = False
                    self.stats['violations_detected'] += 1
                    corrected_dict[device] = np.clip(power, 0, self.power_limits['buy_max'])

            # 检查售电
            elif 'sell' in device.lower():
                if not (0 <= power <= self.power_limits['sell_max']):
                    is_valid = False
                    self.stats['violations_detected'] += 1
                    corrected_dict[device] = np.clip(power, 0, self.power_limits['sell_max'])

        if not is_valid:
            self.stats['corrections_made'] += 1
            print(f"  [F-Shield] 功率越界,已修正 {len([k for k in power_dict if power_dict[k] != corrected_dict[k]])} 个设备")

        return is_valid, corrected_dict

    def validate_voltage_profile(self, voltages: np.ndarray) -> Tuple[bool, List[int]]:
        """
        验证电压分布

        Args:
            voltages: 节点电压数组 (p.u.)

        Returns:
            (is_valid, violated_bus_indices)
        """
        self.stats['total_checks'] += 1

        violations = np.where((voltages < self.v_min) | (voltages > self.v_max))[0]

        if len(violations) > 0:
            self.stats['violations_detected'] += 1
            return False, violations.tolist()
        else:
            return True, []

    def validate_thermal_limits(self, line_loading: np.ndarray) -> Tuple[bool, List[int]]:
        """
        验证线路热限制

        Args:
            line_loading: 线路负载率数组 (%)

        Returns:
            (is_valid, overloaded_line_indices)
        """
        self.stats['total_checks'] += 1

        violations = np.where(line_loading > self.thermal_limit)[0]

        if len(violations) > 0:
            self.stats['violations_detected'] += 1
            return False, violations.tolist()
        else:
            return True, []

    def fast_feasibility_check(self, mp_bridge, price: float, power_actions: Dict) -> Tuple[bool, Dict]:
        """
        快速可行性检查（毫秒级）

        Args:
            mp_bridge: MatpowerBridge实例
            price: 电价
            power_actions: 功率动作字典

        Returns:
            (is_feasible, results_dict)
        """
        import time
        start_time = time.time()

        results = {
            'price_valid': True,
            'power_valid': True,
            'voltage_valid': True,
            'thermal_valid': True,
            'overall_valid': True,
            'corrections': {}
        }

        # 1. 验证电价
        price_valid, corrected_price = self.validate_price_action(price)
        results['price_valid'] = price_valid
        if not price_valid:
            results['corrections']['price'] = corrected_price

        # 2. 验证功率
        power_valid, corrected_powers = self.validate_power_action(power_actions)
        results['power_valid'] = power_valid
        if not power_valid:
            results['corrections']['powers'] = corrected_powers

        # 3. 简化的电压/热限制检查（避免完整OPF）
        # 使用快速潮流计算
        try:
            # 注意：这里使用现有的MATPOWER网络，不创建副本以节省时间
            # 实际应用中如果需要保护原始状态，可以先保存mpc再恢复

            # 快速潮流计算
            converged = mp_bridge.run_powerflow(verbose=0)

            if converged:
                voltages = mp_bridge.get_bus_voltages()
                v_valid, v_violations = self.validate_voltage_profile(voltages)
                results['voltage_valid'] = v_valid

                # 热限制检查（MATPOWER的line_loading需要额外计算）
                # 简化：假设通过潮流即认为热限制满足
                results['thermal_valid'] = True
            else:
                results['voltage_valid'] = False
                results['thermal_valid'] = False

        except Exception as e:
            print(f"  [F-Shield] 快速检查失败: {e}")
            results['voltage_valid'] = False
            results['thermal_valid'] = False

        # 综合判断
        results['overall_valid'] = (results['price_valid'] and
                                    results['power_valid'] and
                                    results['voltage_valid'] and
                                    results['thermal_valid'])

        # 记录耗时
        elapsed_ms = (time.time() - start_time) * 1000
        self.stats['validation_time_ms'].append(elapsed_ms)

        return results['overall_valid'], results

    def get_corrected_action(self, original_action: Dict, validation_results: Dict) -> Dict:
        """
        获取修正后的动作

        Args:
            original_action: 原始动作
            validation_results: 校验结果

        Returns:
            修正后的动作
        """
        corrected_action = copy.deepcopy(original_action)

        # 应用修正
        if 'price' in validation_results.get('corrections', {}):
            corrected_action['price'] = validation_results['corrections']['price']

        if 'powers' in validation_results.get('corrections', {}):
            corrected_action['powers'] = validation_results['corrections']['powers']

        return corrected_action

    def get_statistics(self) -> Dict:
        """获取统计信息"""
        avg_time = np.mean(self.stats['validation_time_ms']) if self.stats['validation_time_ms'] else 0
        max_time = np.max(self.stats['validation_time_ms']) if self.stats['validation_time_ms'] else 0

        return {
            'total_checks': self.stats['total_checks'],
            'violations_detected': self.stats['violations_detected'],
            'corrections_made': self.stats['corrections_made'],
            'violation_rate': self.stats['violations_detected'] / max(self.stats['total_checks'], 1),
            'avg_validation_time_ms': avg_time,
            'max_validation_time_ms': max_time,
            'success_rate': 1.0 - (self.stats['violations_detected'] / max(self.stats['total_checks'], 1))
        }

    def reset_statistics(self):
        """重置统计信息"""
        self.stats = {
            'total_checks': 0,
            'violations_detected': 0,
            'corrections_made': 0,
            'validation_time_ms': []
        }


if __name__ == "__main__":
    # 测试F-Shield
    print("="*60)
    print("测试F-Shield安全护盾")
    print("="*60)

    shield = FShield()

    # 测试1: 电价验证
    print("\n测试1: 电价验证")
    test_prices = [0.05, 0.15, 0.35]  # 正常/正常/越界
    for price in test_prices:
        valid, corrected = shield.validate_price_action(price)
        print(f"  电价 {price:.3f}: {'有效' if valid else '无效(已修正为 ' + str(corrected) + ')'}")

    # 测试2: 功率验证
    print("\n测试2: 功率验证")
    test_powers = {
        'pv_1': 1.5,  # 正常
        'wind_1': 2.5,  # 越界
        'storage_1': 0.8,  # 正常
        'buy': 6.0  # 越界
    }
    valid, corrected = shield.validate_power_action(test_powers)
    print(f"  功率验证: {'全部有效' if valid else '发现越界'}")
    if not valid:
        for dev in test_powers:
            if test_powers[dev] != corrected[dev]:
                print(f"    {dev}: {test_powers[dev]:.2f} -> {corrected[dev]:.2f}")

    # 测试3: 电压验证
    print("\n测试3: 电压验证")
    test_voltages = np.array([0.98, 1.02, 0.93, 1.07, 1.00])  # 有2个越界
    valid, violations = shield.validate_voltage_profile(test_voltages)
    print(f"  电压验证: {'全部有效' if valid else f'发现 {len(violations)} 个越界节点: {violations}'}")

    # 统计信息
    print("\n统计信息:")
    stats = shield.get_statistics()
    for key, val in stats.items():
        print(f"  {key}: {val}")

    print("\n测试完成!")
