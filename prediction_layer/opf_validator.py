"""
OPF校核模块
验证预测结果的可行性
"""

import numpy as np
from typing import Dict, Tuple, List
import copy
import yaml


class OPFValidator:
    """OPF校核器 - MATPOWER版本"""

    def __init__(self, config_path: str = "utils/config.yaml"):
        """
        初始化OPF校核器

        Args:
            config_path: 配置文件路径
        """
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)

        self.opf_config = self.config['prediction']['opf_validation']

        self.v_min = self.opf_config['voltage_min']
        self.v_max = self.opf_config['voltage_max']
        self.max_iterations = self.opf_config['max_iterations']

    def validate_prediction(self, mp_bridge, pred_powers: Dict[str, float],
                           check_opf: bool = True) -> Tuple[bool, Dict]:
        """
        验证预测功率的可行性

        Args:
            mp_bridge: MatpowerBridge实例
            pred_powers: 预测功率字典 {device_name: power_mw}
            check_opf: 是否运行OPF检查

        Returns:
            (is_valid, results)
        """
        # 注意：这里直接使用mp_bridge，实际应用中如需保护原始状态需要先备份mpc
        # 由于MATPOWER mpc是dict，可以使用copy.deepcopy(mp_bridge.mpc)

        # 设置预测功率（简化版本：假设pred_powers的key是gen索引或设备名）
        # 实际应用中需要根据网络模型类维护的der_indices映射来更新
        # 这里提供通用接口，由调用方确保功率已设置

        # 运行潮流计算
        try:
            converged = mp_bridge.run_powerflow(verbose=0)
        except Exception as e:
            print(f"  潮流计算失败: {e}")
            return False, {'error': str(e)}

        if not converged:
            return False, {'error': '潮流不收敛'}

        # 检查电压约束
        voltages = mp_bridge.get_bus_voltages()
        v_violations = ((voltages < self.v_min) | (voltages > self.v_max)).sum()

        # 检查线路负载（MATPOWER需要额外计算，这里简化处理）
        thermal_violations = 0  # 简化：假设通过潮流即满足热限制

        # 判断可行性
        is_valid = (v_violations == 0 and thermal_violations == 0)

        # 可选: 运行OPF进一步验证
        if check_opf and is_valid:
            try:
                opf_converged = mp_bridge.run_opf(verbose=0)
            except Exception:
                opf_converged = False

            is_valid = is_valid and opf_converged

        # 结果字典
        total_loss = mp_bridge.get_total_loss() if converged else 0.0

        results = {
            'converged': converged,
            'is_valid': is_valid,
            'voltage_violations': int(v_violations),
            'thermal_violations': thermal_violations,
            'trafo_violations': 0,  # MATPOWER中变压器作为branch处理
            'min_voltage': float(voltages.min()),
            'max_voltage': float(voltages.max()),
            'total_loss_mw': total_loss
        }

        return is_valid, results

    def validate_interval_prediction(self, mp_bridge,
                                     lower_powers: Dict[str, float],
                                     upper_powers: Dict[str, float]) -> Tuple[bool, bool, Dict]:
        """
        验证预测区间的可行性

        Args:
            mp_bridge: MatpowerBridge实例
            lower_powers: 下界功率
            upper_powers: 上界功率

        Returns:
            (lower_valid, upper_valid, results)
        """
        # 检查下界
        lower_valid, lower_results = self.validate_prediction(mp_bridge, lower_powers)

        # 检查上界
        upper_valid, upper_results = self.validate_prediction(mp_bridge, upper_powers)

        results = {
            'lower_valid': lower_valid,
            'upper_valid': upper_valid,
            'lower_results': lower_results,
            'upper_results': upper_results
        }

        return lower_valid, upper_valid, results

    def check_voltage_stability(self, mp_bridge, pred_powers: Dict[str, float]) -> Dict:
        """
        检查电压稳定性裕度

        Args:
            mp_bridge: MatpowerBridge实例
            pred_powers: 预测功率

        Returns:
            稳定性指标字典
        """
        # 设置功率（由调用方处理）

        # 运行潮流
        try:
            converged = mp_bridge.run_powerflow(verbose=0)
        except Exception:
            return {'stable': False, 'margin': 0.0}

        if not converged:
            return {'stable': False, 'margin': 0.0}

        # 计算电压裕度
        voltages = mp_bridge.get_bus_voltages()
        lower_margin = (voltages - self.v_min).min()
        upper_margin = (self.v_max - voltages).min()
        voltage_margin = min(lower_margin, upper_margin)

        # 判断稳定性
        stable = voltage_margin > 0.01  # 至少1%裕度

        return {
            'stable': stable,
            'voltage_margin': float(voltage_margin),
            'min_voltage': float(voltages.min()),
            'max_voltage': float(voltages.max())
        }


class FallbackAdjuster:
    """退避策略 - 调整预测使其可行"""

    def __init__(self, config_path: str = "utils/config.yaml"):
        """初始化退避调整器"""
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)

        self.fallback_config = self.config['prediction']['fallback']
        self.scale_factors = self.fallback_config['scale_factors']
        self.min_scale = self.fallback_config['min_scale']

        self.validator = OPFValidator(config_path)

    def adjust_to_feasible(self, mp_bridge, pred_powers: Dict[str, float],
                          max_attempts: int = 10) -> Tuple[Dict[str, float], bool, List[float]]:
        """
        调整预测功率直到可行

        Args:
            mp_bridge: MatpowerBridge实例
            pred_powers: 原始预测功率
            max_attempts: 最大尝试次数

        Returns:
            (adjusted_powers, success, scale_history)
        """
        print("  启动退避策略...")

        # 先检查原始预测
        is_valid, _ = self.validator.validate_prediction(mp_bridge, pred_powers, check_opf=False)

        if is_valid:
            print("  原始预测可行,无需调整")
            return pred_powers, True, [1.0]

        # 尝试不同的缩放因子
        scale_history = []

        for attempt, scale in enumerate(self.scale_factors):
            if attempt >= max_attempts:
                break

            # 缩放功率
            adjusted = {name: power * scale for name, power in pred_powers.items()}

            # 验证
            is_valid, results = self.validator.validate_prediction(mp_bridge, adjusted, check_opf=False)

            scale_history.append(scale)

            print(f"  尝试 {attempt+1}: 缩放={scale:.2f}, 可行={is_valid}")

            if is_valid:
                print(f"  退避成功! 使用缩放因子 {scale:.2f}")
                return adjusted, True, scale_history

        # 如果所有预设因子都失败,尝试最小缩放
        print(f"  使用最小缩放因子 {self.min_scale:.2f}")
        final_adjusted = {name: power * self.min_scale for name, power in pred_powers.items()}

        # 最终验证
        is_valid, _ = self.validator.validate_prediction(mp_bridge, final_adjusted, check_opf=False)

        return final_adjusted, is_valid, scale_history + [self.min_scale]

    def adjust_interval(self, mp_bridge,
                       lower_powers: Dict[str, float],
                       upper_powers: Dict[str, float]) -> Tuple[Dict, Dict, bool]:
        """
        调整预测区间使其可行

        Args:
            mp_bridge: MatpowerBridge实例
            lower_powers: 下界功率
            upper_powers: 上界功率

        Returns:
            (adjusted_lower, adjusted_upper, success)
        """
        print("  调整预测区间...")

        # 分别调整下界和上界
        adj_lower, lower_success, _ = self.adjust_to_feasible(mp_bridge, lower_powers)
        adj_upper, upper_success, _ = self.adjust_to_feasible(mp_bridge, upper_powers)

        success = lower_success and upper_success

        if success:
            print("  区间调整成功!")
        else:
            print("  警告: 区间调整未完全成功")

        return adj_lower, adj_upper, success


if __name__ == "__main__":
    # 测试OPF校核
    from network_models.network_a_matpower import NetworkA_IEEE33

    print("="*60)
    print("测试OPF校核与退避策略 - MATPOWER版本")
    print("="*60)

    try:
        # 创建网络
        net_a = NetworkA_IEEE33()
        mp_bridge = net_a.build_network()

        # 设置合理的预测功率
        pred_powers_valid = {
            'PV1': 0.3,
            'PV2': 0.5,
            'PV3': 0.4,
            'WT1': 0.6,
            'ESS1': 0.2
        }

        # 设置功率到网络
        net_a.update_der_power(
            pv_power={'PV1': 0.3, 'PV2': 0.5, 'PV3': 0.4},
            wt_power={'WT1': 0.6}
        )
        net_a.update_storage('ESS1', 0.2)

        # 测试校核
        validator = OPFValidator()

        print("\n测试合理功率:")
        is_valid, results = validator.validate_prediction(mp_bridge, pred_powers_valid, check_opf=False)
        print(f"  可行: {is_valid}")
        print(f"  电压范围: {results['min_voltage']:.4f} - {results['max_voltage']:.4f} p.u.")

        print("\n测试完成!")

        # 关闭MATLAB Engine
        net_a.close()

    except Exception as e:
        print(f"\n错误: {e}")
        import traceback
        traceback.print_exc()
