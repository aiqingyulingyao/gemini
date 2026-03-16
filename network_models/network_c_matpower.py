"""
网络C: 微网模型（MATPOWER版本）
基于case9（小型拓扑作为CIGRE LV微网的替代），添加DER（光伏/储能）
"""

import numpy as np
from typing import Dict, List
import yaml
from network_models.matpower_bridge import MatpowerBridge


class NetworkC_Microgrid:
    """CIGRE低压微网（网络C - Follower）- MATPOWER版本"""

    def __init__(self, config_path: str = "utils/config.yaml"):
        """
        初始化网络C

        Args:
            config_path: 配置文件路径
        """
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)

        self.net_config = self.config['networks']['network_c']
        self.mp = None  # MatpowerBridge实例
        self.der_indices = {'pv': {}, 'wind': {}, 'storage': {}}  # 存储DER的gen索引

    def create_base_network(self):
        """创建基础9节点网络（替代CIGRE LV微网）"""
        # 创建MATPOWER桥接
        self.mp = MatpowerBridge()

        # 加载9节点网络（小型微网拓扑）
        self.mp.load_case('case9')

        print(f"创建{self.net_config['name']}")
        print(f"  节点数: {len(self.mp.mpc['bus'])}")
        print(f"  支路数: {len(self.mp.mpc['branch'])}")
        print(f"  发电机数: {len(self.mp.mpc['gen'])}")
        print(f"  电压等级: {self.net_config['voltage_level_kv']} kV")

    def add_pv_units(self):
        """添加光伏单元"""
        pv_configs = self.net_config['der']['pv']

        for pv in pv_configs:
            bus_idx = pv['bus']
            capacity = pv['capacity_mw']
            name = pv['name']

            # 添加光伏发电机
            gen_idx = self.mp.add_generator(
                bus=bus_idx,
                p_mw=0.0,  # 初始功率为0
                pmax=capacity,
                pmin=0.0,
                gen_type='PV'
            )

            # 保存索引
            self.der_indices['pv'][name] = gen_idx

            print(f"  添加光伏 {name}: 节点{bus_idx}, 容量{capacity} MW, gen_idx={gen_idx}")

    def add_wind_units(self):
        """添加风电单元（微网C配置中无风电）"""
        if 'wind' not in self.net_config['der']:
            return

        wind_configs = self.net_config['der']['wind']

        for wt in wind_configs:
            bus_idx = wt['bus']
            capacity = wt['capacity_mw']
            name = wt['name']

            # 添加风电发电机
            gen_idx = self.mp.add_generator(
                bus=bus_idx,
                p_mw=0.0,
                pmax=capacity,
                pmin=0.0,
                gen_type='Wind'
            )

            self.der_indices['wind'][name] = gen_idx

            print(f"  添加风电 {name}: 节点{bus_idx}, 容量{capacity} MW, gen_idx={gen_idx}")

    def add_storage_units(self):
        """
        添加储能单元
        注意：MATPOWER中储能可以用gen表示，Pmin为负值表示可充电
        """
        storage_configs = self.net_config['der']['storage']

        for ess in storage_configs:
            bus_idx = ess['bus']
            capacity = ess['capacity_mw']
            max_energy = ess['max_e_mwh']
            soc_init = ess['soc_init']
            name = ess['name']

            # 添加储能（用发电机表示，Pmin为负表示可充电）
            gen_idx = self.mp.add_generator(
                bus=bus_idx,
                p_mw=0.0,
                pmax=capacity,  # 最大放电功率
                pmin=-capacity,  # 最大充电功率（负值）
                gen_type='Storage'
            )

            self.der_indices['storage'][name] = gen_idx

            print(f"  添加储能 {name}: 节点{bus_idx}, 功率±{capacity} MW, 容量{max_energy} MWh, gen_idx={gen_idx}")
            print(f"    初始SOC: {soc_init*100:.1f}%")

    def build_network(self):
        """构建完整网络（基础+DER）"""
        print("="*60)
        print("构建网络C (微网 - MATPOWER)")
        print("="*60)

        self.create_base_network()
        self.add_pv_units()
        self.add_wind_units()
        self.add_storage_units()

        print(f"\nDER配置完成:")
        print(f"  光伏: {len(self.der_indices['pv'])} 个")
        print(f"  风电: {len(self.der_indices['wind'])} 个")
        print(f"  储能: {len(self.der_indices['storage'])} 个")

        return self.mp

    def update_der_power(self, pv_power: Dict[str, float] = None,
                         wt_power: Dict[str, float] = None):
        """
        更新DER出力

        Args:
            pv_power: 光伏功率字典 {name: power_mw}
            wt_power: 风电功率字典 {name: power_mw}
        """
        if pv_power:
            for pv_name, power in pv_power.items():
                if pv_name in self.der_indices['pv']:
                    gen_idx = self.der_indices['pv'][pv_name]
                    self.mp.update_gen_power(gen_idx, p_mw=power)

        if wt_power:
            for wt_name, power in wt_power.items():
                if wt_name in self.der_indices['wind']:
                    gen_idx = self.der_indices['wind'][wt_name]
                    self.mp.update_gen_power(gen_idx, p_mw=power)

    def update_storage(self, storage_name: str, p_mw: float):
        """
        更新储能充放电功率

        Args:
            storage_name: 储能名称
            p_mw: 充放电功率（正为放电，负为充电）
        """
        if storage_name in self.der_indices['storage']:
            gen_idx = self.der_indices['storage'][storage_name]
            self.mp.update_gen_power(gen_idx, p_mw=p_mw)

    def run_power_flow(self, verbose: int = 0) -> bool:
        """
        运行潮流计算

        Args:
            verbose: 输出详细程度（0=静默）

        Returns:
            是否收敛
        """
        return self.mp.run_powerflow(verbose=verbose)

    def run_opf(self, verbose: int = 0) -> bool:
        """
        运行最优潮流

        Args:
            verbose: 输出详细程度

        Returns:
            是否收敛
        """
        return self.mp.run_opf(verbose=verbose)

    def get_voltage_profile(self) -> np.ndarray:
        """获取电压分布（标幺值）"""
        return self.mp.get_bus_voltages()

    def get_total_loss(self) -> float:
        """获取总网损 (MW)"""
        return self.mp.get_total_loss()

    def get_network_summary(self) -> Dict:
        """获取网络摘要信息"""
        summary = self.mp.get_network_summary()

        # 添加DER信息
        summary.update({
            'name': self.net_config['name'],
            'num_pv': len(self.der_indices['pv']),
            'num_wind': len(self.der_indices['wind']),
            'num_storage': len(self.der_indices['storage']),
        })

        return summary

    def close(self):
        """关闭MATLAB Engine"""
        if self.mp is not None:
            self.mp.close()


if __name__ == "__main__":
    # 测试网络C创建
    try:
        net_c = NetworkC_Microgrid()
        net_c.build_network()

        # 设置DER功率
        net_c.update_der_power(
            pv_power={'PV_C1': 0.25}
        )
        net_c.update_storage('ESS_C1', -0.1)  # 充电0.1 MW

        # 运行潮流
        print("\n" + "="*60)
        print("运行潮流计算")
        print("="*60)

        converged = net_c.run_power_flow(verbose=0)

        if converged:
            # 输出结果
            voltages = net_c.get_voltage_profile()
            loss = net_c.get_total_loss()
            summary = net_c.get_network_summary()

            print(f"\n潮流结果:")
            print(f"  电压范围: {voltages.min():.4f} - {voltages.max():.4f} p.u.")
            print(f"  总网损: {loss:.4f} MW")

            print(f"\n网络摘要:")
            for key, value in summary.items():
                print(f"  {key}: {value}")

        # 关闭MATLAB Engine
        net_c.close()

        print("\n" + "="*60)
        print("测试完成")
        print("="*60)

    except Exception as e:
        print(f"\n错误: {e}")
        import traceback
        traceback.print_exc()
