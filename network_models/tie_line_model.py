"""
联络线模型
实现三网环状互联(A-B-C-A)的柔性互联装置
"""

import pandapower as pp
import numpy as np
from typing import Dict, Tuple
import yaml


class TieLineInterconnection:
    """柔性互联装置 - 三网环状互联"""

    def __init__(self, config_path: str = "utils/config.yaml"):
        """
        初始化联络线模型

        Args:
            config_path: 配置文件路径
        """
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)

        self.tie_config = self.config['networks']['tie_lines']
        self.tie_lines = {}  # 存储联络线信息

    def connect_networks_via_dcline(self, net_from, net_to,
                                     bus_from: int, bus_to: int,
                                     capacity_mw: float, name: str):
        """
        使用DC线路连接两个网络(适用于不同电压等级)

        Args:
            net_from: 源网络
            net_to: 目标网络
            bus_from: 源网络节点
            bus_to: 目标网络节点
            capacity_mw: 联络线容量
            name: 联络线名称

        Returns:
            dcline索引
        """
        # 在源网络创建DC线路
        dcline_idx = pp.create_dcline(
            net_from,
            from_bus=bus_from,
            to_bus=bus_to,
            p_mw=0.0,  # 初始传输功率
            loss_percent=1.0,  # 损耗1%
            loss_mw=0.01,
            vm_from_pu=1.0,
            vm_to_pu=1.0,
            max_p_mw=capacity_mw,
            min_p_mw=-capacity_mw,
            in_service=True,
            name=name
        )

        self.tie_lines[name] = {
            'type': 'dcline',
            'from_net': net_from.name,
            'to_net': net_to.name,
            'capacity_mw': capacity_mw,
            'index': dcline_idx
        }

        print(f"  创建联络线 {name}:")
        print(f"    {net_from.name} (节点{bus_from}) <-> {net_to.name} (节点{bus_to})")
        print(f"    容量: ±{capacity_mw} MW")

        return dcline_idx

    def connect_via_external_grid(self, net, bus_idx: int,
                                   vm_pu: float = 1.0, name: str = "PCC"):
        """
        在指定节点创建外部电网连接点(PCC - Point of Common Coupling)

        Args:
            net: 网络对象
            bus_idx: 连接节点
            vm_pu: 电压设定值
            name: 连接点名称

        Returns:
            ext_grid索引
        """
        ext_grid_idx = pp.create_ext_grid(
            net,
            bus=bus_idx,
            vm_pu=vm_pu,
            name=name,
            in_service=True
        )

        print(f"  在{net.name}节点{bus_idx}创建PCC: {name}")

        return ext_grid_idx

    def create_tie_bus_pair(self, net_a, net_b, voltage_kv: float = 20.0):
        """
        在两个网络中各创建一个联络节点

        Args:
            net_a: 网络A
            net_b: 网络B
            voltage_kv: 联络节点电压等级

        Returns:
            (bus_a_idx, bus_b_idx)
        """
        # 在网络A创建联络节点
        bus_a_idx = pp.create_bus(
            net_a,
            vn_kv=voltage_kv,
            name=f"Tie_Bus_{net_a.name}_{net_b.name}"
        )

        # 在网络B创建联络节点
        bus_b_idx = pp.create_bus(
            net_b,
            vn_kv=voltage_kv,
            name=f"Tie_Bus_{net_b.name}_{net_a.name}"
        )

        return bus_a_idx, bus_b_idx

    def setup_three_network_interconnection(self, net_a, net_b, net_c):
        """
        配置三网环状互联(A-B-C-A)

        Args:
            net_a: 网络A (IEEE33)
            net_b: 网络B (CIGRE-MV)
            net_c: 网络C (CIGRE-LV)

        Returns:
            联络线配置字典
        """
        print("="*60)
        print("配置三网环状互联")
        print("="*60)

        interconnection = {}

        # 从配置读取联络线参数
        for tie_config in self.tie_config:
            from_net_name = tie_config['from_net']
            to_net_name = tie_config['to_net']
            capacity = tie_config['capacity_mw']
            name = tie_config['name']

            # 映射网络对象
            net_map = {'A': net_a, 'B': net_b, 'C': net_c}
            net_from = net_map[from_net_name]
            net_to = net_map[to_net_name]

            # 选择合适的节点作为联络点
            # 对于实际应用,应选择地理位置接近的节点
            # 这里简化处理,选择靠近末端的节点

            if from_net_name == 'A':
                bus_from = len(net_a.bus) - 2  # IEEE33倒数第二个节点
            elif from_net_name == 'B':
                bus_from = len(net_b.bus) - 2
            else:  # C
                bus_from = len(net_c.bus) - 2

            if to_net_name == 'A':
                bus_to = len(net_a.bus) - 1
            elif to_net_name == 'B':
                bus_to = len(net_b.bus) - 1
            else:  # C
                bus_to = len(net_c.bus) - 1

            # 创建联络线(使用静态发电机模拟功率注入)
            # 在源网络创建可控发电机(表示功率流出)
            sgen_from_idx = pp.create_sgen(
                net_from,
                bus=bus_from,
                p_mw=0.0,
                q_mvar=0.0,
                name=f"{name}_from",
                type='TieLine',
                max_p_mw=capacity,
                min_p_mw=-capacity,
                controllable=True
            )

            # 在目标网络创建可控发电机(表示功率流入)
            sgen_to_idx = pp.create_sgen(
                net_to,
                bus=bus_to,
                p_mw=0.0,
                q_mvar=0.0,
                name=f"{name}_to",
                type='TieLine',
                max_p_mw=capacity,
                min_p_mw=-capacity,
                controllable=True
            )

            interconnection[name] = {
                'from_net': from_net_name,
                'to_net': to_net_name,
                'from_bus': bus_from,
                'to_bus': bus_to,
                'from_sgen_idx': sgen_from_idx,
                'to_sgen_idx': sgen_to_idx,
                'capacity_mw': capacity,
                'current_power_mw': 0.0
            }

            print(f"  {name}: {from_net_name}(节点{bus_from}) <-> {to_net_name}(节点{bus_to}), 容量±{capacity}MW")

        print(f"\n环状互联配置完成: {len(interconnection)} 条联络线")

        return interconnection

    def set_tie_power(self, net_from, net_to, interconnection: Dict,
                      tie_name: str, power_mw: float):
        """
        设置联络线传输功率

        Args:
            net_from: 源网络
            net_to: 目标网络
            interconnection: 互联配置字典
            tie_name: 联络线名称
            power_mw: 传输功率(正为从from到to,负为反向)
        """
        if tie_name not in interconnection:
            raise ValueError(f"联络线 {tie_name} 不存在")

        tie_info = interconnection[tie_name]
        capacity = tie_info['capacity_mw']

        # 功率限幅
        power_mw = np.clip(power_mw, -capacity, capacity)

        # 更新源网络的sgen(功率流出为负)
        from_sgen_idx = tie_info['from_sgen_idx']
        net_from.sgen.at[from_sgen_idx, 'p_mw'] = -power_mw

        # 更新目标网络的sgen(功率流入为正,考虑损耗)
        to_sgen_idx = tie_info['to_sgen_idx']
        loss_factor = 0.98  # 2%损耗
        net_to.sgen.at[to_sgen_idx, 'p_mw'] = power_mw * loss_factor

        # 记录当前功率
        tie_info['current_power_mw'] = power_mw

    def get_tie_power(self, interconnection: Dict, tie_name: str) -> float:
        """获取联络线当前功率"""
        if tie_name in interconnection:
            return interconnection[tie_name]['current_power_mw']
        return 0.0

    def get_all_tie_powers(self, interconnection: Dict) -> Dict[str, float]:
        """获取所有联络线功率"""
        return {name: info['current_power_mw']
                for name, info in interconnection.items()}


if __name__ == "__main__":
    # 测试联络线模型
    from network_a_ieee33 import NetworkA_IEEE33
    from network_b_cigre_mv import NetworkB_CIGRE_MV
    from network_c_cigre_lv import NetworkC_CIGRE_LV

    # 创建三个网络
    net_a = NetworkA_IEEE33()
    net_a.build_network()

    net_b = NetworkB_CIGRE_MV()
    net_b.build_network()

    net_c = NetworkC_CIGRE_LV()
    net_c.build_network()

    # 创建互联
    print("\n" + "="*60)
    tie_model = TieLineInterconnection()
    interconnection = tie_model.setup_three_network_interconnection(
        net_a.net, net_b.net, net_c.net
    )

    # 设置联络线功率
    print("\n" + "="*60)
    print("设置联络线功率")
    print("="*60)

    tie_model.set_tie_power(net_a.net, net_b.net, interconnection,
                           'TieLine_AB', 1.0)
    print(f"  TieLine_AB: A → B, 1.0 MW")

    tie_model.set_tie_power(net_b.net, net_c.net, interconnection,
                           'TieLine_BC', -0.5)
    print(f"  TieLine_BC: C → B, 0.5 MW")

    tie_model.set_tie_power(net_c.net, net_a.net, interconnection,
                           'TieLine_CA', 0.3)
    print(f"  TieLine_CA: C → A, 0.3 MW")

    # 获取所有联络线功率
    all_powers = tie_model.get_all_tie_powers(interconnection)
    print("\n当前联络线功率:")
    for name, power in all_powers.items():
        print(f"  {name}: {power:.2f} MW")
