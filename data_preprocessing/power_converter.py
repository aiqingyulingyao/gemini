"""
功率转换模块
将风速、辐照等气象数据转换为DER出力
"""

import numpy as np
import pandas as pd
from typing import Dict
import yaml


class PowerConverter:
    """功率转换器"""

    def __init__(self, config_path: str = "utils/config.yaml"):
        """
        初始化功率转换器

        Args:
            config_path: 配置文件路径
        """
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)

        self.der_config = self.config['der_conversion']

    def wind_to_power(self, wind_speed: np.ndarray, capacity_mw: float = 1.0) -> np.ndarray:
        """
        风速转换为风电功率

        Args:
            wind_speed: 风速序列 (m/s)
            capacity_mw: 风机额定容量 (MW)

        Returns:
            风电功率序列 (MW)
        """
        # 获取风电参数
        rho = self.der_config['wind']['air_density']        # 空气密度
        area = self.der_config['wind']['rotor_area']        # 风轮面积
        efficiency = self.der_config['wind']['efficiency']  # 效率
        v_cut_in = self.der_config['wind']['cut_in_speed']  # 切入风速
        v_cut_out = self.der_config['wind']['cut_out_speed']  # 切出风速
        v_rated = self.der_config['wind']['rated_speed']    # 额定风速

        power = np.zeros_like(wind_speed, dtype=float)

        for i, v in enumerate(wind_speed):
            if v < v_cut_in or v > v_cut_out:
                # 低于切入或高于切出:功率为0
                power[i] = 0.0
            elif v >= v_cut_in and v < v_rated:
                # 切入到额定之间:立方关系
                power[i] = 0.5 * rho * area * (v ** 3) * efficiency / 1e6  # 转换为MW
            else:
                # 额定到切出之间:额定功率
                power[i] = 0.5 * rho * area * (v_rated ** 3) * efficiency / 1e6

            # 限制在额定容量以内
            power[i] = min(power[i], capacity_mw)

        return power

    def irradiance_to_power(self, irradiance: np.ndarray, temperature: np.ndarray = None,
                            capacity_mw: float = 0.5) -> np.ndarray:
        """
        辐照强度转换为光伏功率

        Args:
            irradiance: 辐照强度序列 (W/m²)
            temperature: 温度序列 (°C), 可选
            capacity_mw: 光伏额定容量 (MW)

        Returns:
            光伏功率序列 (MW)
        """
        # 获取光伏参数
        area = self.der_config['pv']['panel_area']          # 光伏板面积
        efficiency = self.der_config['pv']['efficiency']    # 转换效率
        temp_coef = self.der_config['pv']['temp_coef']      # 温度系数

        # 基础功率计算
        power = area * irradiance * efficiency / 1e6  # 转换为MW

        # 如果提供温度数据,考虑温度影响
        if temperature is not None:
            temp_correction = 1 + temp_coef * (temperature - 25)  # 标准测试温度25°C
            power = power * temp_correction

        # 限制在额定容量以内
        power = np.minimum(power, capacity_mw)

        # 辐照度低于阈值时功率为0
        power[irradiance < 50] = 0.0

        return power

    def convert_wind_data(self, wind_df: pd.DataFrame, capacities: Dict[str, float]) -> pd.DataFrame:
        """
        转换风速数据为各风机功率

        Args:
            wind_df: 风速DataFrame
            capacities: 各风机容量字典 {name: capacity_mw}

        Returns:
            风电功率DataFrame
        """
        power_df = pd.DataFrame(index=wind_df.index)

        # 假设所有风机使用相同的风速数据列
        wind_speed_col = wind_df.columns[0]  # 使用第一列作为风速数据

        for wt_name, capacity in capacities.items():
            power_df[wt_name] = self.wind_to_power(
                wind_df[wind_speed_col].values,
                capacity_mw=capacity
            )

        return power_df

    def convert_solar_data(self, solar_df: pd.DataFrame, capacities: Dict[str, float],
                          temp_df: pd.DataFrame = None) -> pd.DataFrame:
        """
        转换辐照数据为各光伏功率

        Args:
            solar_df: 辐照DataFrame
            capacities: 各光伏容量字典 {name: capacity_mw}
            temp_df: 温度DataFrame, 可选

        Returns:
            光伏功率DataFrame
        """
        power_df = pd.DataFrame(index=solar_df.index)

        # 假设所有光伏使用相同的辐照数据列
        irr_col = solar_df.columns[0]

        temperature = temp_df.iloc[:, 0].values if temp_df is not None else None

        for pv_name, capacity in capacities.items():
            power_df[pv_name] = self.irradiance_to_power(
                solar_df[irr_col].values,
                temperature=temperature,
                capacity_mw=capacity
            )

        return power_df


def create_der_power_profiles(all_data: Dict[str, pd.DataFrame],
                               network_config: Dict) -> Dict[str, pd.DataFrame]:
    """
    根据网络配置创建DER功率曲线

    Args:
        all_data: 包含所有实测数据的字典
        network_config: 网络配置字典

    Returns:
        各网络DER功率曲线字典
    """
    converter = PowerConverter()
    der_profiles = {}

    # 网络A
    net_a_config = network_config['network_a']['der']

    # A网光伏
    pv_a_caps = {pv['name']: pv['capacity_mw'] for pv in net_a_config['pv']}
    pv_a_power = converter.convert_solar_data(all_data['solar_irradiance'], pv_a_caps)

    # A网风电
    wt_a_caps = {wt['name']: wt['capacity_mw'] for wt in net_a_config['wind']}
    wt_a_power = converter.convert_wind_data(all_data['wind_speed'], wt_a_caps)

    der_profiles['network_a'] = pd.concat([pv_a_power, wt_a_power], axis=1)

    # 网络B
    net_b_config = network_config['network_b']['der']

    pv_b_caps = {pv['name']: pv['capacity_mw'] for pv in net_b_config['pv']}
    pv_b_power = converter.convert_solar_data(all_data['solar_irradiance'], pv_b_caps)

    wt_b_caps = {wt['name']: wt['capacity_mw'] for wt in net_b_config['wind']}
    wt_b_power = converter.convert_wind_data(all_data['wind_speed'], wt_b_caps)

    der_profiles['network_b'] = pd.concat([pv_b_power, wt_b_power], axis=1)

    # 网络C
    net_c_config = network_config['network_c']['der']

    pv_c_caps = {pv['name']: pv['capacity_mw'] for pv in net_c_config['pv']}
    pv_c_power = converter.convert_solar_data(all_data['solar_irradiance'], pv_c_caps)

    der_profiles['network_c'] = pv_c_power

    return der_profiles


if __name__ == "__main__":
    # 测试功率转换
    converter = PowerConverter()

    # 测试风电转换
    wind_speeds = np.array([2, 5, 8, 12, 15, 20, 30])
    wind_power = converter.wind_to_power(wind_speeds, capacity_mw=1.0)
    print("风速 (m/s):", wind_speeds)
    print("风电功率 (MW):", np.round(wind_power, 3))

    # 测试光伏转换
    irradiances = np.array([0, 100, 300, 500, 800, 1000])
    pv_power = converter.irradiance_to_power(irradiances, capacity_mw=0.5)
    print("\n辐照 (W/m²):", irradiances)
    print("光伏功率 (MW):", np.round(pv_power, 3))

    # 测试温度影响
    temperatures = np.array([10, 25, 40])
    for temp in temperatures:
        temp_array = np.full_like(irradiances, temp, dtype=float)
        pv_power_temp = converter.irradiance_to_power(
            irradiances, temperature=temp_array, capacity_mw=0.5
        )
        print(f"\n温度 {temp}°C 时光伏功率 (MW):", np.round(pv_power_temp, 3))
