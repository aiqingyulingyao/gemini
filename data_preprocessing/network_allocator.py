"""
网络数据分配模块
将总负荷和DER功率分配给三个互联配电网
"""

import pandas as pd
import numpy as np
from typing import Dict, Tuple
import yaml


class NetworkDataAllocator:
    """网络数据分配器"""

    def __init__(self, config_path: str = "utils/config.yaml"):
        """
        初始化数据分配器

        Args:
            config_path: 配置文件路径
        """
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)

        self.network_config = self.config['networks']

    def allocate_load(self, total_load_df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
        """
        分配总负荷到各网络

        Args:
            total_load_df: 总电负荷DataFrame

        Returns:
            各网络负荷字典 {network_name: load_df}
        """
        # 获取分配比例
        ratio_a = self.network_config['network_a']['load_allocation']
        ratio_b = self.network_config['network_b']['load_allocation']
        ratio_c = self.network_config['network_c']['load_allocation']

        # 确保比例和为1
        total_ratio = ratio_a + ratio_b + ratio_c
        if not np.isclose(total_ratio, 1.0):
            raise ValueError(f"负荷分配比例之和应为1.0, 当前为{total_ratio}")

        # 假设总负荷在第一列
        total_load = total_load_df.iloc[:, 0].values

        # 分配负荷
        loads = {
            'network_a': total_load * ratio_a,
            'network_b': total_load * ratio_b,
            'network_c': total_load * ratio_c,
        }

        # 转换为DataFrame
        load_dfs = {}
        for net_name, load in loads.items():
            load_dfs[net_name] = pd.DataFrame(
                {'load_mw': load},
                index=total_load_df.index
            )

        print(f"负荷分配完成:")
        print(f"  网络A: {ratio_a*100:.1f}% - 平均 {loads['network_a'].mean():.2f} MW")
        print(f"  网络B: {ratio_b*100:.1f}% - 平均 {loads['network_b'].mean():.2f} MW")
        print(f"  网络C: {ratio_c*100:.1f}% - 平均 {loads['network_c'].mean():.2f} MW")

        return load_dfs

    def calculate_net_power(self, der_power_df: pd.DataFrame,
                            load_df: pd.DataFrame) -> pd.DataFrame:
        """
        计算净功率 (DER出力 - 负荷)

        Args:
            der_power_df: DER功率DataFrame
            load_df: 负荷DataFrame

        Returns:
            净功率DataFrame
        """
        # 计算总DER出力
        total_der = der_power_df.sum(axis=1)

        # 提取负荷
        load = load_df['load_mw'].values

        # 计算净功率
        net_power = total_der - load

        result_df = pd.DataFrame({
            'der_total_mw': total_der,
            'load_mw': load,
            'net_power_mw': net_power
        }, index=der_power_df.index)

        return result_df

    def create_network_datasets(self, der_profiles: Dict[str, pd.DataFrame],
                                 load_dfs: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
        """
        创建各网络完整数据集

        Args:
            der_profiles: DER功率曲线字典
            load_dfs: 负荷字典

        Returns:
            各网络完整数据集字典
        """
        datasets = {}

        for net_name in ['network_a', 'network_b', 'network_c']:
            # 合并DER功率和负荷
            der_df = der_profiles[net_name]
            load_df = load_dfs[net_name]

            # 计算净功率
            net_power_df = self.calculate_net_power(der_df, load_df)

            # 合并所有列
            dataset = pd.concat([der_df, net_power_df], axis=1)

            datasets[net_name] = dataset

            print(f"\n{net_name} 数据集创建完成:")
            print(f"  时间范围: {dataset.index[0]} 至 {dataset.index[-1]}")
            print(f"  数据点数: {len(dataset)}")
            print(f"  列: {dataset.columns.tolist()}")
            print(f"  净功率统计:")
            print(f"    平均: {dataset['net_power_mw'].mean():.2f} MW")
            print(f"    最大: {dataset['net_power_mw'].max():.2f} MW")
            print(f"    最小: {dataset['net_power_mw'].min():.2f} MW")

        return datasets

    def add_time_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        添加时序特征

        Args:
            df: 输入DataFrame

        Returns:
            添加时序特征后的DataFrame
        """
        df_copy = df.copy()

        # 提取时间特征
        df_copy['hour'] = df_copy.index.hour
        df_copy['day_of_week'] = df_copy.index.dayofweek
        df_copy['month'] = df_copy.index.month
        df_copy['day_of_year'] = df_copy.index.dayofyear

        # 周期性编码(使用sin/cos)
        df_copy['hour_sin'] = np.sin(2 * np.pi * df_copy['hour'] / 24)
        df_copy['hour_cos'] = np.cos(2 * np.pi * df_copy['hour'] / 24)
        df_copy['day_sin'] = np.sin(2 * np.pi * df_copy['day_of_week'] / 7)
        df_copy['day_cos'] = np.cos(2 * np.pi * df_copy['day_of_week'] / 7)

        # 是否周末
        df_copy['is_weekend'] = (df_copy['day_of_week'] >= 5).astype(int)

        return df_copy


class DatasetPreparer:
    """数据集准备器 - 整合所有预处理步骤"""

    def __init__(self, config_path: str = "utils/config.yaml"):
        """初始化"""
        self.config_path = config_path
        self.allocator = NetworkDataAllocator(config_path)

    def prepare_datasets(self, all_data: Dict[str, pd.DataFrame],
                        der_profiles: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
        """
        准备完整的网络数据集

        Args:
            all_data: 原始数据字典
            der_profiles: DER功率曲线字典

        Returns:
            各网络完整数据集(含时序特征)
        """
        # 1. 分配负荷
        load_dfs = self.allocator.allocate_load(all_data['electric_load'])

        # 2. 创建网络数据集
        datasets = self.allocator.create_network_datasets(der_profiles, load_dfs)

        # 3. 添加时序特征
        datasets_with_features = {}
        for net_name, dataset in datasets.items():
            datasets_with_features[net_name] = self.allocator.add_time_features(dataset)

        print("\n" + "="*60)
        print("数据集准备完成!")
        print("="*60)

        return datasets_with_features


if __name__ == "__main__":
    # 测试数据分配
    from load_real_data import RealDataLoader
    from power_converter import create_der_power_profiles
    import yaml

    # 加载配置
    with open("utils/config.yaml", 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    # 加载实测数据
    loader = RealDataLoader()
    all_data = loader.load_all_data()

    # 转换DER功率
    der_profiles = create_der_power_profiles(all_data, config['networks'])

    # 准备数据集
    preparer = DatasetPreparer()
    datasets = preparer.prepare_datasets(all_data, der_profiles)

    # 显示示例
    print("\n" + "="*60)
    print("网络A数据集示例 (前5行):")
    print("="*60)
    print(datasets['network_a'].head())

    print("\n" + "="*60)
    print("网络A数据集统计:")
    print("="*60)
    print(datasets['network_a'].describe())
