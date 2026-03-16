"""
实测数据加载模块
从201实测数据集中加载风、光、负荷等数据
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Tuple
import yaml


class RealDataLoader:
    """实测数据加载器"""

    def __init__(self, config_path: str = "utils/config.yaml"):
        """
        初始化数据加载器

        Args:
            config_path: 配置文件路径
        """
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)

        self.data_config = self.config['data']
        self.data_dir = Path(self.data_config['data_dir'])

    def load_wind_speed(self) -> pd.DataFrame:
        """
        加载全年风速数据

        Returns:
            风速数据DataFrame (8760小时)
        """
        file_path = self.data_dir / self.data_config['wind_speed_file']
        df = pd.read_excel(file_path)

        # 添加时间索引
        df['datetime'] = pd.date_range('2023-01-01', periods=len(df), freq='H')
        df.set_index('datetime', inplace=True)

        return df

    def load_solar_irradiance(self) -> pd.DataFrame:
        """
        加载全年辐照数据

        Returns:
            辐照数据DataFrame (8760小时)
        """
        file_path = self.data_dir / self.data_config['solar_irr_file']
        df = pd.read_excel(file_path)

        df['datetime'] = pd.date_range('2023-01-01', periods=len(df), freq='H')
        df.set_index('datetime', inplace=True)

        return df

    def load_electric_load(self) -> pd.DataFrame:
        """
        加载全年电负荷数据

        Returns:
            电负荷数据DataFrame (8760小时)
        """
        file_path = self.data_dir / self.data_config['elec_load_file']
        df = pd.read_excel(file_path)

        df['datetime'] = pd.date_range('2023-01-01', periods=len(df), freq='H')
        df.set_index('datetime', inplace=True)

        return df

    def load_cooling_load(self) -> pd.DataFrame:
        """
        加载全年冷负荷数据

        Returns:
            冷负荷数据DataFrame
        """
        file_path = self.data_dir / self.data_config['cool_load_file']
        df = pd.read_excel(file_path)

        df['datetime'] = pd.date_range('2023-01-01', periods=len(df), freq='H')
        df.set_index('datetime', inplace=True)

        return df

    def load_heating_load(self) -> pd.DataFrame:
        """
        加载全年热负荷数据

        Returns:
            热负荷数据DataFrame
        """
        file_path = self.data_dir / self.data_config['heat_load_file']
        df = pd.read_excel(file_path)

        df['datetime'] = pd.date_range('2023-01-01', periods=len(df), freq='H')
        df.set_index('datetime', inplace=True)

        return df

    def load_all_data(self) -> Dict[str, pd.DataFrame]:
        """
        加载所有数据

        Returns:
            包含所有数据的字典
        """
        data = {
            'wind_speed': self.load_wind_speed(),
            'solar_irradiance': self.load_solar_irradiance(),
            'electric_load': self.load_electric_load(),
            'cooling_load': self.load_cooling_load(),
            'heating_load': self.load_heating_load(),
        }

        print(f"成功加载{len(data)}类数据:")
        for name, df in data.items():
            print(f"  - {name}: {len(df)} 小时, 列: {df.columns.tolist()}")

        return data

    def split_by_months(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        按月份划分数据集

        Args:
            df: 输入数据DataFrame

        Returns:
            train_df, valid_df, test_df
        """
        train_months = self.data_config['train_months']
        valid_months = self.data_config['valid_months']
        test_months = self.data_config['test_months']

        train_df = df[df.index.month.isin(train_months)]
        valid_df = df[df.index.month.isin(valid_months)]
        test_df = df[df.index.month.isin(test_months)]

        return train_df, valid_df, test_df

    def split_all_data(self, data: Dict[str, pd.DataFrame]) -> Dict[str, Dict[str, pd.DataFrame]]:
        """
        划分所有数据集

        Args:
            data: 包含所有数据的字典

        Returns:
            嵌套字典 {data_type: {split: df}}
        """
        split_data = {}

        for data_type, df in data.items():
            train_df, valid_df, test_df = self.split_by_months(df)
            split_data[data_type] = {
                'train': train_df,
                'valid': valid_df,
                'test': test_df
            }

            print(f"\n{data_type} 数据集划分:")
            print(f"  训练集: {len(train_df)} 小时 (月份: {self.data_config['train_months']})")
            print(f"  验证集: {len(valid_df)} 小时 (月份: {self.data_config['valid_months']})")
            print(f"  测试集: {len(test_df)} 小时 (月份: {self.data_config['test_months']})")

        return split_data


if __name__ == "__main__":
    # 测试数据加载
    loader = RealDataLoader()

    print("="*60)
    print("加载实测数据...")
    print("="*60)

    # 加载所有数据
    all_data = loader.load_all_data()

    print("\n" + "="*60)
    print("划分数据集...")
    print("="*60)

    # 划分数据集
    split_data = loader.split_all_data(all_data)

    # 显示示例数据
    print("\n" + "="*60)
    print("电负荷数据示例 (前5行):")
    print("="*60)
    print(all_data['electric_load'].head())

    print("\n" + "="*60)
    print("风速数据统计:")
    print("="*60)
    print(all_data['wind_speed'].describe())
