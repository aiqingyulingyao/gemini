"""
主程序入口
三层互联配电网联邦强化学习系统
"""

import sys
import argparse
import yaml
from pathlib import Path

# 添加项目路径
sys.path.append(str(Path(__file__).parent))

from utils.logger import get_logger
from data_preprocessing.load_real_data import RealDataLoader
from data_preprocessing.power_converter import create_der_power_profiles
from data_preprocessing.network_allocator import DatasetPreparer
from network_models.network_a_ieee33 import NetworkA_IEEE33
from network_models.network_b_cigre_mv import NetworkB_CIGRE_MV
from network_models.network_c_cigre_lv import NetworkC_CIGRE_LV
from network_models.tie_line_model import TieLineInterconnection


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description='三层互联配电网联邦强化学习系统'
    )

    parser.add_argument(
        '--config',
        type=str,
        default='utils/config.yaml',
        help='配置文件路径'
    )

    parser.add_argument(
        '--mode',
        type=str,
        choices=['test_data', 'test_networks', 'test_prediction',
                'train_federated', 'run_simulation'],
        default='test_data',
        help='运行模式'
    )

    parser.add_argument(
        '--verbose',
        action='store_true',
        help='详细输出'
    )

    return parser.parse_args()


def test_data_loading(config_path: str, logger):
    """测试数据加载"""
    logger.info("="*60)
    logger.info("测试数据加载模块")
    logger.info("="*60)

    # 加载配置
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    # 加载实测数据
    loader = RealDataLoader(config_path)
    all_data = loader.load_all_data()

    # 划分数据集
    split_data = loader.split_all_data(all_data)

    # 转换DER功率
    logger.info("\n转换DER功率...")
    der_profiles = create_der_power_profiles(all_data, config['networks'])

    # 准备完整数据集
    logger.info("\n准备网络数据集...")
    preparer = DatasetPreparer(config_path)
    datasets = preparer.prepare_datasets(all_data, der_profiles)

    logger.info("\n数据加载测试完成!")
    logger.info(f"成功加载 {len(datasets)} 个网络的数据集")

    return datasets


def test_network_models(config_path: str, logger):
    """测试电网模型"""
    logger.info("="*60)
    logger.info("测试电网模型")
    logger.info("="*60)

    # 创建三个网络
    logger.info("\n创建网络A (IEEE 33节点)...")
    net_a = NetworkA_IEEE33(config_path)
    net_a.build_network()

    logger.info("\n创建网络B (CIGRE中压)...")
    net_b = NetworkB_CIGRE_MV(config_path)
    net_b.build_network()

    logger.info("\n创建网络C (CIGRE低压)...")
    net_c = NetworkC_CIGRE_LV(config_path)
    net_c.build_network()

    # 创建互联
    logger.info("\n创建三网互联...")
    tie_model = TieLineInterconnection(config_path)
    interconnection = tie_model.setup_three_network_interconnection(
        net_a.net, net_b.net, net_c.net
    )

    # 设置DER功率
    logger.info("\n设置DER功率...")
    net_a.update_der_power(
        pv_power={'PV1': 0.3, 'PV2': 0.5, 'PV3': 0.4},
        wt_power={'WT1': 0.6}
    )
    net_a.update_storage('ESS1', 0.2)

    net_b.update_der_power(
        pv_power={'PV_B1': 0.3},
        wt_power={'WT_B1': 0.4}
    )
    net_b.update_storage('ESS_B1', 0.15)

    net_c.update_der_power(pv_power={'PV_C1': 0.2})
    net_c.update_storage('ESS_C1', 0.1)

    # 运行潮流
    logger.info("\n运行潮流计算...")
    converged_a = net_a.run_power_flow()
    converged_b = net_b.run_power_flow()
    converged_c = net_c.run_power_flow()

    logger.info(f"网络A潮流收敛: {converged_a}")
    logger.info(f"网络B潮流收敛: {converged_b}")
    logger.info(f"网络C潮流收敛: {converged_c}")

    # 获取摘要
    logger.info("\n网络摘要:")
    for net, net_obj in [('A', net_a), ('B', net_b), ('C', net_c)]:
        summary = net_obj.get_network_summary()
        logger.info(f"\n网络{net}:")
        for key, value in summary.items():
            logger.info(f"  {key}: {value}")

    logger.info("\n电网模型测试完成!")

    return net_a, net_b, net_c, interconnection


def test_prediction_layer(datasets: dict, logger):
    """测试预测层"""
    logger.info("="*60)
    logger.info("测试预测层")
    logger.info("="*60)

    from prediction_layer.autoformer_module import AutoformerPredictor
    from prediction_layer.quantile_predictor import QuantilePredictor

    # 使用网络A的数据测试
    net_a_data = datasets['network_a']

    # 划分训练/验证集
    train_size = int(len(net_a_data) * 0.8)
    train_df = net_a_data.iloc[:train_size]
    val_df = net_a_data.iloc[train_size:]

    # 测试Autoformer
    logger.info("\n测试Autoformer预测...")
    autoformer = AutoformerPredictor()
    autoformer.create_model()
    autoformer.fit(train_df, val_df)

    # 预测
    history = net_a_data.iloc[-200:-24]
    predictions = autoformer.predict(history)
    logger.info(f"Autoformer预测完成: {len(predictions)} 小时")

    # 测试分位数回归
    logger.info("\n测试分位数回归...")
    quantile_pred = QuantilePredictor()
    quantile_pred.fit(train_df, history_hours=24)

    # 预测区间
    interval = quantile_pred.predict_multi_step(history, horizon=24)
    logger.info(f"分位数预测完成:")
    logger.info(f"  下界均值: {interval['lower'].mean():.2f} MW")
    logger.info(f"  中位数均值: {interval['median'].mean():.2f} MW")
    logger.info(f"  上界均值: {interval['upper'].mean():.2f} MW")

    logger.info("\n预测层测试完成!")

    return autoformer, quantile_pred


def main():
    """主函数"""
    # 解析参数
    args = parse_args()

    # 创建日志
    logger = get_logger("main", level="INFO" if args.verbose else "WARNING")

    logger.info("="*60)
    logger.info("三层互联配电网联邦强化学习系统")
    logger.info("="*60)
    logger.info(f"配置文件: {args.config}")
    logger.info(f"运行模式: {args.mode}")

    try:
        if args.mode == 'test_data':
            # 测试数据加载
            datasets = test_data_loading(args.config, logger)

        elif args.mode == 'test_networks':
            # 测试电网模型
            net_a, net_b, net_c, interconnection = test_network_models(
                args.config, logger
            )

        elif args.mode == 'test_prediction':
            # 先加载数据
            datasets = test_data_loading(args.config, logger)
            # 测试预测层
            autoformer, quantile_pred = test_prediction_layer(datasets, logger)

        elif args.mode == 'train_federated':
            logger.info("\n联邦学习训练模式(待完整实现)")
            logger.info("需要实现完整的联邦学习训练流程")

        elif args.mode == 'run_simulation':
            logger.info("\n仿真运行模式(待完整实现)")
            logger.info("需要实现完整的闭环仿真流程")

        else:
            logger.error(f"未知模式: {args.mode}")
            return

        logger.info("\n" + "="*60)
        logger.info("程序执行完成!")
        logger.info("="*60)

    except Exception as e:
        logger.error(f"程序执行失败: {e}")
        import traceback
        traceback.print_exc()
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
