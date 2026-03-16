"""
快速测试脚本
验证各模块基本功能
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd


def test_import():
    """测试模块导入"""
    print("="*60)
    print("测试模块导入")
    print("="*60)

    try:
        # 测试核心依赖
        import matlab.engine
        print("✓ MATLAB Engine导入成功")

        import torch
        print("✓ torch导入成功")

        import flwr
        print("✓ flwr导入成功")

        from statsmodels.regression.quantile_regression import QuantReg
        print("✓ statsmodels导入成功")

        # 测试项目模块
        from utils.logger import get_logger
        print("✓ utils.logger导入成功")

        from data_preprocessing.load_real_data import RealDataLoader
        print("✓ data_preprocessing导入成功")

        from network_models.network_a_matpower import NetworkA_IEEE33
        print("✓ network_models导入成功")

        from prediction_layer.autoformer_module import AutoformerPredictor
        print("✓ prediction_layer导入成功")

        from federated_learning.fl_client import PowerGridFLClient
        print("✓ federated_learning导入成功")

        print("\n所有模块导入成功!")
        return True

    except ImportError as e:
        print(f"\n✗ 模块导入失败: {e}")
        print("请运行: pip install -r requirements.txt")
        print("MATLAB Engine需手动安装，参见 MATLAB_ENGINE_INSTALL.md")
        return False


def test_network_creation():
    """测试网络创建 - MATPOWER版本"""
    print("\n" + "="*60)
    print("测试网络创建")
    print("="*60)

    from network_models.network_a_matpower import NetworkA_IEEE33
    from network_models.network_b_matpower import NetworkB_CIGRE_MV
    from network_models.network_c_matpower import NetworkC_Microgrid

    try:
        # 网络A
        print("\n创建网络A...")
        net_a = NetworkA_IEEE33()
        mp_a = net_a.build_network()
        print(f"✓ 网络A创建成功: {len(mp_a.mpc['bus'])} 个节点")
        net_a.close()

        # 网络B
        print("\n创建网络B...")
        net_b = NetworkB_CIGRE_MV()
        mp_b = net_b.build_network()
        print(f"✓ 网络B创建成功: {len(mp_b.mpc['bus'])} 个节点")
        net_b.close()

        # 网络C
        print("\n创建网络C...")
        net_c = NetworkC_Microgrid()
        mp_c = net_c.build_network()
        print(f"✓ 网络C创建成功: {len(mp_c.mpc['bus'])} 个节点")
        net_c.close()

        print("\n所有网络创建成功!")
        return True

    except Exception as e:
        print(f"\n✗ 网络创建失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_power_flow():
    """测试潮流计算"""
    print("\n" + "="*60)
    print("测试潮流计算")
    print("="*60)

    from network_models.network_a_ieee33 import NetworkA_IEEE33
    import pandapower as pp

    try:
        # 创建网络
        net_a = NetworkA_IEEE33()
        net_a.build_network()

        # 设置DER功率
        net_a.update_der_power(
            pv_power={'PV1': 0.3, 'PV2': 0.4, 'PV3': 0.35},
            wt_power={'WT1': 0.5}
        )
        net_a.update_storage('ESS1', 0.15)

        # 运行潮流
        print("\n运行潮流计算...")
        converged = net_a.run_power_flow()

        if converged:
            voltages = net_a.get_voltage_profile()
            loss = net_a.get_total_loss()

            print(f"✓ 潮流收敛成功")
            print(f"  电压范围: {voltages.min():.4f} - {voltages.max():.4f} p.u.")
            print(f"  总网损: {loss:.4f} MW")
            return True
        else:
            print("✗ 潮流不收敛")
            return False

    except Exception as e:
        print(f"\n✗ 潮流计算失败: {e}")
        return False


def test_prediction():
    """测试预测模块"""
    print("\n" + "="*60)
    print("测试预测模块")
    print("="*60)

    from prediction_layer.autoformer_module import AutoformerPredictor

    try:
        # 创建模拟数据
        dates = pd.date_range('2023-01-01', periods=300, freq='H')
        net_power = 100 + np.sin(np.arange(300) * 2 * np.pi / 24) * 30 + np.random.randn(300) * 10

        train_df = pd.DataFrame({
            'net_power_mw': net_power[:250]
        }, index=dates[:250])

        # 创建预测器
        print("\n创建Autoformer模型...")
        predictor = AutoformerPredictor()
        predictor.create_model()

        print("训练模型...")
        predictor.fit(train_df[:200], train_df[200:])

        print("进行预测...")
        history = train_df.iloc[-168:]
        predictions = predictor.predict(history)

        print(f"✓ 预测成功: {len(predictions)} 小时")
        print(f"  预测均值: {predictions.mean():.2f} MW")
        return True

    except Exception as e:
        print(f"\n✗ 预测失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_quantile_regression():
    """测试分位数回归"""
    print("\n" + "="*60)
    print("测试分位数回归")
    print("="*60)

    from prediction_layer.quantile_predictor import QuantilePredictor

    try:
        # 创建模拟数据
        dates = pd.date_range('2023-01-01', periods=300, freq='H')
        net_power = 100 + np.sin(np.arange(300) * 2 * np.pi / 24) * 30 + np.random.randn(300) * 10

        train_df = pd.DataFrame({
            'net_power_mw': net_power[:250],
            'hour': dates[:250].hour,
            'day_of_week': dates[:250].dayofweek,
            'month': dates[:250].month
        }, index=dates[:250])

        # 创建预测器
        print("\n训练分位数回归模型...")
        predictor = QuantilePredictor()
        predictor.fit(train_df[:200], history_hours=24)

        print("预测区间...")
        history = train_df.iloc[-24:]
        interval = predictor.predict_interval(history)

        print(f"✓ 分位数回归成功")
        print(f"  下界: {interval['lower']:.2f} MW")
        print(f"  中位数: {interval['median']:.2f} MW")
        print(f"  上界: {interval['upper']:.2f} MW")
        print(f"  区间宽度: {interval['interval_width']:.2f} MW")
        return True

    except Exception as e:
        print(f"\n✗ 分位数回归失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def run_all_tests():
    """运行所有测试"""
    print("\n" + "="*60)
    print("快速测试 - 三层互联配电网系统")
    print("="*60)

    results = {}

    # 测试导入
    results['import'] = test_import()

    if not results['import']:
        print("\n⚠ 模块导入失败,跳过后续测试")
        return results

    # 测试网络
    results['network'] = test_network_creation()

    # 测试潮流
    results['powerflow'] = test_power_flow()

    # 测试预测
    results['prediction'] = test_prediction()

    # 测试分位数回归
    results['quantile'] = test_quantile_regression()

    # 汇总结果
    print("\n" + "="*60)
    print("测试结果汇总")
    print("="*60)

    total = len(results)
    passed = sum(results.values())

    for test_name, result in results.items():
        status = "✓ 通过" if result else "✗ 失败"
        print(f"{test_name:20s}: {status}")

    print(f"\n总计: {passed}/{total} 通过")

    if passed == total:
        print("\n🎉 所有测试通过!")
    else:
        print(f"\n⚠ {total - passed} 个测试失败")

    return results


if __name__ == "__main__":
    results = run_all_tests()

    # 返回失败数量作为退出码
    failed = sum(not v for v in results.values())
    sys.exit(failed)
