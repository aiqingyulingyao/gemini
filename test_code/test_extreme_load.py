"""测试极端高负荷场景：迫使购电"""
import sys
sys.path.append('.')

from game_layer.follower_optimizer import FollowerBOptimizer

config_path = 'utils/config.yaml'
optimizer_b = FollowerBOptimizer(config_path)

print("=" * 60)
print("测试场景：极端高负荷（迫使购电）")
print("=" * 60)

# 极端场景：负荷远超所有DER总出力
test_price = 0.25  # 元/kWh
test_load = 1.0  # MW（负荷极大）
test_pv = (0.05, 0.10, 0.15)  # MW
test_wind = (0.02, 0.03, 0.04)  # MW

result = optimizer_b.optimize(
    price=test_price,
    load=test_load,
    pv_pred=test_pv,
    wind_pred=test_wind,
    soc_init=0.2  # 储能电量很低
)

print(f"\n输入:")
print(f"  负荷: {test_load} MW")
print(f"  光伏: {test_pv[1]} MW")
print(f"  风电: {test_wind[1]} MW")
print(f"  储能最大放电: 0.8 MW")
print(f"  柴油最大: 2.0 MW")

print(f"\n输出:")
print(f"  购电 P_buy: {result['P_buy']:.4f} MW")
print(f"  售电 P_sell: {result['P_sell']:.4f} MW")
print(f"  净购电: {result['P_buy'] - result['P_sell']:.4f} MW")
print(f"  柴油发电: {result.get('P_diesel', 0):.4f} MW")
print(f"  光伏: {result.get('P_pv', 0):.4f} MW")
print(f"  风电: {result.get('P_wind', 0):.4f} MW")
print(f"  储能放电: {-result.get('P_storage', 0):.4f} MW")

# 验证能量缺口
der_total = (result.get('P_pv', 0) + result.get('P_wind', 0) + 
             result.get('P_diesel', 0) - result.get('P_storage', 0))
gap = test_load - der_total

print(f"\n能量缺口分析:")
print(f"  DER总出力: {der_total:.4f} MW")
print(f"  负荷需求: {test_load:.4f} MW")
print(f"  缺口: {gap:.4f} MW")
print(f"  购电填补: {result['P_buy']:.4f} MW")

if result['P_buy'] > 0.1:
    print("\n[成功] 购电量明显！参数调整生效！")
else:
    print("\n[失败] 仍未购电，经济模型存在严重问题")

