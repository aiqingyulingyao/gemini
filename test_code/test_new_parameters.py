"""测试新经济参数是否生效"""
import sys
sys.path.append('.')

from game_layer.follower_optimizer import FollowerBOptimizer

# 创建优化器实例（传入配置路径）
config_path = 'utils/config.yaml'
optimizer_b = FollowerBOptimizer(config_path)

print("=" * 60)
print("检查Follower B的经济参数")
print("=" * 60)
print(f"diesel_cost_a: {optimizer_b.diesel_cost_a} (预期: 0.8)")
print(f"diesel_cost_b: {optimizer_b.diesel_cost_b} (预期: 1.0)")
print(f"storage_degrade_cost: {optimizer_b.storage_degrade_cost} (预期: 0.005)")

print("\n" + "=" * 60)
print("测试单时段优化")
print("=" * 60)

# 测试参数
test_price = 0.25  # 元/kWh
test_load = 0.15  # MW
test_pv = (0.08, 0.10, 0.12)  # MW
test_wind = (0.02, 0.03, 0.04)  # MW

result = optimizer_b.optimize(
    price=test_price,
    load=test_load,
    pv_pred=test_pv,
    wind_pred=test_wind,
    soc_init=0.5
)

print(f"\n输入:")
print(f"  Leader电价: {test_price} 元/kWh")
print(f"  负荷: {test_load} MW")
print(f"  光伏可用: {test_pv[1]} MW")
print(f"  风电可用: {test_wind[1]} MW")

print(f"\n输出:")
print(f"  购电 P_buy: {result['P_buy']:.4f} MW")
print(f"  售电 P_sell: {result['P_sell']:.4f} MW")
print(f"  净购电: {result['P_buy'] - result['P_sell']:.4f} MW")
print(f"  柴油发电: {result.get('P_diesel', 0):.4f} MW")
print(f"  光伏出力: {result.get('P_pv', 0):.4f} MW")
print(f"  风电出力: {result.get('P_wind', 0):.4f} MW")
print(f"  储能功率: {result.get('P_storage', 0):.4f} MW (负值=放电)")
print(f"  总成本: {result.get('cost', 0):.4f} 元")

# 能量平衡检查
supply = (result.get('P_pv', 0) + result.get('P_wind', 0) + 
          result.get('P_diesel', 0) + result['P_buy'] - 
          result.get('P_storage', 0))  # 储能充电为正
demand = test_load + result['P_sell']

print(f"\n能量平衡:")
print(f"  供应侧: {supply:.4f} MW")
print(f"  需求侧: {demand:.4f} MW")
print(f"  差值: {abs(supply - demand):.6f} MW")

print("\n" + "=" * 60)
print("诊断结论:")
print("=" * 60)

if result['P_buy'] < 0.001:
    print("[问题] 购电量几乎为0!")
    print("  -> 说明新参数未生效，或者优化器仍偏好自发电")
    print("  -> 需要进一步提高diesel_cost或降低purchase_cost系数")
elif result['P_buy'] - result['P_sell'] < 0:
    print("[问题] 净购电为负，仍在净售电!")
    print("  -> 需要进一步调整excessive_sale_penalty和sale_revenue")
else:
    print("[正常] 净购电>0，参数生效!")
    print(f"  -> 净购电量: {result['P_buy'] - result['P_sell']:.4f} MW")

