"""测试高负荷场景下是否会购电"""
import sys
sys.path.append('.')

from game_layer.follower_optimizer import FollowerBOptimizer

config_path = 'utils/config.yaml'
optimizer_b = FollowerBOptimizer(config_path)

print("=" * 60)
print("测试场景：高负荷时段（模拟用电高峰）")
print("=" * 60)

# 高负荷场景：负荷远超DER出力
test_price = 0.30  # 元/kWh（高峰电价）
test_load = 0.35  # MW（负荷较大）
test_pv = (0.05, 0.08, 0.10)  # MW（光伏出力较低）
test_wind = (0.01, 0.02, 0.03)  # MW（风力较弱）

result = optimizer_b.optimize(
    price=test_price,
    load=test_load,
    pv_pred=test_pv,
    wind_pred=test_wind,
    soc_init=0.3  # 储能电量较低
)

print(f"\n输入:")
print(f"  Leader电价: {test_price} 元/kWh")
print(f"  负荷: {test_load} MW")
print(f"  光伏可用: {test_pv[1]} MW")
print(f"  风电可用: {test_wind[1]} MW")
print(f"  初始SOC: 0.3")

print(f"\n输出:")
print(f"  购电 P_buy: {result['P_buy']:.4f} MW")
print(f"  售电 P_sell: {result['P_sell']:.4f} MW")
print(f"  净购电: {result['P_buy'] - result['P_sell']:.4f} MW")
print(f"  柴油发电: {result.get('P_diesel', 0):.4f} MW")
print(f"  光伏出力: {result.get('P_pv', 0):.4f} MW")
print(f"  风电出力: {result.get('P_wind', 0):.4f} MW")
print(f"  储能功率: {result.get('P_storage', 0):.4f} MW (负值=放电)")
print(f"  总成本: {result.get('cost', 0):.4f} 元")

# 能量平衡
supply = (result.get('P_pv', 0) + result.get('P_wind', 0) + 
          result.get('P_diesel', 0) + result['P_buy'] - 
          result.get('P_storage', 0))
demand = test_load + result['P_sell']

print(f"\n能量平衡:")
print(f"  供应侧: {supply:.4f} MW")
print(f"  需求侧: {demand:.4f} MW")
print(f"  差值: {abs(supply - demand):.6f} MW")

print("\n" + "=" * 60)
if result['P_buy'] > 0.01:
    print("[成功] 出现购电行为！紫色购电条应该可见！")
elif result.get('P_diesel', 0) > 0.01:
    print("[问题] 优先使用柴油发电而非购电，diesel_cost仍不够高")
else:
    print("[问题] 仍未购电，可能储能放电满足了缺口")

