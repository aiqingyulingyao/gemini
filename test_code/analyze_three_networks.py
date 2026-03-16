"""分析A、B、C三网的购售电情况"""
import json
import numpy as np

with open('visualization_results/game/detailed_b_network_data.json', 'r', encoding='utf-8') as f:
    data = json.load(f)

network_b = data['network_b']

print("=" * 80)
print("当前三网购售电情况分析")
print("=" * 80)

# B网统计
p_buy_b = np.array([item['P_buy'] for item in network_b])
p_sell_b = np.array([item['P_sell'] for item in network_b])
net_b = p_buy_b - p_sell_b

print("\nB网（高损配电网）:")
print(f"  平均购电: {p_buy_b.mean():.6f} MW")
print(f"  平均售电: {p_sell_b.mean():.6f} MW")
print(f"  平均净购: {net_b.mean():.6f} MW")
print(f"  净购>0时段: {(net_b > 0).sum()}/24")
print(f"  最大购电: {p_buy_b.max():.6f} MW (时段{p_buy_b.argmax()})")

# 从配置文件读取容量信息
print("\n" + "=" * 80)
print("当前DER配置 (来自config.yaml)")
print("=" * 80)

print("\nB网:")
print("  光伏: 0.25 MW")
print("  风电: 0.38 MW")
print("  储能: 0.50 MW")
print("  负荷分配: 32%")

print("\nC网:")
print("  光伏: 0.30 MW (原值，未修改)")
print("  储能: 0.50 MW (原值，未修改)")
print("  负荷分配: 15%")

print("\nA网:")
print("  光伏: 1.9 MW (0.5+0.8+0.6)")
print("  风电: 1.0 MW")
print("  储能: 1.5 MW")
print("  负荷分配: 53%")

print("\n" + "=" * 80)
print("问题分析")
print("=" * 80)

print("""
当前情况:
- B网: 已有购电（1/24时段），DER容量已降低37.5%
- C网: DER容量未修改，可能仍然自给自足
- A网: 作为Leader，从外部电网购电（理论上也应该显示购电）

根本原因:
C网和A网的DER容量相对于负荷仍然过高，导致:
1. C网: 光伏0.3MW + 储能0.5MW vs 负荷15% (约0.087MW) -> 严重过剩
2. A网: 光伏1.9MW + 风电1.0MW + 储能1.5MW vs 负荷53% (约0.308MW) -> 过剩
""")

print("\n" + "=" * 80)
print("建议方案：统一降低三网DER容量")
print("=" * 80)

print("""
方案：对A、B、C三网统一降低DER容量约40%

A网 (Leader - 外部购电):
  光伏: 1.9 -> 1.1 MW (-42%)
    - PV1: 0.5 -> 0.3 MW
    - PV2: 0.8 -> 0.5 MW
    - PV3: 0.6 -> 0.3 MW
  风电: 1.0 -> 0.6 MW (-40%)
  储能: 1.5 -> 0.9 MW (-40%)
  负荷: 53% (不变)

B网 (Follower - 从A购电):
  光伏: 0.25 MW (已降低，保持)
  风电: 0.38 MW (已降低，保持)
  储能: 0.50 MW (已降低，保持)
  负荷: 32% (已提升，保持)

C网 (Follower - 从A购电):
  光伏: 0.30 -> 0.18 MW (-40%)
  储能: 0.50 -> 0.30 MW (-40%)
  负荷: 15% -> 18% (+20%)

预期效果:
- A网: 需要从外部电网购电 (5-10个时段)
- B网: 继续从A网购电 (当前1个时段 -> 预期3-5个时段)
- C网: 开始从A网购电 (当前0个时段 -> 预期2-4个时段)

理论依据:
- DER渗透率降低至合理范围(30-50%)
- 体现配电网对上级电网的依赖性
- 更符合实际工程场景(DER不可能完全自给自足)
""")

print("=" * 80)


