"""确认B网购电数据"""
import json
import numpy as np

with open('visualization_results/game/detailed_b_network_data.json', 'r', encoding='utf-8') as f:
    data = json.load(f)

b_data = data['network_b']
p_buy = np.array([h['P_buy'] for h in b_data])
p_sell = np.array([h['P_sell'] for h in b_data])
net = p_buy - p_sell

print("=" * 80)
print("B网购电数据确认")
print("=" * 80)

print(f"\n平均购电: {p_buy.mean():.6f} MW")
print(f"平均售电: {p_sell.mean():.6f} MW")
print(f"净购>0时段: {(net > 0).sum()}/24")

if (net > 0).sum() > 0:
    print(f"\n[成功] B网有购电！")
    print(f"购电时段: {[i for i in range(24) if net[i] > 0]}")
    print(f"最大购电: {p_buy.max():.6f} MW (时段{p_buy.argmax()})")
    
    print("\n购电时段详情:")
    print("时段 | 购电(MW) | 售电(MW) | 净购(MW)")
    print("-" * 50)
    for i in range(24):
        if net[i] > 0:
            print(f"{i:2d}   | {p_buy[i]:.6f} | {p_sell[i]:.6f} | {net[i]:+.6f}")
else:
    print("\n[问题] B网没有购电")

print("\n" + "=" * 80)
print("结论")
print("=" * 80)

if (net > 0).sum() > 0:
    print("""
购电功能已经实现！

问题可能是:
1. 购电量相对较小，在堆叠图中不明显
2. 图像颜色可能被其他成分覆盖
3. 需要查看network_b_dispatch.png确认

建议: 请查看 network_b_dispatch.png 文件
""")
else:
    print("""
购电功能未实现，需要继续调整参数
""")

print("=" * 80)

