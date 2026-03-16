"""全面分析三网购电情况"""
import json
import numpy as np

print("=" * 80)
print("三网购电情况全面分析 (2025/10/21 20:08)")
print("=" * 80)

# 读取B网数据
with open('visualization_results/game/detailed_b_network_data.json', 'r', encoding='utf-8') as f:
    data = json.load(f)

b_data = data['network_b']

# B网数据
p_buy_b = np.array([h['P_buy'] for h in b_data])
p_sell_b = np.array([h['P_sell'] for h in b_data])
net_b = p_buy_b - p_sell_b
load_b = np.array([h['load'] for h in b_data])
pv_b = np.array([h['pv'] for h in b_data])
wind_b = np.array([h['wind'] for h in b_data])
storage_b = np.array([h['storage'] for h in b_data])

# 储能分析
storage_discharge_b = np.maximum(-storage_b, 0)
total_gen_b = pv_b + wind_b + storage_discharge_b

print("\n【B网 - 高损配电网 (Follower)】")
print("-" * 80)
print(f"平均负荷:     {load_b.mean():.4f} MW")
print(f"平均DER:      {total_gen_b.mean():.4f} MW")
print(f"能量缺口:     {(load_b - total_gen_b).mean():.4f} MW")
print(f"\n平均购电:     {p_buy_b.mean():.6f} MW")
print(f"平均售电:     {p_sell_b.mean():.6f} MW")
print(f"平均净购:     {net_b.mean():.6f} MW")
print(f"净购>0时段:   {(net_b > 0).sum()}/24")

if (net_b > 0).sum() > 0:
    print(f"\n[成功] B网有购电！")
    print(f"购电时段: {[i for i in range(24) if net_b[i] > 0]}")
    print(f"最大购电: {p_buy_b.max():.6f} MW (时段{p_buy_b.argmax()})")
else:
    print(f"\n[问题] B网无购电")

# 读取game_summary看C网
with open('visualization_results/game/game_summary.json', 'r', encoding='utf-8') as f:
    summary = json.load(f)

print("\n【C网 - 微网 (Follower)】")
print("-" * 80)

# 从summary中提取C网数据
if 'hourly_results' in summary:
    hourly = summary['hourly_results']
    
    p_buy_c = []
    p_sell_c = []
    load_c = []
    pv_c = []
    storage_c = []
    
    for h in hourly:
        if 'follower_c' in h:
            fc = h['follower_c']
            p_buy_c.append(fc.get('P_buy', 0))
            p_sell_c.append(fc.get('P_sell', 0))
            pv_c.append(fc.get('P_pv', 0))
            storage_c.append(fc.get('P_storage', 0))
        # 从load_total和分配比例计算C网负荷
        load_c.append(h.get('load_total', 0) * 0.18)
    
    p_buy_c = np.array(p_buy_c)
    p_sell_c = np.array(p_sell_c)
    net_c = p_buy_c - p_sell_c
    load_c = np.array(load_c)
    pv_c = np.array(pv_c)
    storage_c = np.array(storage_c)
    
    storage_discharge_c = np.maximum(-storage_c, 0)
    total_gen_c = pv_c + storage_discharge_c
    
    print(f"平均负荷:     {load_c.mean():.4f} MW")
    print(f"平均DER:      {total_gen_c.mean():.4f} MW")
    print(f"能量缺口:     {(load_c - total_gen_c).mean():.4f} MW")
    print(f"\n平均购电:     {p_buy_c.mean():.6f} MW")
    print(f"平均售电:     {p_sell_c.mean():.6f} MW")
    print(f"平均净购:     {net_c.mean():.6f} MW")
    print(f"净购>0时段:   {(net_c > 0).sum()}/24")
    
    if (net_c > 0).sum() > 0:
        print(f"\n[成功] C网有购电！")
        print(f"购电时段: {[i for i in range(24) if net_c[i] > 0]}")
        print(f"最大购电: {p_buy_c.max():.6f} MW (时段{p_buy_c.argmax()})")
    else:
        print(f"\n[问题] C网无购电")

print("\n【A网 - 主动配电网 (Leader)】")
print("-" * 80)
print("A网从外部电网购电（通过能量平衡计算）")
print("需要查看可视化图确认紫色购电条是否显示")

print("\n" + "=" * 80)
print("总结")
print("=" * 80)

b_has_purchase = (net_b > 0).sum() > 0
c_has_purchase = (net_c > 0).sum() > 0 if 'hourly_results' in summary else False

print(f"""
购电实现情况:
  A网: 需查看可视化图
  B网: {'[成功] 有购电' if b_has_purchase else '[失败] 无购电'}
  C网: {'[成功] 有购电' if c_has_purchase else '[失败] 无购电'}

建议:
  请上传三张调度图 (network_a/b/c_dispatch.png) 以确认可视化效果
""")

print("=" * 80)

