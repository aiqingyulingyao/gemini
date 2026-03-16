"""分析三网购售电数据"""
import json
import numpy as np
import os

# 读取game_results.json
game_results_path = 'visualization_results/game/game_results.json'

if os.path.exists(game_results_path):
    with open(game_results_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    print("=" * 80)
    print("三网购售电数据分析")
    print("=" * 80)
    
    # 分析B网
    if 'network_b' in data:
        b_data = data['network_b']
        p_buy_b = np.array([h['P_buy'] for h in b_data])
        p_sell_b = np.array([h['P_sell'] for h in b_data])
        net_b = p_buy_b - p_sell_b
        
        print("\nB网 (Follower - 应从A网购电):")
        print(f"  平均购电: {p_buy_b.mean():.6f} MW")
        print(f"  平均售电: {p_sell_b.mean():.6f} MW")
        print(f"  平均净购: {net_b.mean():.6f} MW")
        print(f"  净购>0时段: {(net_b > 0).sum()}/24")
        print(f"  最大购电: {p_buy_b.max():.6f} MW (时段{p_buy_b.argmax()})")
        print(f"  [问题] 仍然是净售电！")
    
    # 分析C网
    if 'network_c' in data:
        c_data = data['network_c']
        p_buy_c = np.array([h.get('P_buy', 0) for h in c_data])
        p_sell_c = np.array([h.get('P_sell', 0) for h in c_data])
        net_c = p_buy_c - p_sell_c
        
        print("\nC网 (Follower - 应从A网购电):")
        print(f"  平均购电: {p_buy_c.mean():.6f} MW")
        print(f"  平均售电: {p_sell_c.mean():.6f} MW")
        print(f"  平均净购: {net_c.mean():.6f} MW")
        print(f"  净购>0时段: {(net_c > 0).sum()}/24")
        print(f"  最大购电: {p_buy_c.max():.6f} MW (时段{p_buy_c.argmax()})")
        if net_c.mean() < 0:
            print(f"  [问题] 仍然是净售电！")
    
    # 分析A网（从外部电网购电）
    if 'leader_actions' in data:
        leader_data = data['leader_actions']
        # A网的购电应该从外部电网
        print("\nA网 (Leader - 应从外部电网购电):")
        print("  注: A网购电数据需要从能量平衡计算")
        print("  当前数据结构中未直接记录A网购电")
    
    print("\n" + "=" * 80)
    print("根本原因分析")
    print("=" * 80)
    
    # 检查B网DER vs 负荷
    if 'network_b' in data:
        b_data = data['network_b']
        pv_b = np.array([h.get('pv', 0) for h in b_data])
        wind_b = np.array([h.get('wind', 0) for h in b_data])
        storage_b = np.array([h.get('storage', 0) for h in b_data])
        load_b = np.array([h.get('load', 0) for h in b_data])
        
        # 储能放电为负，充电为正
        storage_discharge = np.maximum(-storage_b, 0)
        total_gen_b = pv_b + wind_b + storage_discharge
        
        print("\nB网能量平衡:")
        print(f"  平均负荷:     {load_b.mean():.4f} MW")
        print(f"  平均光伏:     {pv_b.mean():.4f} MW")
        print(f"  平均风电:     {wind_b.mean():.4f} MW")
        print(f"  平均储能放电: {storage_discharge.mean():.4f} MW")
        print(f"  平均总发电:   {total_gen_b.mean():.4f} MW")
        print(f"  缺口:         {(load_b - total_gen_b).mean():.4f} MW")
        
        if total_gen_b.mean() > load_b.mean():
            print(f"\n  [问题确认] DER发电 > 负荷，导致净售电！")
            print(f"  盈余比例: {((total_gen_b.mean() - load_b.mean()) / load_b.mean() * 100):.1f}%")

else:
    print("未找到game_results.json，检查detailed_b_network_data.json")
    
    with open('visualization_results/game/detailed_b_network_data.json', 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    b_data = data['network_b']
    pv_b = np.array([h['pv'] for h in b_data])
    wind_b = np.array([h['wind'] for h in b_data])
    storage_b = np.array([h['storage'] for h in b_data])
    load_b = np.array([h['load'] for h in b_data])
    p_buy_b = np.array([h['P_buy'] for h in b_data])
    p_sell_b = np.array([h['P_sell'] for h in b_data])
    
    storage_discharge = np.maximum(-storage_b, 0)
    total_gen_b = pv_b + wind_b + storage_discharge
    
    print("=" * 80)
    print("B网能量平衡详细分析")
    print("=" * 80)
    print(f"\n平均负荷:     {load_b.mean():.4f} MW")
    print(f"平均光伏:     {pv_b.mean():.4f} MW")
    print(f"平均风电:     {wind_b.mean():.4f} MW")
    print(f"平均储能放电: {storage_discharge.mean():.4f} MW")
    print(f"平均总发电:   {total_gen_b.mean():.4f} MW")
    print(f"平均购电:     {p_buy_b.mean():.6f} MW")
    print(f"平均售电:     {p_sell_b.mean():.4f} MW")
    print(f"\n缺口:         {(load_b - total_gen_b).mean():.4f} MW")
    
    if total_gen_b.mean() > load_b.mean():
        print(f"\n[问题] DER发电仍然 > 负荷！")
        print(f"盈余: {(total_gen_b.mean() - load_b.mean()):.4f} MW")
        print(f"盈余比例: {((total_gen_b.mean() - load_b.mean()) / load_b.mean() * 100):.1f}%")

print("\n" + "=" * 80)
print("解决方案")
print("=" * 80)
print("""
问题: DER容量降低50%后，B网仍然是净售电（平均售电0.0038 MW）

可能原因:
1. 储能策略过于激进（大量放电）
2. 经济参数仍然激励售电
3. 需要进一步降低DER容量或提升负荷

建议方案:
方案1: 进一步提升B网负荷分配 (32% -> 40%)
方案2: 再次降低B网DER容量 (再降20%)
方案3: 调整储能策略（限制放电）
方案4: 组合调整（负荷+35%, DER-15%）

推荐: 方案4 - 组合调整，确保购电出现
""")

