"""检查C网能量平衡"""
import json
import numpy as np

with open('visualization_results/game/game_summary.json', 'r', encoding='utf-8') as f:
    summary = json.load(f)

print("=" * 80)
print("C网能量平衡详细分析")
print("=" * 80)

if 'hourly_results' in summary:
    hourly = summary['hourly_results']
    
    for i in range(24):
        h = hourly[i]
        if 'follower_c' in h:
            fc = h['follower_c']
            load_c = h.get('load_total', 0) * 0.18
            
            pv = fc.get('P_pv', 0)
            storage = fc.get('P_storage', 0)
            ev = fc.get('P_ev', 0)
            p_buy = fc.get('P_buy', 0)
            p_sell = fc.get('P_sell', 0)
            
            # 储能放电为负
            storage_discharge = max(-storage, 0)
            storage_charge = max(storage, 0)
            
            # EV放电为负
            ev_discharge = max(-ev, 0)
            
            total_gen = pv + storage_discharge + ev_discharge
            deficit = load_c - total_gen
            
            print(f"时段{i:2d}: 负荷={load_c:.4f}, 光伏={pv:.4f}, 储能放={storage_discharge:.4f}, "
                  f"EV放={ev_discharge:.4f}, 总发电={total_gen:.4f}, 缺口={deficit:+.4f}, "
                  f"购={p_buy:.6f}, 售={p_sell:.6f}")

print("\n" + "=" * 80)
print("结论")
print("=" * 80)

print("""
如果所有时段缺口都<=0，说明C网完全自给自足，不需要购电。

解决方案:
1. 进一步降低C网DER容量（再降30-40%）
2. 或提升C网负荷分配（18% -> 25%）
3. 或限制EV放电能力

推荐: 组合调整
  - 光伏: 0.12 -> 0.08 MW (-33%)
  - 储能: 0.20 -> 0.15 MW (-25%)
  - 负荷: 18% -> 22% (+22%)
""")

print("=" * 80)

