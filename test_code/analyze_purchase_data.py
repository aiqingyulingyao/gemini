"""分析购电数据：检查为什么紫色购电条不可见"""
import sys
import json
import numpy as np
sys.path.append('.')

# 读取game_summary.json获取详细数据
with open('visualization_results/game/game_summary.json', 'r', encoding='utf-8') as f:
    data = json.load(f)

print("=" * 60)
print("分析购电数据")
print("=" * 60)

# 检查是否有详细的时序数据
if 'hourly_data' in data:
    hourly = data['hourly_data']
    
    # 分析Follower B
    if 'follower_b' in hourly:
        b_data = hourly['follower_b']
        print("\nFollower B (高损配电网) - 24小时数据:")
        print("-" * 60)
        
        for i, item in enumerate(b_data[:6]):  # 只打印前6小时
            buy = item.get('P_buy', 0)
            sell = item.get('P_sell', 0)
            net = buy - sell
            load = item.get('load', 0)
            pv = item.get('P_pv', 0)
            wind = item.get('P_wind', 0)
            storage = item.get('P_storage', 0)
            diesel = item.get('P_diesel', 0)
            
            print(f"时段 {i:2d}: 购={buy:.3f} 售={sell:.3f} 净购={net:.3f} | "
                  f"负荷={load:.3f} 光伏={pv:.3f} 风电={wind:.3f} 储能={storage:.3f} 柴油={diesel:.3f}")
        
        # 统计24小时
        buys = [item.get('P_buy', 0) for item in b_data]
        sells = [item.get('P_sell', 0) for item in b_data]
        nets = [b - s for b, s in zip(buys, sells)]
        
        print(f"\n统计 (24小时):")
        print(f"  平均购电: {np.mean(buys):.4f} MW")
        print(f"  平均售电: {np.mean(sells):.4f} MW")
        print(f"  平均净购: {np.mean(nets):.4f} MW")
        print(f"  净购>0的时段数: {sum(1 for n in nets if n > 0)}/24")
        print(f"  净售>0的时段数: {sum(1 for n in nets if n < 0)}/24")
        
        if max(buys) < 0.001:
            print("\n[警告] 购电几乎为0! 这就是紫色购电条不可见的原因!")
        
        if np.mean(nets) < 0:
            print("\n[警告] 平均净购为负值，说明B网仍在净售电!")

    # 分析Follower C
    if 'follower_c' in hourly:
        c_data = hourly['follower_c']
        print("\n\nFollower C (微网) - 24小时数据:")
        print("-" * 60)
        
        buys_c = [item.get('P_buy', 0) for item in c_data]
        sells_c = [item.get('P_sell', 0) for item in c_data]
        nets_c = [b - s for b, s in zip(buys_c, sells_c)]
        
        print(f"统计 (24小时):")
        print(f"  平均购电: {np.mean(buys_c):.4f} MW")
        print(f"  平均售电: {np.mean(sells_c):.4f} MW")
        print(f"  平均净购: {np.mean(nets_c):.4f} MW")
        print(f"  净购>0的时段数: {sum(1 for n in nets_c if n > 0)}/24")
        print(f"  净售>0的时段数: {sum(1 for n in nets_c if n < 0)}/24")

else:
    print("\n[错误] game_summary.json中没有hourly_data字段!")
    print("可用字段:", list(data.keys()))
    
    # 尝试读取game_input_predictions.json
    try:
        with open('visualization_results/game/game_input_predictions.json', 'r', encoding='utf-8') as f:
            pred_data = json.load(f)
        print("\n找到game_input_predictions.json，字段:", list(pred_data.keys()))
    except:
        print("也没有找到game_input_predictions.json")

print("\n" + "=" * 60)
print("诊断建议:")
print("=" * 60)
print("1. 如果购电=0或净购<0，说明经济参数调整未生效")
print("2. 需要检查follower_optimizer.py是否已被新参数重新训练")
print("3. 可能需要删除models/下的.pt缓存文件，强制重新训练")

