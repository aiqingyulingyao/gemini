"""分析最新训练结果中的购售电数据"""
import sys
import json
import numpy as np
sys.path.append('.')

print("=" * 80)
print("分析最新训练结果中的B网购售电数据")
print("=" * 80)

# 尝试读取game_summary.json
try:
    with open('visualization_results/game/game_summary.json', 'r', encoding='utf-8') as f:
        summary = json.load(f)
    print("\n[信息] 找到game_summary.json")
    print(f"  周期数: {summary.get('num_periods', 'N/A')}")
except Exception as e:
    print(f"\n[错误] 无法读取game_summary.json: {e}")

# 检查是否有详细数据文件
import os
game_dir = 'visualization_results/game'
files = os.listdir(game_dir)
print(f"\n可用文件:")
for f in files:
    if f.endswith('.json'):
        print(f"  - {f}")

# 尝试从train_complete_system.py的输出推断数据结构
# 由于game_summary.json只有统计信息，我们需要找到存储24小时详细数据的文件

# 方法：直接读取train_complete_system.py中生成图像时使用的数据结构
print("\n" + "=" * 80)
print("尝试重现数据提取逻辑")
print("=" * 80)

# 检查是否有缓存的game_results
if os.path.exists('visualization_results/game/game_results_detailed.json'):
    with open('visualization_results/game/game_results_detailed.json', 'r', encoding='utf-8') as f:
        game_results = json.load(f)
    
    print("\n[成功] 找到详细game_results数据")
    
    # 分析B网数据
    if 'follower_b' in game_results[0]:
        print("\n网络B (高损配电网) - 前6小时详细数据:")
        print("-" * 80)
        print(f"{'时段':>4} {'购电':>8} {'售电':>8} {'净购':>8} {'光伏':>8} {'风电':>8} {'储能':>8} {'负荷':>8}")
        print("-" * 80)
        
        for i in range(min(6, len(game_results))):
            result = game_results[i]
            fb = result.get('follower_b', {})
            
            buy = fb.get('P_buy', 0)
            sell = fb.get('P_sell', 0)
            net = buy - sell
            pv = fb.get('P_pv', 0)
            wind = fb.get('P_wind', 0)
            storage = fb.get('P_storage', 0)
            load = result.get('load_b', fb.get('load', 0))
            
            print(f"{i:4d} {buy:8.4f} {sell:8.4f} {net:8.4f} {pv:8.4f} {wind:8.4f} {storage:8.4f} {load:8.4f}")
        
        # 24小时统计
        buys = [game_results[i]['follower_b'].get('P_buy', 0) for i in range(len(game_results))]
        sells = [game_results[i]['follower_b'].get('P_sell', 0) for i in range(len(game_results))]
        nets = [b - s for b, s in zip(buys, sells)]
        
        print("\n24小时统计:")
        print(f"  平均购电: {np.mean(buys):.6f} MW")
        print(f"  最大购电: {np.max(buys):.6f} MW")
        print(f"  平均售电: {np.mean(sells):.6f} MW")
        print(f"  平均净购: {np.mean(nets):.6f} MW")
        print(f"  净购>0时段: {sum(1 for n in nets if n > 0)}/24")
        print(f"  净售>0时段: {sum(1 for n in nets if n < 0)}/24")
        
        print("\n" + "=" * 80)
        print("诊断结论:")
        print("=" * 80)
        
        if np.max(buys) < 0.001:
            print("[严重问题] 购电量几乎为0！")
            print("  -> 经济参数修改未生效，或被缓存覆盖")
            print("  -> 建议：删除models/下的.pt文件，强制重新训练SAC")
        elif np.mean(buys) < 0.01:
            print("[问题] 购电量非常小（<0.01 MW平均）")
            print("  -> 可视化时被其他更大的功率覆盖")
            print("  -> 建议：调整Y轴范围或添加数据标签")
        else:
            print("[可视化问题] 购电量存在但不可见")
            print(f"  -> 最大购电: {np.max(buys):.4f} MW")
            print("  -> 建议：检查绘图代码中的堆叠顺序")
            
else:
    print("\n[警告] 未找到game_results_detailed.json")
    print("需要修改train_complete_system.py，在生成图像时保存详细数据")
    print("\n建议添加以下代码到train_complete_system.py:")
    print("""
# 在生成可视化之前
import json
with open('visualization_results/game/game_results_detailed.json', 'w', encoding='utf-8') as f:
    json.dump(game_results, f, indent=2, ensure_ascii=False)
""")

