"""临时修改：在train_complete_system.py中添加数据输出"""
import sys
sys.path.append('.')

print("""
建议在train_complete_system.py的第1505行之后添加以下代码，输出购售电详细数据：

# === 调试输出：检查购售电数据 ===
print("\\n" + "=" * 80)
print("B网购售电数据详细分析")
print("=" * 80)
print(f"{'时段':>4} {'购电':>10} {'售电':>10} {'净购':>10} {'显示购电':>10}")
print("-" * 80)
for i in range(24):
    net = buy_from_a_b[i] - sell_to_a_b[i]
    disp = max(net, 0)
    print(f"{i:4d} {buy_from_a_b[i]:10.6f} {sell_to_a_b[i]:10.6f} {net:10.6f} {disp:10.6f}")

print(f"\\n统计:")
print(f"  平均购电: {buy_from_a_b.mean():.6f} MW")
print(f"  平均售电: {sell_to_a_b.mean():.6f} MW")
print(f"  平均净购: {(buy_from_a_b - sell_to_a_b).mean():.6f} MW")
print(f"  最大购电: {buy_from_a_b.max():.6f} MW")
print(f"  净购>0时段: {sum(1 for i in range(24) if buy_from_a_b[i] > sell_to_a_b[i])}/24")

# 保存详细数据
import json
detailed_data = {
    "network_b": [
        {
            "hour": i,
            "P_buy": float(buy_from_a_b[i]),
            "P_sell": float(sell_to_a_b[i]),
            "net_purchase": float(buy_from_a_b[i] - sell_to_a_b[i]),
            "pv": float(pv_b[i]),
            "wind": float(wind_b[i]),
            "storage": float(storage_b_arr[i]),
            "diesel": float(diesel_b[i]),
            "load": float(load_b[i])
        }
        for i in range(24)
    ]
}
with open('visualization_results/game/detailed_b_network_data.json', 'w', encoding='utf-8') as f:
    json.dump(detailed_data, f, indent=2, ensure_ascii=False)
print("\\n已保存详细数据到: visualization_results/game/detailed_b_network_data.json")
print("=" * 80)
""")

print("\n或者，您可以直接查看控制台输出，找到类似这样的日志:")
print("  [INFO] 从博弈结果提取调度数据:")
print("  ... (应该有购售电数据)")
print("\n如果看到这些数据，请告诉我具体的数值，我可以诊断问题！")

