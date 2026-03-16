import json

# 读取B网数据
with open('visualization_results/game/detailed_b_network_data.json', encoding='utf-8') as f:
    data = json.load(f)

# 统计售电和购电
sell_sum = sum(h['P_sell'] for h in data['network_b'])
buy_sum = sum(h['P_buy'] for h in data['network_b'])

print(f"B网24小时售电总和: {sell_sum:.6f} MW")
print(f"B网24小时购电总和: {buy_sum:.6f} MW")
print(f"售电时段: {[h['hour'] for h in data['network_b'] if h['P_sell'] > 0.0001]}")
print(f"购电时段: {[h['hour'] for h in data['network_b'] if h['P_buy'] > 0.0001]}")

# 检查售电数据范围
sell_values = [h['P_sell'] for h in data['network_b']]
print(f"\n售电数据统计:")
print(f"  最大售电: {max(sell_values):.6f} MW")
print(f"  平均售电: {sum(sell_values)/len(sell_values):.6f} MW")
print(f"  售电>0时段数: {sum(1 for v in sell_values if v > 0.0001)}/24")

