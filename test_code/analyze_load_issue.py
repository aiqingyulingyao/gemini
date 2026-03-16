"""详细分析最新结果"""

print("=" * 80)
print("最新训练结果分析 (2025/10/21 19:38)")
print("=" * 80)

print("""
[好消息] 购电出现了！
  净购>0时段: 11/24 (5-15时)
  平均购电: 0.037262 MW
  最大购电: 0.149845 MW (时段9)
  
[问题] 负荷仍然不对
  预期B网负荷: 0.2204 MW (38%)
  实际B网负荷: 0.7701 MW
  差异: 3.5倍！
  
  实际占比: 0.7701 / 0.58 ≈ 133%
  这意味着B网负荷超过了总负荷！不可能！

分析:
  负荷0.7701 MW远超预期，说明可能：
  1. 博弈求解时传入的负荷数据有问题
  2. 可能是总负荷 × 某个系数 × 时变系数的累积效应
  3. 需要检查stackelberg_game.py中的负荷传递逻辑
""")

# 计算比例
expected_load = 0.58 * 0.38
actual_load = 0.7701
ratio = actual_load / expected_load

print(f"\n负荷放大倍数: {ratio:.2f}x")
print(f"这可能是由于时变系数的累积效应")

print("\n" + "=" * 80)
print("需要检查的地方")
print("=" * 80)

print("""
1. stackelberg_game.py 第157行:
   load=load_pred[1] * ratio_b
   
   这里的load_pred[1]是什么？
   - 如果是总负荷的中值，那应该是正确的
   - 如果是某个放大后的值，就会出问题

2. train_complete_system.py 第1041行:
   load_pred = (load_pred_lower[hour], load_pred_median[hour], load_pred_upper[hour])
   
   这里的load_pred_median[hour]是什么值？
   需要确认是否是原始总负荷

建议:
  添加调试输出，打印博弈求解时传入的实际负荷值
""")

print("=" * 80)

