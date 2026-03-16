"""分析负荷异常问题"""

print("=" * 80)
print("负荷异常分析")
print("=" * 80)

print("""
观察到的问题:
- 预期B网负荷: 0.2204 MW (38%)
- 实际B网负荷: 0.5046 MW
- 比例: 实际/预期 = 0.5046 / 0.2204 = 2.29倍

分析:
0.5046 / 0.2204 ≈ 2.29
这不是整数倍，说明可能有复杂的放大逻辑

让我们检查:
0.5046 / 0.58 = 0.87 (87%)
这说明B网占用了总负荷的87%！

可能原因:
1. LOAD_SCALE_FACTOR虽然改为1.0，但可能在其他地方还有放大
2. 负荷分配逻辑中的时变系数可能有问题
3. 可能是训练数据和推理数据的不一致

检查点:
1. train_complete_system.py中所有涉及load_b的地方
2. 博弈求解时的负荷数据来源
3. 预测数据是否被正确传递
""")

# 计算实际比例
actual_ratio = 0.5046 / 0.58
print(f"\n实际B网负荷占比: {actual_ratio*100:.1f}%")
print(f"配置B网负荷占比: 38%")
print(f"差异: {(actual_ratio - 0.38)*100:.1f}个百分点")

print("\n" + "=" * 80)
print("需要检查的代码位置")
print("=" * 80)

print("""
1. train_complete_system.py 第916-920行:
   prediction_data = {
       'load': {
           'lower': np.array(load_pred_lower) * LOAD_SCALE_FACTOR,
           ...
   
   虽然LOAD_SCALE_FACTOR=1.0，但这里的load_pred_lower等
   是从哪里来的？是否已经包含了分配比例？

2. 博弈求解时的负荷数据:
   game.solve_one_round(load_pred, ...)
   这里传入的load_pred是总负荷还是分配后的负荷？

3. Follower优化器中的load参数:
   follower_b.optimize(price, load, ...)
   这里的load是否正确？
""")

print("=" * 80)

