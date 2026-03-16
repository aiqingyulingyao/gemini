"""修复ratio_a未定义错误"""

print("=" * 80)
print("修复 NameError: name 'ratio_a' is not defined")
print("=" * 80)

print("""
【问题】
  第640行使用ratio_a时，变量未定义
  
【原因】
  - ratio_a/b/c在第234-236行定义（阶段1的try块内）
  - 第640行在阶段3的try块内
  - 两个try块作用域不同，变量不可见

【解决方案】
  在阶段3的try块开始处（第455-461行）：
  - 重新读取utils/config.yaml
  - 定义ratio_a, ratio_b, ratio_c
  - 打印配置信息

【修改位置】
  train_complete_system.py 第455-461行（新增）

【预期结果】
  - ratio_a/b/c在阶段3中可用
  - 第640行可以正常使用ratio_a
  - 第842行可以正常使用ratio_a
  - 训练可以继续进行

现在可以重新运行训练！
""")

print("=" * 80)

