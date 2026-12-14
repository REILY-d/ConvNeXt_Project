
import torch

# 创建一个随机矩阵，并放到 GPU 上
x = torch.rand(1000, 1000).cuda()

# 执行矩阵乘法
y = torch.mm(x, x)

# 输出结果
print("运算设备：", y.device)
print("运算结果矩阵大小：", y.shape)
print("GPU测试成功！")
