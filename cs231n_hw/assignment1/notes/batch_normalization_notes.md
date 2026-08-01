# Batch Normalization：训练与测试阶段的统计量

对，你理解得基本完全正确。

Batch Normalization 在不同阶段使用的均值和方差不同。

## 训练阶段

训练时，一个 mini-batch 中有很多样本，因此可以直接计算当前 batch 的均值和方差：

$$
\mu_B = \frac{1}{N}\sum_{i=1}^{N}x_i
$$

$$
\sigma_B^2 = \frac{1}{N}\sum_{i=1}^{N}(x_i-\mu_B)^2
$$

然后用它们归一化当前 batch：

$$
\hat{x}=\frac{x-\mu_B}{\sqrt{\sigma_B^2+\epsilon}}
$$

同时，程序会持续更新 running mean 和 running variance：

```python
running_mean = momentum * running_mean + (1 - momentum) * batch_mean
running_var = momentum * running_var + (1 - momentum) * batch_var
```

例如 `momentum = 0.9`：

```python
running_mean = 0.9 * old_running_mean + 0.1 * current_batch_mean
```

它相当于对训练过程中各个 batch 的统计量做指数移动平均。

## 测试和验证阶段

测试或验证时，不再使用当前 batch 的均值和方差，而是使用训练期间保存的：

```python
running_mean
running_var
```

主要原因是：测试时可能只有一个样本，或者测试样本的分组方式不固定。如果使用当前测试 batch 的统计量：

- 单个样本无法得到可靠的统计量；
- 一个样本的预测会受到同一 batch 中其他样本的影响；
- batch 大小改变时，预测结果也可能改变；
- 线上推理通常是一个样本一个样本地进行的。

所以整体过程是：

```text
训练模式：
当前 batch → 计算 batch mean/var → 完成归一化
                              ↘ 更新 running mean/var

测试模式：
测试数据 → 使用已保存的 running mean/var → 完成归一化
```

## 在这份作业中的实现

例如有两个 Batch Normalization 层时：

```python
self.bn_params = [
    {"mode": "train"},
    {"mode": "train"},
]
```

每个字典之后通常会由 `batchnorm_forward` 加入对应层的运行均值和运行方差：

```python
{
    "mode": "train",
    "running_mean": ...,
    "running_var": ...,
}
```

切换到测试阶段时：

```python
for bn_param in self.bn_params:
    bn_param["mode"] = "test"
```

`batchnorm_forward` 看到 `"test"` 后，就会使用 `running_mean` 和 `running_var`，而不是重新统计测试 batch。

验证阶段虽然通常有很多样本，但它仍属于推理阶段，因此也应该使用 `test` 模式和训练时积累的 running statistics。不能使用验证集本身计算统计量，否则预测结果会依赖验证 batch 的组成。
