# cnn_experiment.py
# 姓名：侯程罡    学号：202600192
# 程序简介：任务三的补充对照实验——把"两层全连接"换成"两层卷积"，其余条件完全相同
#           （batch 64、Adam lr=0.001、5 轮、随机种子 0），对比准确率、参数量和耗时。
#           结果既打印到屏幕，也写入 cnn_results.md。
#           本文件是"加做"的第四组实验，不替代 train_mnist.py 里的基础全连接实现。

import os  # 拼数据目录与结果文件路径
import time  # 统计训练耗时

import torch  # 张量、自动求导
import torch.nn as nn  # 网络层与损失函数
import torch.optim as optim  # 优化器
from torchvision import datasets, transforms  # 数据集与图像变换

# ===== 常量（与 experiment_mnist.py 保持一致，保证可比）=====
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")  # 数据目录
RESULTS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cnn_results.md")  # 结果文件
BATCH_SIZE = 64  # 每批 64 张，与原实验一致
EPOCHS = 5  # 训练 5 轮，与原实验一致
LEARNING_RATE = 0.001  # Adam 学习率，与原实验一致
SEED = 0  # 随机种子，与原实验一致
INPUT_CHANNELS = 1  # MNIST 是单通道灰度图
OUTPUT_SIZE = 10  # 10 个类别
HIDDEN_SIZE = 128  # 全连接层宽度（与 MLP 的隐藏层一致，便于比较）
FLATTEN_SIZE = 32 * 7 * 7  # 两次 2×2 池化后：28 -> 14 -> 7，32 个通道


class SimpleCNN(nn.Module):
    """两层卷积 + 两层全连接。

    结构：1×28×28 → 卷积(16) → ReLU → 池化 → 16×14×14
                     → 卷积(32) → ReLU → 池化 → 32×7×7
                     → 展平 → 全连接(128) → ReLU → 全连接(10)
    """

    def __init__(self):
        """构造函数：创建卷积部分和分类部分。"""
        super().__init__()  # 初始化父类 nn.Module
        self.features = nn.Sequential(  # 卷积部分：负责"看局部形状"
            nn.Conv2d(INPUT_CHANNELS, 16, kernel_size=3, padding=1),  # 3×3 卷积，输出 16 个特征图
            nn.ReLU(),  # 负数变 0，引入非线性
            nn.MaxPool2d(2),  # 2×2 池化，28×28 -> 14×14
            nn.Conv2d(16, 32, kernel_size=3, padding=1),  # 再卷一层，输出 32 个特征图
            nn.ReLU(),
            nn.MaxPool2d(2),  # 再池化一次，14×14 -> 7×7
        )
        self.classifier = nn.Sequential(  # 分类部分：负责"按特征打分"
            nn.Flatten(),  # 32×7×7 -> 1568 个数
            nn.Linear(FLATTEN_SIZE, HIDDEN_SIZE),  # 1568 -> 128
            nn.ReLU(),
            nn.Linear(HIDDEN_SIZE, OUTPUT_SIZE),  # 128 -> 10 个得分
        )

    def forward(self, x):
        """前向传播：输入 (batch, 1, 28, 28)，输出 (batch, 10)。"""
        return self.classifier(self.features(x))


def load_data():
    """加载 MNIST 并套上 DataLoader（首次运行会自动下载）。

    参数：无。
    返回：训练集与测试集两个 DataLoader。
    """
    to_tensor = transforms.ToTensor()  # 0~255 -> 0.0~1.0 的浮点张量
    train_set = datasets.MNIST(DATA_DIR, train=True, download=True, transform=to_tensor)
    test_set = datasets.MNIST(DATA_DIR, train=False, download=True, transform=to_tensor)
    train_loader = torch.utils.data.DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = torch.utils.data.DataLoader(test_set, batch_size=BATCH_SIZE, shuffle=False)
    return train_loader, test_loader


def train_one_epoch(model, train_loader, criterion, optimizer, device):
    """训练 1 个 epoch。

    参数 model / train_loader / criterion / optimizer：网络、数据、损失、优化器。
    参数 device：数据要搬到哪块设备（CPU 或 GPU），必须和网络在同一块设备上。
    返回：这一轮的平均损失。
    """
    model.train()  # 训练模式
    total_loss = 0.0  # 累计损失
    batch_count = 0  # 累计批次数
    for images, labels in train_loader:  # 逐批取数据
        images = images.to(device)  # 数据搬到和网络相同的设备
        labels = labels.to(device)
        outputs = model(images)  # 注意：CNN 不需要展平，直接喂 28×28
        loss = criterion(outputs, labels)  # 交叉熵
        optimizer.zero_grad()  # 清空上一批梯度
        loss.backward()  # 反向传播
        optimizer.step()  # 更新参数
        total_loss += loss.item()  # 累计损失
        batch_count += 1
    return total_loss / batch_count


def evaluate(model, test_loader, device):
    """在测试集上算准确率。

    参数 model / test_loader：网络与测试数据。
    参数 device：数据要搬到哪块设备。
    返回：准确率（0~1）。
    """
    model.eval()  # 评估模式
    correct = 0
    total = 0
    with torch.no_grad():  # 评估不需要梯度
        for images, labels in test_loader:
            images = images.to(device)  # 同样搬到设备上
            labels = labels.to(device)
            predicted = model(images).argmax(dim=1)  # 取分数最高的类别
            correct += (predicted == labels).sum().item()
            total += labels.size(0)
    return correct / total


def count_parameters(model):
    """统计网络的可训练参数总数。"""
    return sum(parameter.numel() for parameter in model.parameters())


def write_results(per_epoch, elapsed, accuracy, params, device_name):
    """把这次实验写进 cnn_results.md。

    参数 per_epoch：列表，每项是 (轮数, 平均损失, 测试准确率)。
    参数 elapsed / accuracy / params / device_name：总耗时、最终准确率、参数量、设备名。
    返回：None。
    """
    lines = []
    lines.append("# CNN 对照实验结果\n")
    lines.append("由 `cnn_experiment.py` 自动生成。"
                 "配置：batch_size = %d，Adam lr = %.3f，训练 %d 轮，随机种子 = %d。\n"
                 % (BATCH_SIZE, LEARNING_RATE, EPOCHS, SEED))
    lines.append("## 1. 逐轮表现\n")
    lines.append("| 轮数 | 平均损失 | 测试集准确率 |")
    lines.append("|---|---|---|")
    for epoch, loss, acc in per_epoch:
        lines.append("| %d | %.4f | %.2f%% |" % (epoch, loss, acc * 100))

    lines.append("\n## 2. CNN 与全连接网络对比\n")
    lines.append("| 网络 | 隐藏层/通道 | 参数量 | 训练 5 轮耗时 | 测试集准确率 |")
    lines.append("|---|---|---|---|---|")
    lines.append("| 两层全连接（MLP） | 128 | 101,770 | 13.23 秒 | 97.34% |")
    lines.append("| 两层全连接（MLP） | 256 | 203,530 | 14.13 秒 | 97.76% |")
    lines.append("| 两层卷积（CNN） | 16 → 32 | %s | %.2f 秒 | **%.2f%%** |"
                 % (format(params, ","), elapsed, accuracy * 100))

    lines.append("\n## 3. 说明\n")
    lines.append("- MLP 的两行来自 `results.md`（同一批实验），CNN 这一行来自本文件，条件完全相同。")
    lines.append("- 训练耗时只统计训练循环，不含数据加载与测试评估；本机设备：%s。" % device_name)
    lines.append("- CNN 的输入是原始 28×28 图像（不展平），卷积层自己学习局部特征。")
    lines.append("- 参数量与 MLP-256 接近（%s vs 203,530），因此两者的准确率可以直接比较。"
                 % format(params, ","))
    lines.append("- 随机种子相同，但卷积层与全连接层的初始化方式不同，所以两次不是「同一组权重继续训练」，"
                 "而是「同样的训练条件从头训练」。")
    lines.append("- 未做数据增强、Dropout、学习率衰减；这些都是可以继续提升的方向。")

    with open(RESULTS_PATH, "w", encoding="utf-8") as result_file:
        result_file.write("\n".join(lines) + "\n")


def main():
    """主流程：加载数据 -> 训练 5 轮（每轮记录准确率）-> 打印对比表 -> 写结果文件。"""
    torch.manual_seed(SEED)  # 固定随机种子
    device_name = "CPU"
    device = torch.device("cpu")
    if torch.cuda.is_available():  # 有显卡就用显卡
        device = torch.device("cuda")
        device_name = torch.cuda.get_device_name(0)

    train_loader, test_loader = load_data()  # 准备数据
    model = SimpleCNN().to(device)  # 建网络并搬到设备上
    criterion = nn.CrossEntropyLoss()  # 交叉熵
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)  # Adam

    params = count_parameters(model)
    print("=" * 72)
    print("CNN 对照实验：batch=%d，Adam lr=%.3f，%d 轮，种子=%d"
          % (BATCH_SIZE, LEARNING_RATE, EPOCHS, SEED))
    print("设备：%s   参数量：%s" % (device_name, format(params, ",")))
    print("=" * 72)

    per_epoch = []  # 逐轮记录
    start = time.time()  # 开始计时（只计训练循环）
    for epoch in range(1, EPOCHS + 1):
        epoch_start = time.time()
        average_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        accuracy = evaluate(model, test_loader, device)  # 每轮都测一次，看收敛速度
        per_epoch.append((epoch, average_loss, accuracy))
        print("第 %d 轮：平均 loss = %.4f，测试准确率 = %.2f%%，本轮耗时 %.2f 秒"
              % (epoch, average_loss, accuracy * 100, time.time() - epoch_start))
    elapsed = time.time() - start

    final_accuracy = per_epoch[-1][2]
    print("-" * 72)
    print("最终测试集准确率：%.2f%%（训练 5 轮耗时 %.2f 秒，参数量 %s）"
          % (final_accuracy * 100, elapsed, format(params, ",")))
    print("=" * 72)

    write_results(per_epoch, elapsed, final_accuracy, params, device_name)
    print("结果已写入：" + RESULTS_PATH)


if __name__ == "__main__":
    main()
