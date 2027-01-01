# MNIST · 手写数字识别

TensorFlow / Keras 卷积分类器与 Pygame 手写输入界面。

## 使用

    python -m pip install tensorflow numpy pygame h5py
    python handwriting.py digits.h5
    python recognition.py digits.h5

训练时首次下载 MNIST。模型对 28×28 灰度图进行卷积、池化和分类，训练 10 轮后在测试集评估。拖动画笔写一个数字，再点击 Classify。界面样本与训练集的笔画分布可能不同。

本课程练习基于 [CS50 AI Handwriting 示例](https://cs50.harvard.edu/ai/) 的交互方式，仓库仅保留网络结构和重新编写的训练与演示入口。
