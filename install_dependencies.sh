#!/bin/bash

echo "正在安装 DeepLabV3+ 项目依赖..."
echo

echo "检查Python环境..."
python3 --version
if [ $? -ne 0 ]; then
    echo "错误：未找到Python环境，请先安装Python 3.7+"
    exit 1
fi

echo
echo "升级pip..."
python3 -m pip install --upgrade pip

echo
echo "安装项目依赖..."
pip3 install -r requirements.txt

echo
echo "安装完成！"
echo
echo "可选：如果你有NVIDIA GPU，建议安装CUDA版本的PyTorch"
echo "请访问 https://pytorch.org/get-started/locally/ 获取适合你系统的安装命令"
echo 