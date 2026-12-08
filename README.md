# XrayGuard · YOLO 安检图像识别实验

X 光图像教学实验，支持样片输入、模型选择和推理记录。

## 本地运行

安装依赖并运行 `python app.py`。将自行训练并获准使用的权重放入 `models/`，文件名见 `src/config.py`。训练脚本和配置在 `src/tools/`、`configs/`。

## 教学练习

使用获准的测试样片检查加载、推理记录与配置切换。截图中的归档指标沿用原实验条件。

## 界面与实验图

**X 光安检检测工作台**

![X 光安检检测工作台](docs/preview-01.webp)

**检测记录与筛选**

![检测记录与筛选](docs/preview-02.webp)

**桌面端模型与指标**

![桌面端模型与指标](docs/preview-03.webp)

**五种检测配置对比**

![五种检测配置对比](docs/preview-04.webp)

**验证集指标随轮次变化**

![验证集指标随轮次变化](docs/preview-05.webp)

**单帧推理耗时与吞吐**

![单帧推理耗时与吞吐](docs/preview-06.webp)

### 样片来源

- [IDuke / Wikimedia Commons（原图载入程序并截图）](https://commons.wikimedia.org/wiki/File:Xray-verkehrshaus.jpg)（[CC BY 2.5](https://creativecommons.org/licenses/by/2.5/)）
