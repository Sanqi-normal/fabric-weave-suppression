# 打包说明与待排查问题

本包是原项目的**最小算法排查包**，只保留核心处理代码、测试、评价辅助模块，以及 5 张精选示例图片。原项目中的网页、脚本、完整实验输出和全部数据集均未包含。

## 项目目标

对织物近摄图像做底纹抑制：削弱正常编织形成的规则周期底纹，同时尽量保留毛团、绒毛等局部结构。输出仅用于辅助观察，不是毛球检测或起球等级判定。

核心模型：

```text
I_out = I_in - s * C * (1 - P) * T
```

- `T`：估计出的周期底纹分量
- `C`：局部周期性置信度
- `P`：局部细节保护权重
- `s`：处理强度

## 现有结果中可直接观察到的现象

打包时未附具体故障日志，以下现象来自仓库现有结果，供排查时优先参考：

1. **局部/保护路径在强周期真实样张上抑制偏弱。**
   - 样张 `clean_cotton_g5_000` 的现有指标记录：频带衰减为全局基线 `6.72 dB`、局部自适应 `1.81 dB`、局部+保护 `1.41 dB`；对应 `mean_abs_change` 为 `0.107 / 0.041 / 0.035`。
   - 在 `examples/03_real_clean_cotton_g5_000_compare.png` 中，局部与保护路径的结果肉眼已接近原图，而底纹仍清晰可见。
2. **同频局部目标难以与底纹分离。**
   - `examples/01_synthetic_same_frequency_hard_case.png` 展示了合成同频局部目标的困难案例。
   - 现有实验结论是：全局基线抑制更强但更容易误伤局部目标；保护模块能提高目标保真，但会牺牲部分背景抑制。
3. **代表样张上的取舍需要判定是否合理。**
   - `clean_cotton_g3_247` 的现有记录：频带衰减为 `10.37 / 5.12 / 3.64 dB`（全局 / 局部 / 局部+保护），见 `examples/02_real_clean_cotton_g3_247_compare.png`。
   - 需要判断局部路径的保守程度是合理取舍还是实现缺陷。

## 希望协助回答的问题

1. 上述抑制不足主要来自周期峰估计、局部窗融合/置信度映射，还是保护权重与增益补偿的相互作用？
2. 哪些现象属于方法固有限制（例如同频目标在频域不可分），哪些可以通过算法或参数设计实质改善？
3. 在不明显增加毛团/毛羽误伤的前提下，如何提高强周期底纹的抑制？
4. 请给出与具体文件、函数对应的改动建议，以及可量化验证方案。

## 包内结构

```text
README.md                 原项目说明（保留了完整背景与指标定义）
CASE.md                   本文件
requirements.txt
fabric/
  processing.py           主流水线、局部陷波、保护权重与增益合成
  spectrum.py             周期峰检测、高斯陷波、频带能量
  haar.py                 Haar 多尺度分解
  imageio.py              图像读取、裁剪、缩放
  synthetic.py            合成诊断案例生成
  metrics.py              合成与真实指标
tests/test_core.py
examples/                 精选图片及来源说明
```

原 `README.md` 中提到的 `app.py`、`scripts/`、`static/`、`results/` 等未随本包提供；仅按本包内文件运行测试和处理示例即可。详细输入输出对应关系见 `examples/README.md`。

## 最小环境与运行方式

```bash
pip install -r requirements.txt

# 运行核心单测
python -m unittest discover -s tests -v

# 对原始示例图运行完整处理路径
python -c "from fabric.imageio import load_rgb, save_rgb; from fabric.processing import ProcessParams, process_image; rgb = load_rgb('examples/original_clean_cotton_g3_247.png'); res = process_image(rgb, ProcessParams(method='full', strength=0.9)); save_rgb('out.png', res.rgb); print(res.stats)"
```

## 尚未提供的信息

- 产生 `example 03` 现象时的完整运行日志或中间图（T / C / P / 频谱）
- 用户明确期望的定量目标与可接受误伤上限
- 更大规模的独立真实样张评测

如需进一步定位，可要求补充对应样张使用 `full` 路径导出的中间分量图。
