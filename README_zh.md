# he-privacy

基于 Paillier PHE 和 CKKS FHE 的隐私保护计算系统，附带隐私保护机器学习推理（PPML）。

## 项目概述

本项目实现了两种同态加密方案，并将其应用于隐私保护机器学习：

- **Paillier PHE** — 加法同态加密，从零实现
- **CKKS FHE** — 近似全同态加密，基于 [TenSEAL](https://github.com/OpenMined/TenSEAL)
- **PPML** — 在加密数据上进行逻辑回归推理，实现隐私保护 ML

## 快速开始

```bash
pip install -r requirements.txt

# 运行 PPML 演示（主 demo）
python apps/ppml_demo.py

# 运行薪资保密求和演示
python apps/salary_demo.py

# 运行所有测试
pytest tests/ -v

# 运行基准测试
python benchmarks/correctness.py
python benchmarks/performance.py
```

## 项目结构

```
he/
├── paillier/   # Paillier PHE 核心实现
├── ckks/       # CKKS 封装（TenSEAL）
└── ppml/       # 隐私保护 ML 推理
apps/           # 演示脚本
benchmarks/     # 正确性与性能测试
tests/          # pytest 单元测试
report/         # LaTeX 报告（课程提交）
```

## 依赖

- Python 3.10+
- 详见 `requirements.txt`
