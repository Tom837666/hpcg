# SpMV on a multicore CPU

本项目从零实现双精度 CSR 矩阵向量乘法 y = Ax。目标是回答两个问题。按行分配工作何时会拖慢线程？相邻行结构相同，能否把 AVX2 的四个通道用在四个输出行上？

## 复现

需要支持 AVX2 和 FMA 的 x86-64 CPU、GCC 及 OpenMP、Python 3.9 以上版本。上游对照另需 Git。代码直接用 Python 标准库调度，无需 pip 包。测试环境为 Windows 10、MSYS2 UCRT64 GCC 16.2.0、Python 3.13.9。Linux 可使用带 libgomp 的 g++。运行前把编译器的 bin 目录放到 PATH，确认 g++ --version 可用。以下命令在 course-spmv 目录执行。若位于根目录，请看 [COURSE.md](../COURSE.md)。Windows 也可双击 demo.cmd 做离线快速演示。

~~~sh
# 不联网，运行 525 个正确性对比、10 组小规模输入和 1 与 6 线程两档的冒烟测试
python run.py --quick
# 正式实验，校验两个本地矩阵，用根目录的原版 HPCG 对照
python run.py --hpcg
# 完全独立的正式实验，省略 HPCG
python run.py
# 单独检查各分区工作量和实际命中跨行计算的行数
python explain.py
~~~

默认写到 runs 下的时间戳目录，旧数据不会被覆盖。可用 --out 指定一个尚不存在的结果目录。默认校验 inputs 内的两份 .mtx。使用 --data 时须指向相同文件的目录。启用 --hpcg 后会核对根目录 src 的原版 Git 树，无需联网。运行时请保持机器空闲，避免同时启动多个基准测试。在非 12 线程平台上，最后一组可能超额订阅。

## 程序与实验

| 路径 | 作用 |
|---|---|
| src/matrix.hpp | 校验及读取 Matrix Market 坐标，生成合成矩阵与 27 点模板 |
| src/kernels.hpp | 生成线程分区，完成标量、AVX2 gather 及多行复用 |
| src/bench.cpp | 检查线程数和数值结果，交替顺序计时，包含可选上游对照 |
| src/calibrate.cpp | 测量大数组 triad 带宽和双精度 FMA 吞吐 |
| tests/ | 输入、异常、空行、长行、非整宽尾部与近似重复行测试 |
| scripts/fetch_matrices.py | 双重 SHA-256 检查，来源和许可见 [MATRICES.md](MATRICES.md) |
| explain.py 和 src/plan_stats.cpp | 输出每个分区的工作量与向量化覆盖行数，不改变计时程序 |
| scripts/summarize.py | 检查实验网格、汇总中位数、四分位数及带宽 |

### 比较策略

- rows 是同线程等行标量基线。nnz 通过 CSR 行指针对累计非零元目标做二分定位。每行始终由一个线程写回。
- avx2 按行使用四通道 gather 和 FMA。nnz_avx2 在此基础上按非零元分区。零至三个尾部元素用标量处理。
- adaptive 计算等行分区中最大非零元数与均值之比 ρ。ρ > 1.15 则改用非零元分区，平均行长至少 16 才启用行内向量化。阈值是启发式选择。
- 自适应方法还对 67 处相邻行采样。至少 34 处相符则检查全部相邻行。只有系数逐项一致且对应列号逐项加一，才把同一分区内连续至少 4 行合并。每个 AVX2 通道产生一个输出，连续加载向量元素，免去水平归约。边界及尾行回退标量。计划只可在矩阵结构、值及线程数不变时复用。
- hpcg 仅对 64³ 网格的 27 点模板调用[原版 ComputeSPMV_ref](https://github.com/hpcg-benchmark/hpcg/blob/114602d458d1034faa52b71e4c15aba9b3a17698/src/ComputeSPMV_ref.cpp)。矩阵值和列号与自写内核共享，独立构造行指针视图，保留 OpenMP，禁用 MPI。这里只测单个算子，不代表完整 HPCG 排名或官方成绩。上游代码使用 [BSD-3-Clause](https://github.com/hpcg-benchmark/hpcg/blob/114602d458d1034faa52b71e4c15aba9b3a17698/LICENSE)，随该分支保留原始版权和许可声明。

### 实验设计与指标

9 个合成输入均为 240000 阶方阵，平均行长 k 取 4、12、24。每一档包含均匀、长行打散、长行集中三种布局。集中时前 1/4 行长 13k/4，其余行长 k/4。打散只调整行长排列。列号在对角线附近 2048 列环形窗口内不重复。mt19937 的行序、列号、数值种子依次为 20261216、20261217、20261218。另测一个结构化网格和两个真实矩阵。x[j] = (((37j+17) mod 1031) − 515) / 517。

正式实验使用 1、2、4、6、12 个线程。每配置预热 3 次，逐行核对 long double 参考结果，容差 1e-10 × (1 + |参考值|)。计时顺序轮换并反转，20 轮，每轮连续 3 次取单次均值。内核包含 OpenMP 组队和写回，不含数据准备、构造计划与验证。分区和分析费用另计，普通计划重复构建 200 次，需完整扫描的计划重复 5 次，取平均微秒。hpcg 的 plan_us=0 表示未计视图适配。操作系统调度线程，未强制绑核。

| 输出 | 含义 |
|---|---|
| raw.csv | 计时明细。ms 是每轮的单次均值。plan_us 与 max_abs_error 是配置级数据，在每轮重复记录 |
| summary.csv | 中位时间、Q1/Q3、相对同线程 rows 的加速比、相对同方法单线程的扩展比 |
| calibration.csv 和 peaks.csv | 192 MiB triad 与 12 路双精度 FMA 的逐次计时换算值与中位数 |
| environment.json 和各 txt | 代码版本、环境、输入校验和测试结果 |

计算量 2 × nnz。假定 CSR、x、y 各遍历一次，逻辑字节 B = 12 × nnz + 4 × (行数+1) + 8 × (列数+行数)。有效 GB/s = B / (ms × 10⁶)。算术强度 I = 2 × nnz / B。经验 Roofline = min(FMA 吞吐, triad 带宽 × I)。这里的逻辑字节并非硬件实际流量。缓存命中和跨行复用会改变物理访问量，不能据此声称突破 DRAM 峰值。若计入建表，重复 R 次的估算时间为 plan_us / 1000 + R × median_ms。

结果目录可独立重新汇总，例如 python scripts/summarize.py runs/某次目录。请勿把早期 Python 小实验与本次 C++ 数据混算。

## 核对执行计划

执行 python explain.py 生成独立的 CSV。equal_row_nnz 和 adaptive_nnz 按分区编号列出非零元数，用竖线分隔。initial_rho 与 adaptive_rho 是对应的最大值除以均值。panel16_rows 和 panel4_rows 统计一次处理 16 行或 4 行的跨行内核实际覆盖的行数。gather_rows 统计至少包含一组四项行内 gather 的行，可能同时有标量尾项。scalar_only_rows 包括整行走标量路径的行和空行。四项合计必须等于总行数。shared_nnz 统计跨行内核覆盖的非零元数量。数据来自对执行计划的逐段核对，不是硬件计数器读数。
