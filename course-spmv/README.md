# SpMV on a multicore CPU

本项目从零实现双精度 CSR 矩阵向量乘法 y = Ax。目标是回答两个问题。按行分配工作何时会拖慢线程？相邻行结构相同，能否把 AVX2 的四个通道用在四个输出行上？

## 运行与复现

[课程分支说明](../COURSE.md) · [上游参考实现](../src/ComputeSPMV_ref.cpp) · [实验报告与原始记录](https://github.com/Tom837666/spmv-materials)

以下命令都在本分支的 course-spmv 目录执行。需要支持 AVX2、FMA 的 x86-64 CPU，Git、Python 3.9+ 和支持 OpenMP 的 GCC C++17。两份矩阵和上游源码随仓库提供。程序运行时无需下载数据或安装第三方 Python 包。

~~~sh
python preflight.py
python run.py --quick --hpcg
python check.py
python run.py --hpcg
~~~

preflight.py 检查环境和输入，常见问题见[排查说明](../COURSE.md#环境检查失败时)。带 --quick 的命令执行小规模计时和结果核验。check.py 包含这次快测，另做 60 个计划检查、输入格式与拆行测试、局部性验证和 Python 回归测试。最后一条执行完整计时。程序默认写入 runs 的新目录，也可使用 --out 指定尚不存在的目录。正式计时请单独运行，避免与其他任务争用 CPU 和内存。线程档位最高为 12，逻辑处理器较少时会超额订阅。

## 建表成本与相邻行复用

[独立实验](studies/reuse)对固定门槛和一个考虑调用次数的候选门槛做配对计时。运行 python studies/reuse/study.py --quick 可检查四个小输入，--full 覆盖 40 个受控矩阵、网格和两份真实输入。单次总耗时覆盖建表与多次乘法。该实验单独存档，保留原版主内核。

## 自选矩阵与输入向量

可直接计算本地 Matrix Market 矩阵的 y = Ax，保存实际输出向量，比较等行、按非零元分配、两种 AVX2 方案、自适应和拆行方法。下面的三阶样例应在 product.csv 中得到 2、10、8。省略向量时使用主实验的初始化公式。支持中文和含空格的文件路径。

~~~sh
python experiments/benchmark_matrix.py examples/three.mtx --vector examples/three-x.txt --threads 1
~~~

[手算过程、通用输入和结果字段](experiments/MATRIX.md) · [支持的 Matrix Market 格式](MATRICES.md#自备坐标文件)

## 直接查看每个线程的工作量

在 course-spmv 目录执行以下命令。第一条只生成 9 种合成矩阵与 64³ 网格，按 1、2、4、6、12 个线程输出 50 个执行计划。无需联网或准备输入文件。第二条额外读取已下载的两份 SuiteSparse 原始 .mtx，按 [MATRICES.md](MATRICES.md) 校验 SHA-256 后输出 60 个计划。已有同名 CSV 会保留。

~~~sh
python explain.py
python explain.py --data inputs --out runs/plans-with-real-inputs.csv
python tests/test_explain.py
~~~

终端展示六线程结果，CSV 保存全部五档。equal_row_nnz 和 adaptive_nnz 依次记录等行分区、自适应分区中各线程的非零元数。ρ 是最大工作量与平均值之比。六线程下，长行集中且每行平均 4 项的合成矩阵，ρ 从 3.25 降到约 1.00。

panel16_rows 和 panel4_rows 记录跨行向量化覆盖的行数。gather_rows 计入至少使用一次行内 gather 的行，scalar_only_rows 计入其余全程标量的行。四项相加等于输出总行数。六线程网格中 245,756 行采用跨行复用，16,388 行用标量计算。该程序来自本仓库 [course/hpcg 的计划检查工具](https://github.com/Tom837666/spmv-core/tree/1fa1c11369265df70adebc51f00e50954a267f33/course-spmv)，在计时程序之外检查执行计划。耗时和加速比仍由 run.py 测量。

## 程序与实验

| 路径 | 作用 |
|---|---|
| src/matrix.hpp | 校验及读取 Matrix Market 坐标，生成合成矩阵与 27 点模板 |
| src/kernels.hpp | 生成线程分区，完成标量、AVX2 gather 及多行复用 |
| explain.py 和 src/plan_stats.cpp | 离线核对分区负载、跨行复用与行内向量化覆盖率 |
| src/bench.cpp | 检查线程数和数值结果，交替顺序计时，包含可选上游对照 |
| src/calibrate.cpp | 测量大数组 triad 带宽和双精度 FMA 吞吐 |
| tests/ | 输入、异常、空行、长行、非整宽尾部与近似重复行测试 |
| scripts/fetch_matrices.py | 双重 SHA-256 检查，来源和许可见 [MATRICES.md](MATRICES.md) |
| scripts/summarize.py | 检查实验网格、汇总中位数、四分位数及带宽 |

### 单独观察向量访问局部性

运行 `python experiments/locality.py` 可在保持每个乘加操作数不变的条件下，同时重排列号和输入向量。实验分别比较标量和 AVX2 内核，逐位核验两种布局的输出，并独立统计每 256 行覆盖的 64 字节逻辑块。[实验原理、不同置换的复测方法和读数限制](experiments/LOCALITY.md)。

### 比较策略

- rows 是同线程等行标量基线。nnz 通过 CSR 行指针对累计非零元目标做二分定位。每行始终由一个线程写回。
- avx2 按行使用四通道 gather 和 FMA。nnz_avx2 在此基础上按非零元分区。零至三个尾部元素用标量处理。
- adaptive 计算等行分区中最大非零元数与均值之比 ρ。ρ > 1.15 则改用非零元分区，平均行长至少 16 才启用行内向量化。阈值是启发式选择。
- 自适应方法还对 67 处相邻行采样。至少 34 处相符则检查全部相邻行。只有系数逐项一致且对应列号逐项加一，才把同一分区内连续至少 4 行合并。每个 AVX2 通道产生一个输出，连续加载向量元素，免去水平归约。未匹配的边界行及尾行回退标量。计划只可在矩阵结构、值及线程数不变时复用。
- hpcg 仅对 64³ 网格的 27 点模板调用[原版 ComputeSPMV_ref](https://github.com/hpcg-benchmark/hpcg/blob/114602d458d1034faa52b71e4c15aba9b3a17698/src/ComputeSPMV_ref.cpp)。矩阵值和列号与自写内核共享，独立构造行指针视图，保留 OpenMP，禁用 MPI。这里只测单个算子，不代表完整 HPCG 排名或官方成绩。上游代码使用 [BSD-3-Clause](https://github.com/hpcg-benchmark/hpcg/blob/114602d458d1034faa52b71e4c15aba9b3a17698/LICENSE)，许可与参考源码一起保存在仓库根目录。

### 超长行的独立对照

一行占据大量非零元时，划分整行仍会留下一个很重的分区。执行 `python experiments/long_rows.py` 可比较整行分区与允许拆行的标量内核。程序保持列号、数值、输入向量和总工作量不变，单独改变行边界。详见[超长行实验、正确性测试与使用限制](experiments/LONG_ROWS.md)。此扩展单独输出数据，不改变上面的五种主测方法。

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

### 只读核对实验结果

`run.py` 会在收集结果后自动汇总。另行验收已有结果时，可以让脚本从原始计时重新计算，并与归档的 `summary.csv` 和正式实验的 `peaks.csv` 比对。检查模式不会写文件。文件名、各列、计时批次、试次、矩阵尺寸、线程数和计划标志须与本工程的实验格式一致。每个校准样本都必须为正且有限。快测、正式测量均可选择是否启用 HPCG。

~~~sh
python scripts/summarize.py runs/某次目录 --check
python tests/test_summary.py -v
~~~

去掉 `--check` 可重新生成汇总。所有输入和派生数值通过检查后，脚本才会替换已有表格。发现无效记录时，请先核对原始 CSV 和 `environment.json`，保留问题副本并重新测量。校验能发现记录不完整、参数混入和统计不一致，无法证明记录的来源。请勿把早期 Python 小实验与本次 C++ 数据混算。
