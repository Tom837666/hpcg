# SpMV 课设 · 单机复现

[实现与实验方法](course-spmv/README.md) · [输入矩阵与许可](course-spmv/MATRICES.md) · [原始数据、报告和答辩稿](https://github.com/Tom837666/spmv-materials) · [HPCG 上游 PR #87](https://github.com/hpcg-benchmark/hpcg/pull/87)

本分支从 HPCG 的公开测试提交 [e4b3ef9](https://github.com/Tom837666/hpcg/commit/e4b3ef92763501602d7964079475caa2b66ab9f0) 开始，通过 Git subtree 将独立工程 [d8cddae](https://github.com/Tom837666/spmv-core/tree/d8cddaeb32c1ddc386da7f308427129d90ce5245) 放入 course-spmv。保留两条真实提交历史。根目录的 src 是官方参考实现，学生课设的优化位于 [course-spmv/src/kernels.hpp](course-spmv/src/kernels.hpp)。本分支为私有 Git 整合分支。GitHub 上的公开 fork 是 [Tom837666/hpcg](https://github.com/Tom837666/hpcg)，公开增量仅含两份测试文件。

## 在根目录运行

需要 x86-64 处理器支持 AVX2 和 FMA，安装 Python 3.9 及以上、Git 以及支持 OpenMP 的 GCC C++17 编译器。Windows 建议 MSYS2 UCRT64，运行前确认 g++、git 和 python 在 PATH。Linux 可使用 python3。首次克隆需要获得本私有仓库的访问权限，克隆完整后下面三步可断网运行。

~~~sh
git clone --branch course/hpcg --single-branch https://github.com/Tom837666/spmv-core.git spmv-review
cd spmv-review
python course-spmv/run.py --quick
python course-spmv/explain.py
python course-spmv/run.py --hpcg
~~~

| 步骤 | 通过条件 | 对应证据 |
|---|---|---|
| 快速验证 | 525 组核验，100 个配置，300 条计时 | 10 个小输入，1 和 6 线程 |
| 解释执行路径 | 60 份计划，逐段核对分区与行覆盖 | 12 个正式输入 × 5 档线程，无计时 |
| 正式实验 | 输入哈希、矩阵测试及误差校验通过，305 个配置，6,100 条计时 | 每组预热 3 次，正式计时 20 轮，每轮连续运行 3 次后取单次均值 |

程序在 course-spmv/runs 下生成新的文件或时间戳目录。运行正式实验时保持机器空闲，避免并行启动其他测试。请使用同一轮、同一线程、相同输入的时间中位数相除。实际耗时随硬件与系统调度变化。

## 怎样核查

1. 对照 [官方内核](src/ComputeSPMV_ref.cpp) 和 [课设实现](course-spmv/src/kernels.hpp)。脚本检查根目录 src 对应原版 114602d 的 Git 树，含头文件。所有正式输入已存放在 [inputs](course-spmv/inputs)，从 SuiteSparse 获取后原样保留。每次正式运行核对 SHA-256，完整出处和引用见 [MATRICES.md](course-spmv/MATRICES.md)。
2. 原始性能测量使用 [c3a1ea3](https://github.com/Tom837666/spmv-core/tree/c3a1ea3638d89952a5e263599b0b10e7a8275540)。本分支保留相同矩阵生成器、内核、计时与校准代码。新增的计划检查独立编译，不进入计时段。将缓存的参考源码与输入一起归档，便于复现。
3. 公开 PR 只测试参考内核的数值与边界。可进入 [测试目录](unittesting/ComputeSPMV_ref)，用 GNU Make 执行 check-all。Windows 用 mingw32-make。串行和 OpenMP 分别应通过 60 行与 6 行两个网格。上游是否合并以 PR 页面为准。
4. 官方 HPCG 文件保留[原许可](LICENSE)与署名。两份矩阵保留原始文件头，按 [SuiteSparse 的 CC BY 4.0 条款](https://sparse.tamu.edu/about) 引用。工具辅助和分工记录见[实验日志](https://github.com/Tom837666/spmv-materials/blob/main/LOG.md)。
