# 题目 19　SpMV / CSR

[课程实现与指标](course-spmv/README.md) · [输入及许可](course-spmv/MATRICES.md) · [报告与日志](https://github.com/Tom837666/spmv-materials)

## 首次复现

完整克隆课程分支。需要带 AVX2、FMA 的 x86-64 CPU、Git、Python 3.9+、支持 OpenMP 的 g++。Windows 使用 MSYS2 UCRT64，确保 g++、python 和 git 在 PATH。Linux 可使用 python3。下列命令除克隆外均可离线完成。

~~~sh
git clone --single-branch -b course/spmv https://github.com/Tom837666/hpcg.git spmv-review
cd spmv-review
python course-spmv/preflight.py
python course-spmv/check.py
python course-spmv/run.py --hpcg
~~~

| 操作 | 应得到的结果 |
|---|---|
| preflight.py | 核对上游源码与两个输入的 SHA-256，检查 CPU 指令集和五档实际线程数 |
| check.py | 525 组内核对照，102 个小规模配置、306 条计时，60 个正式规模的执行计划，矩阵与扩展测试及 Python 回归 |
| run.py --hpcg | 哈希和误差核验通过，305 个配置、6,100 条计时与 35 组校准 |

按顺序执行各步。结果保存在 course-spmv/runs 的新目录。若只需执行计划，在根目录运行 python course-spmv/explain.py --data course-spmv/inputs。未指定 --data 时只检查 50 个合成输入计划。正式测量按相同输入、线程数和轮次比较时间中位数，避免后台任务干扰。

## 环境检查失败时

| 现象 | 排查方法 |
|---|---|
| 找不到编译器或链接失败 | 确认 g++ --version 可运行，必要时把环境变量 CXX 设为编译器可执行文件的完整路径。Windows 使用 MSYS2 UCRT64 工具链及静态 OpenMP 运行库。 |
| AVX2 或 FMA 不可用 | 检查物理机或虚拟机可见的指令集。用支持这两种指令的机器跑 C++。仅核对归档结果时，资料仓库的 [Python 核验脚本](https://github.com/Tom837666/spmv-materials/blob/main/tools/verify_course.py) 无需这些指令。 |
| 线程数小于请求值 | 查看 OpenMP 运行时的 OMP_THREAD_LIMIT 和任务配额。逻辑核不足 12 个时，即使能创建 12 个线程也可能发生超额订阅。 |
| 源码树或输入哈希不符 | 在保留当前目录的前提下，另行克隆上面指定的课程分支复查。不要将不同输入的计时混入同一组。 |

[环境检查](course-spmv/preflight.py) 以基础指令集临时编译探测程序，仅读取原始输入，不下载文件，不更改系统设置。

## 报告版本与扩展版本

九轮统计的最后一次测量来自 [070318d](https://github.com/Tom837666/hpcg/commit/070318d253d137bb5b9bb5247ebf8e3c31aa50e8)。该提交记录合并后的参考源码和完整开发历史。后续增加环境检查和[独立建表实验](course-spmv/studies/reuse)，两套计时分开保存。若要查看报告提交中的文件，可运行 git show 070318d:course-spmv/src/kernels.hpp。下列命令可检查主实验的实现是否保持一致，正常时没有输出。

~~~sh
git diff --exit-code 070318d HEAD -- src course-spmv/src course-spmv/inputs course-spmv/run.py course-spmv/check.py course-spmv/scripts
~~~

## 代码边界与历史

- 这个分支保留了 HPCG 上游 [114602d](https://github.com/hpcg-benchmark/hpcg/tree/114602d458d1034faa52b71e4c15aba9b3a17698) 和 [独立课设工程](https://github.com/Tom837666/spmv-core) 的提交历史。运行脚本会核对原版 src 的 Git 树和工作区。上游 [BSD 许可](LICENSE) 和矩阵的 [CC BY 4.0 引用](course-spmv/MATRICES.md) 随代码保存。
- 离线版 [1fa1c11](https://github.com/Tom837666/spmv-core/tree/1fa1c11369265df70adebc51f00e50954a267f33) 包含参考源码和未改动的输入。合并 [e856eb6](https://github.com/Tom837666/spmv-core/tree/e856eb673eda89997600487bc6ab9f0e1787f5ea) 时把独立工程放在 course-spmv 下。保留原有运行脚本的离线检查和新的输入验证。主计时、校准和内核与初测 [c3a1ea3](https://github.com/Tom837666/spmv-core/tree/c3a1ea3638d89952a5e263599b0b10e7a8275540) 相同。
- 下列六条 PR 在独立开发仓库合并，GitHub 的讨论、检查和时间保存在原页面。本分支可以通过 git log --graph 查看两条历史及合并点。
- 单独提交给 HPCG 的 [#87](https://github.com/hpcg-benchmark/hpcg/pull/87) 只涉及 [单进程参考内核回归测试](unittesting/ComputeSPMV_ref)。公共测试分支、课程分支与上游合并状态分别记录。可进入测试目录执行 make check-all，Windows 使用 mingw32-make。

| 记录 | 核查入口 |
|---|---|
| [#1](https://github.com/Tom837666/spmv-core/pull/1) 计划检查 | [分区和 SIMD 覆盖](course-spmv/explain.py) |
| [#2](https://github.com/Tom837666/spmv-core/pull/2) 对称输入 | [Matrix Market 转 CSR](course-spmv/MATRICES.md) |
| [#3](https://github.com/Tom837666/spmv-core/pull/3) 切分超长行 | [算法、工作量与实验](course-spmv/experiments/LONG_ROWS.md) |
| [#4](https://github.com/Tom837666/spmv-core/pull/4) 计时检查 | [拒绝缺失、重复和异常样本](course-spmv/tests/test_summary.py) |
| [#5](https://github.com/Tom837666/spmv-core/pull/5) 自选输入 | [手算与实测对照](course-spmv/experiments/MATRIX.md) |
| [#6](https://github.com/Tom837666/spmv-core/pull/6) 局部性 | [同时重排列号和输入向量](course-spmv/experiments/LOCALITY.md) |
