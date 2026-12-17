# 题目 19　SpMV / CSR · 单机多线程与向量化

[复现与历史](COURSE.md) · [优化内核](course-spmv/src/kernels.hpp) · [实验报告和数据](https://github.com/Tom837666/spmv-materials) · [6 条内部 PR](https://github.com/Tom837666/spmv-core/pulls?q=is%3Apr+is%3Amerged) · [上游测试 PR #87](https://github.com/hpcg-benchmark/hpcg/pull/87)

当前分支为 **course/spmv**。课程代码在 [course-spmv](course-spmv)，原版 HPCG 的 [src](src) 仅作对照。请在本分支根目录运行。第一条做离线回归，第二条独立进行完整测量。

~~~sh
python course-spmv/preflight.py
python course-spmv/check.py
python course-spmv/run.py --hpcg
~~~

第一条命令检查环境与输入，第二条运行回归测试，第三条开始计时。环境为 x86-64、AVX2、FMA、Git、Python 3.9+ 和支持 OpenMP 的 g++。若只想快速检查数值和运行路径，可用 python course-spmv/run.py --quick --hpcg。

## 怎么判断是否值得建表

[报告版 070318d](https://github.com/Tom837666/hpcg/tree/070318d253d137bb5b9bb5247ebf8e3c31aa50e8) 的主内核、计时和输入保持原样。新增的[独立对照实验](course-spmv/studies/reuse)将一次建表和 1、10、50 次乘法一起计时，比较固定门槛、按复用次数调整门槛、强制全扫和等行标量。另将原策略重复测量作为噪声对照。

~~~sh
python course-spmv/studies/reuse/test_study.py
python course-spmv/studies/reuse/study.py --quick
~~~

## 原始 HPCG 项目说明

########################################################
# High Performance Conjugate Gradient Benchmark (HPCG) #
########################################################

Jack Dongarra and Michael Heroux and Piotr Luszczek

Revision: 3.1

Date: March 28, 2019

## Introduction ##

HPCG is a software package that performs a fixed number of multigrid preconditioned
(using a symmetric Gauss-Seidel smoother) conjugate gradient (PCG) iterations using double
precision (64 bit) floating point values.

The HPCG rating is is a weighted GFLOP/s (billion floating operations per second) value
that is composed of the operations performed in the PCG iteration phase over
the time taken.  The overhead time of problem construction and any modifications to improve
performance are divided by 500 iterations (the amortization weight) and added to the runtime.

Integer arrays have global and local
scope (global indices are unique across the entire distributed memory system,
local indices are unique within a memory image).  Integer data for global/local
indices have three modes:

* 32/32 - global and local integers are 32-bit
* 64/32 - global integers are 64-bit, local are 32-bit
* 64/64 - global and local are 64-bit.

These various modes are required in order to address sufficiently big problems
if the range of indexing goes above 2^31 (roughly 2.1B), or to conserve storage
costs if the range of indexing is less than 2^31.

The  HPCG  software  package requires the availibility on your system of an
implementation of the  Message Passing Interface (MPI) if enabling the MPI
build of HPCG, and a compiler that supports OpenMP syntax. An implementation
compliant with MPI version 1.1 is sufficient.

## Installation ##

See the file `INSTALL` in this directory.

## Valid Runs ##

HPCG can be run in just a few minutes from start to finish.  However, official
runs must be at least 1800 seconds (30 minutes) as reported in the output file.
The Quick Path option is an exception for machines that are in production mode
prior to broad availability of an optimized version of HPCG 3.0 for a given platform.
In this situation (which should be confirmed by sending a note to the HPCG Benchmark
owners) the Quick Path option can be invoked by setting the run time parameter equal
to 0 (zero).

A valid run must also execute a problem size that is large enough so that data
arrays accessed in the CG iteration loop do not fit in the cache of the device
in a way that would be unrealistic in a real application setting.  Presently this
restriction means that the problem size should be large enough to occupy a
significant fraction of *main memory*, at least 1/4 of the total.

Future memory system architectures may require restatement of the specific memory
size requirements.  But the guiding principle will always be that the problem
size should reflect what would be reasonable for a real sparse iterative solver.

## Documentation ##

The source code documentation can be generated with a Doxygen (version 1.8 or
newer). In this directory type:

    doxygen tools/hpcg.dox

Doxygen will then generate various output formats in the `out` directory.

## Tuning ##

See the file `TUNING` in this directory.

## Bugs ##

Known problems and bugs with this release are documented in the file
`BUGS`.

## Further information ##

Check out  the website  http://www.hpcg-benchmark.org/ for the latest
information and performance results.
