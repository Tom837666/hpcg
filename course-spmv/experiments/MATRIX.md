# 对自己的矩阵执行 y = Ax

在course-spmv 目录运行。仅使用本地文件、Python 标准库及带 OpenMP 的 GCC，CPU 要求与主实验相同。脚本在独立临时目录中编译，结束后清理可执行文件。

~~~sh
python experiments/benchmark_matrix.py examples/three.mtx --vector examples/three-x.txt --threads 1 6
python tests/test_benchmark_matrix.py -v
~~~

机器不足 6 个逻辑处理器时，可先使用 `--threads 1`。小样例用于核对计算，计时容易受组队和调度开销影响。

## 手算示例

`examples/three.mtx` 只存了 3 个下三角项。读入后主对角线只计一次，另两个项各产生一个镜像项，CSR 共存储 5 项。

~~~text
    [ 6 -2  0 ]       [ 1 ]       [  6 - 4 ]       [  2 ]
A = [-2  0  4 ]   x = [ 2 ]  Ax = [ -2 +12 ]     = [ 10 ]
    [ 0  4  0 ]       [ 3 ]       [      8 ]       [  8 ]
~~~

可在结果目录的 `product.csv` 中按行号找到 2、10、8。把向量换成 1、1、1，对应的结果应为 4、2、4。

## 换成实际输入

矩阵使用 [Matrix Market 坐标格式](../MATRICES.md#自备坐标文件)。支持正行列数的矩形矩阵、空行以及零存储项。按输入顺序保留重复坐标。可选择读取向量文本，每列对应一个有限实数，中间用空白分隔，不含维数或标题。省略向量时沿用主实验的确定性初始化函数，列号 j 从 0 开始。

~~~text
x[j] = (((37 × j + 17) mod 1031) − 515) / 517
~~~

如果本地已经有经校验的邮件图，可以运行下面的命令。结果目录必须尚不存在，省略 `--out` 会自动在 runs 下创建时间戳目录。输入路径与显式输出路径均相对于当前工作目录。

~~~sh
python experiments/benchmark_matrix.py inputs/email-EuAll.mtx --threads 1 2 4 6 --out runs/email-demo
~~~

## 输出与验证

| 文件 | 内容 |
|---|---|
| product.csv | 指定的第一个线程数下，adaptive 实际计算的输出向量，行号从 1 开始 |
| raw.csv | 每个线程数下 6 种方法的 12 轮耗时、批次大小和最大绝对误差 |
| summary.csv | 每个配置的耗时中位数和相对于同线程 rows 的加速比 |
| environment.json | 矩阵及可选向量的 SHA-256、源码哈希、编译参数、CPU 和线程设置 |

先逐行构造 long double 参考结果，再比较 rows、nnz、avx2、nnz_avx2、adaptive 和 [split](LONG_ROWS.md)。每种方法预热 3 次。计时顺序轮换并反转，保证每种方法在每个顺序位置上出现两次。每个计时样本是 3 次连续调用的单次均值。计时只包括内核和 OpenMP 组队，读取、建表、校验与写文件均在计时外。

预热后以及每一批计时后都检查有限性和逐行误差，允许的绝对误差为 `1e-10 × (1 + |参考值|)`。非有限值、严重消去造成的超差、向量长度不符和线程数不符都会终止本次运行。任一方法校验失败时不会发布本次结果。

自选实验使用独立格式。请保留原始输入及其哈希，避免与课程固定网格的数据混合。
