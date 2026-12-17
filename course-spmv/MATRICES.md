# 公开矩阵的来源与复现

两份输入均来自 [SuiteSparse Matrix Collection](https://sparse.tamu.edu/about)。本次获取时间为 2026 年 12 月 16 日。数据集条目提供矩阵 ID 和年份，下文用 SHA-256 标定实际使用的文件版本。原始矩阵及其文件头原样保留。

## 获取与校验

课程分支的 inputs 目录已保留两份原文件。在 course-spmv 下执行 `python scripts/fetch_matrices.py inputs --verify-only` 即可离线验证。下面是需要单独获取原文件时的用法。

在 `fetch_matrices.py` 所在目录运行。示例中可将 `data` 换成其他目标目录。脚本仅使用 Python 3 标准库。

```sh
python fetch_matrices.py data
python fetch_matrices.py data --verify-only
```

首次运行下载两个压缩包，共约 13.5 MB。脚本核对压缩包的哈希，只读取指定的矩阵文件，核对其哈希后再写入。两个原始文件共约 37.5 MB。已有同名文件时只校验，校验失败则停止。离线时可以把两份原始 `.mtx` 或两份同名 `.tar.gz` 放到目标目录。若将矩阵提交至 Git，建议用 `*.mtx -text` 保留换行符。

## 输入与署名

| 矩阵 | 来源与年份 | 维度 | 非零元数 | 单行非零元范围 | 空行数 |
|---|---|---:|---:|---:|---:|
| [Williams/mac_econ_fwd500](https://sparse.tamu.edu/Williams/mac_econ_fwd500) | 宏观经济模型，ID 2376，2008 | 206,500 × 206,500 | 1,273,389 | 1–44 | 0 |
| [SNAP/email-EuAll](https://sparse.tamu.edu/SNAP/email-EuAll) | 欧洲研究机构邮件有向图，ID 2289，2005 | 265,214 × 265,214 | 420,045 | 0–930 | 39,805 |

**mac_econ_fwd500** 的原作者未署名，整理者为 S. Williams、L. Oliker、R. Vuduc、J. Shalf、K. Yelick、J. Demmel。参考 [Optimization of Sparse Matrix-Vector Multiplication on Emerging Multicore Platforms](https://doi.org/10.1016/j.parco.2008.12.006)。[下载原始压缩包](https://sparse.tamu.edu/MM/Williams/mac_econ_fwd500.tar.gz)。

**email-EuAll** 的作者为 J. Leskovec、J. Kleinberg、C. Faloutsos，整理者为 J. Leskovec。参考 [Graph Evolution: Densification and Shrinking Diameters](https://snap.stanford.edu/data/email-EuAll.html)，ACM TKDD，2007。[下载原始压缩包](https://sparse.tamu.edu/MM/SNAP/email-EuAll.tar.gz)。

### 文件校验值

```text
SHA-256                                                           文件
0dec2952b2908e3d59e4179289245db7f2c84f9e5e6543e818491deed5978f82  mac_econ_fwd500.tar.gz
af42fcc1e72ef6c470ed247358cd7dd19dcf4d3e05acd354087717b66abc1684  mac_econ_fwd500.mtx
fe5fff38616d06744afb1c49ab1600aacf6a0160afb3960c30fb335750d42ec8  email-EuAll.tar.gz
45b93a767f37105dee48d6ba0689a27b34458139239d1a309d4f5cc1e0834344  email-EuAll.mtx
```

## 转换与边界

两份文件采用 Matrix Market 坐标格式 `general`，从 1 开始编号，按列排列。读入时行列下标各减 1，按行统计非零元并计算前缀和，再按行填入 CSR 的列索引和值数组。宏观经济模型保留实数值。邮件图为 `pattern` 类型，每个坐标取权重 1.0，保留方向和空行。两份输入均不做对称扩展。上述操作在内存中完成，不改写原始文件。

使用 6 个连续等行分区并将余数分配给前几个分区时，宏观经济矩阵最重分区的非零元数约为均值的 1.001 倍，邮件图约为 2.469 倍。这个比值刻画分区负载差异，不能直接作为实测加速比。邮件图有 930 个非零元的行，使用单字节保存行长会溢出，须使用更宽的索引类型或 CSR 行指针差值。

## 自备坐标文件

读取器支持 `%%MatrixMarket matrix coordinate`，数据类型可选 `real`、`integer` 或 `pattern`。实数必须有限，整数按有符号 64 位解析后转换为双精度，超过 53 位有效位的整数可能发生舍入。坐标从 1 开始，允许空行。重复坐标按输入顺序保留，乘法时每项都会参与累加。

- `general` 按原方向读取，可以是矩形。
- `symmetric` 要求方阵且只存主对角线和下三角，遵循 [NIST Matrix Market 坐标格式](https://math.nist.gov/MatrixMarket/formats.html)。读入时每个非对角项另写一个镜像项，对角线只写一次。头部计数是文件记录数，CSR 工作量按展开后的项数计算，最大为 2,147,483,647。
- 上三角对称输入、复数、反对称、厄米和稠密数组格式暂不支持。无效记录会报告输入名和行号。

例如下面的三条文件记录会产生五个 CSR 项。输入向量为 (1, 2, 3) 时，输出为 (2, 10, 8)。

~~~text
%%MatrixMarket matrix coordinate real symmetric
3 3 3
1 1 6
2 1 -2
3 2 4
~~~

在course-spmv 目录可离线运行格式与生成器测试。若已备好上面的两份原始矩阵，可再用最后一条命令复测。路径 `inputs` 相对course-spmv 目录。

~~~sh
python -c "from pathlib import Path; Path('build').mkdir(exist_ok=True)"
g++ -O2 -std=c++17 tests/matrix_test.cpp -o build/matrix_test
./build/matrix_test
./build/matrix_test inputs
~~~

## 许可与引用

[SuiteSparse 的许可说明](https://sparse.tamu.edu/about) 明确矩阵按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 发布。再分发时应保留作者、来源、文件头中的专门引用和许可信息，标明做过的更改，不额外限制接收者按许可使用。若发布修改后的矩阵，另取文件名和矩阵名并描述改动。

- Timothy A. Davis and Yifan Hu. 2011. [The University of Florida Sparse Matrix Collection](https://doi.org/10.1145/2049662.2049663). ACM Transactions on Mathematical Software, 38(1), Article 1.
- Scott P. Kolodziej et al. 2019. [The SuiteSparse Matrix Collection Website Interface](https://doi.org/10.21105/joss.01244). Journal of Open Source Software, 4(35), 1244.
