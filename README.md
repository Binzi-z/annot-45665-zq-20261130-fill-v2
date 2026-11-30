# 不可见字段的合成状态编码审计

对小素数有限域 GF(p) 上的纯数据线性编码做离线审计：判定多个受众各自拿到的
投影**联合起来**之后，表单里必须隐藏的私密位是否仍可取遍域上全部取值；一旦
发生约束，给出最小观测组与可由另一个程序独立验算的证书；并实测"线性变换某一
行被更新时复用消元状态"相对全量重算的收益。

所有数据均为虚构的确定性夹具，无网络、无外部服务、无随机性依赖（基准矩阵由
固定种子生成）。

## 1. 问题模型

一个表单版本 v 用线性映射 `y = M_v · x` 编码状态向量 x：

- `private_cols`：必须隐藏的私密（虚构）坐标；
- `public_cols`：可共享的公开坐标，审计时可取固定值；
- 每个版本带若干**渠道（受众）投影**，声明该受众能看到 M_v 的哪些行；
- `observations` 是当前**仍保留**的观测序列（版本、渠道、行号三元组），
  可跨版本、跨渠道，用来表达"授信撤回后旧投影仍被保留"。

把所有保留观测对应的行按序堆叠成联合矩阵 B（每行是一次发布的线性方程），
审计问题变成：在公开坐标固定后，B 的纤维 `{x : Bx = y, x_public 固定}` 是否
仍允许私密坐标取遍 GF(p)^k。

### 判定（与固定公开值无关）

固定公开坐标只平移仿射空间，不改变自由度，因此结论只由 B 的私密列块决定：

- `private_block_rank = rank(B[:, private])`
- `free_private_dimension = #private − private_block_rank`
- 每个输出的纤维大小恒为 `p^free_private_dimension`（穷举测试会逐纤维验证
  纤维大小均匀）；
- `leak = free_private_dimension < #private`；
- 某个私密列被完全决定 ⇔ 删去该列后私块秩严格下降。

### 两类不同的泄露证据

实现里严格区分两个常被混淆的概念：

1. **最小决定组（rank certificate）**：行数最少且包含意义极小的观测组，其
   私密列块满列秩。这些行可以彼此线性独立——例如 GF(2) 夹具的 boundary
   案例，两行独立却联合决定了私密位，此时不存在线性相关组。
2. **最小线性依赖组（relation certificate，拟阵回路）**：行数最少且删去任
   一行即恢复独立的观测组，附带非零系数使 `Σ cᵢ·rowᵢ = 0`。授信撤回场景里
   `r2 = r0 + r1` 就是一个三行回路。

两类证书都做了归一化（首个非零系数为 1）并写出逐列代入的零向量，验算端只
需要域四则运算和一个独立实现的秩函数，不需要消元库。

## 2. 目录结构

| 路径 | 作用 |
| --- | --- |
| `field.go` / `matrix.go` / `rref.go` | GF(p) 校验与四则运算、稠密矩阵、带行变换记录 R 的 Gauss-Jordan RREF、线性方程组求解 |
| `scenario.go` / `scenarios.go` | 场景模型、输入校验、三个命名场景与旧 fixture 适配器 |
| `audit.go` | 联合审计、最小决定组/回路枚举、两类证书构造与独立验算 |
| `enumerate.go` | 小域全枚举纤维、同像异值见证、与线性结论对拍 |
| `elim.go` | 复用消元状态 `R·A=E`：Sherman-Morrison 秩一快路径 + 通用秩一修复 |
| `scale.go` | 确定性规模夹具，操作计数与墙钟对比 |
| `io.go` | JSON 场景/报告读写，兼容旧 `fixture.json` |
| `cmd/audit` `cmd/verify` `cmd/scale` | 三个命令行入口 |
| `scripts/verify_cert.py` | 纯标准库 Python 异语言验算器（自带 GF(p) 高斯消元） |
| `testdata/*.json` | 三个命名场景的输入文件 |
| `artifacts/` | 已生成的报告与规模数据（git 忽略，可随时再生成） |

## 3. 三个命名场景（均有穷举对拍测试）

- **单版不决定、并行发布后决定**（`testdata/parallel.json`）：GF(3)、两个
  私密位；alpha、beta 各拿一行，单渠道不决定任何私密坐标，并行后私块满秩，
  9 个私密赋值对应 9 个单点纤维。行独立，故只有决定组证书、无回路证书。
- **跨受众、跨表单版本**（`testdata/cross_audience.json`）：v1 的行给
  audience1、修订版 v2 的行给 audience2；各自安全，拼接后决定全部私密位。
- **授信撤回后保留旧投影**（`testdata/revocation.json`）：v2 已不再向
  partner 发布，但 v1 的三行旧状态串仍被保留，三行回路继续泄露；用
  `RetainedOnlyCurrent` 清除旧版本观测后恢复安全（逐坐标口径，每个私密列
  在纤维内重新取遍全部域值）。

此外 `TestExhaustiveAgreementProperty` 对 GF(2)/GF(3) 上若干形状的**全部**
矩阵、全部列划分、全部保留前缀做穷举，要求消元结论与暴力枚举在每个实例上
一致，并对所有证书做独立验算。

## 4. 证书如何被另一个程序验算

Go 验算器：

```powershell
go run ./cmd/audit -in testdata/revocation.json -out artifacts/report.json
go run ./cmd/verify -in artifacts/report.json
```

异语言验算器（不共享任何 Go 代码，Python 标准库自带秩函数）：

```powershell
python scripts/verify_cert.py artifacts/report.json
```

验算内容：

- 关系证书：逐列代入 `Σ cᵢ·rowᵢ` 必须为零；删去任意一行恢复独立；
  `touched_private_cols` 与实际非零行一致；
- 决定组证书：重算私密子块秩等于私密列数；删去任意一行秩下降；
- 篡改测试（翻转系数、重复行、虚增秩、错标域）均被拒绝，见
  `TestCertificateTamperingRejected`。

## 5. 行更新时复用消元状态（规模夹具）

维护不变量 `R·A = E`（E 为 RREF，R 为累积行变换，可逆）。替换第 k 行为
`A' = A + e_k·dᵀ` 后：

- **满秩方阵快路径**：此时 E=I、R=A⁻¹，用 Sherman-Morrison 公式
  `R' = R − u·(dᵀR)/(1+dᵀu)`（u = R·e_k）在 O(n²) 域运算内恢复 R'=A'⁻¹；
  分母为零说明更新后矩阵奇异，自动回落。
- **通用路径**：先做秩一刷新 `E += u·dᵀ`，再对近乎归约的 E 做修复归约，
  行操作同步作用于 R。随机不变量测试与专门的奇异回落测试覆盖该路径
  （包括秩上升、秩下降、零行单元素回路）。

实测（12th Gen Intel i5-12500H，Windows，固定种子，可由
`go run ./cmd/scale -out artifacts/scale.json` 复现；数值随机器波动）：

| 域 | n | 更新次数 | 全量操作数 | 增量操作数 | 操作数提速 | 墙钟提速 |
| --- | --- | --- | --- | --- | --- | --- |
| GF(3)  | 16 | 32 | 66,382 | 19,246 | 3.45× | ~1.6× |
| GF(5)  | 32 | 64 | 1,319,770 | 240,275 | 5.49× | ~4.6× |
| GF(7)  | 48 | 96 | 7,338,259 | 321,483 | 22.83× | ~7.8× |
| GF(11) | 64 | 64 | 10,794,199 | 1,056,046 | 10.22× | ~7.7× |

基准测试（不含不变量检查，检查在正确性测试里逐步执行）：

```powershell
go test -bench "Benchmark(FullRebuild|Incremental)" -benchtime=20x .
```

## 6. 常用命令

```powershell
go test ./... -count=1          # 全部单元/属性/CLI 测试
go vet ./...
gofmt -l .
go run ./cmd/audit -in fixture.json
go run ./cmd/scale
```

场景 JSON 支持三种输入形态：完整 `ScenarioFile`、单个
`{field, map, observations}` 旧对象、以及仓库自带 `fixture.json` 的多案例
封装。仅支持素数域且有界（小域穷举的前提）；证书 JSON 中所有整数都是
0..p−1 的规范代表元，可手工逐列复核。
