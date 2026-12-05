# GeoSDK

GeoSDK 将自然语言描述的 GIS 任务转换为受限程序。后端将程序编译为计算图，校验后执行。GeoSDK Studio 提供任务输入，以及生成代码、计算图和分析结果的查看界面。

## 本地运行

首次安装或需要重建依赖时，准备 Python 3.12、uv 和 Node.js，在项目根目录执行下列 PowerShell 命令。

~~~powershell
.\scripts\setup.ps1
Push-Location frontend
npm ci
npm run build
Pop-Location
~~~

使用合成 NDVI 数据启动 Studio。在当前 PowerShell 设置 `GEOSDK_BASE_URL`、`GEOSDK_MODEL` 和 `GEOSDK_API_KEY` 后，可在 Studio 运行自然语言任务。变量名和示例值见 [.env.example](.env.example)。

~~~powershell
.\.venv-geosdk\Scripts\geosdk.exe demo --directory runtime/demo
.\.venv-geosdk\Scripts\geosdk.exe serve --catalog runtime/demo/data/catalog.json --jobs-root runtime/studio-jobs --port 8765
~~~

打开 [GeoSDK Studio](http://127.0.0.1:8765/)。可输入「计算 demo:image 的 NDVI，并按 demo:zones 统计有效像元数、均值、最小值和最大值」。已有正式实验数据包时，可将 `--catalog` 改为 `data/studio_catalog.json`。测试命令为 `.\scripts\test.ps1`。

## 项目目录

| 目录 | 内容 |
| --- | --- |
| [src/geosdk](src/geosdk) | SDK、编译器、执行器和 API |
| [src/geosdk_experiments](src/geosdk_experiments) | 实验题包、运行计划、执行与离线评分 |
| [frontend](frontend) | GeoSDK Studio 前端 |
| [opensource](opensource/README.md) | 50 题实验的任务索引、独立参考实现、评分规则和复现方法 |
| [实验汇总](outputs/experiment50-records/summary.json) | 三模型逐路径正确数及失败阶段统计 |

正式数据包的来源与再分发条件见[数据说明](opensource/DATA_LICENSE.md)。
