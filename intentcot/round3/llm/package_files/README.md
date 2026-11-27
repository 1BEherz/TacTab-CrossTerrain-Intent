# Round 3 大模型任务包 1：训练与选模候选（Dell，GPU0–2）

## 拷什么

- **拷入**：桌面上的 `r3_llm_pkg1_<日期>.tar` 和同名 `.sha256`，经 orangepi 拷到 Dell 的 `/home/user/redblue_round3_llm_20261031/`。
- **包内内容**：
  - 代码；
  - 训练集和验证集提示（三个条件，xz 压缩）；
  - 5 个库的安装包；
  - 安装和启动脚本；
  - SHA 清单。
- **不在包内**：测试集、基座模型（用 Dell 上 SHA 一致的副本）、torch（用 Dell 已有的 wheelhouse）。

## 运行哪几条命令（都在 `/home/user/redblue_round3_llm_20261031/` 下）

```bash
sha256sum -c r3_llm_pkg1_*.tar.sha256 && tar xf r3_llm_pkg1_*.tar
bash r3_llm_pkg1_*/setup_env.sh                  # 新建 venv，约几分钟，末行 SETUP_ENV_DONE
bash r3_llm_pkg1_*/start.sh selftest selftest_01 # 几分钟
bash r3_llm_pkg1_*/start.sh formal formal_01     # selftest 通过后再跑，约十几小时
```

## 怎么判断成功

- **setup**：末行是 `SETUP_ENV_DONE`。
- **selftest**：`launch/selftest_01.selftest.console.log` 末尾有 `RUN_COMPLETED`。`selftest_01/selftest_report.json` 给出实测速度和预计总耗时。
- **正式运行**：
  - 运行期间看 `formal_01/run_status.json`：`state` 为 RUNNING / STOPPING / COMPLETED / FAILED，并列出运行中、已完成和未开始的任务；
  - 结束时控制台末尾有 `RUN_COMPLETED`，同目录下有 `formal_01.tar` 和 `formal_01.tar.sha256`。

## 出错时

- **开跑前的检查失败**：`run_status.json` 为 `PREFLIGHT_FAILED`，`preflight.json` 列出原因（包文件、模型 SHA、库版本、GPU UUID、GPU 被占用、样本数）。这时没有任何任务启动。
- **某个任务失败**：
  - 不再启动新任务，正在运行的任务继续跑完；
  - 失败任务的 `jobs/<任务>/status.json` 里有错误和完整 traceback，`stderr.log` 保留。
- **拷回什么**：
  - 输出目录打好的 `<输出名>.tar` 和 `.sha256`（不论成功还是失败都会生成）；
  - `launch/` 下的控制台日志。
- **不要做的事**：不要删改输出目录，不要换种子重跑。

## 约束

- 只用 GPU0、GPU1、GPU2，从不使用 GPU3（修订 A2）。
- 只在 `/home/user/redblue_round3_llm_20261031/` 内写文件。
- adapter 和优化器状态留在 Dell，tar 里只带它们的 SHA。
