# 屏蔽鱼八股

基于 **Xposed API 102**（`io.github.libxposed:api:102.0.0` + `service:102.0.0`）开发的独立哔哩哔哩评论区净化模块，采用 **多维加权打分 + 本地蒸馏 ONNX 语义模型（`hfl/minirbt-h256`）+ 账号特征联合审核** 屏蔽「大肥鱼 / 鱼八股」类 AI 人格评论。

## 核心特性

- **双评论管线全覆盖**：同步 Hook B 站评论区 gRPC/Moss 响应层：
  - **KNTR Compose 管线**：`KReplyMoss`（`KMainListReply`、`KDetailListReply`、`KDialogListReply`、`KFoldListResp`）
  - **原生 `comment3` 管线**：`ReplyMoss`（同步 `execute*` 与异步 `MossResponseHandler`）
- **三模式自由切换**：双引擎协同（推荐）/ 仅多维加权打分 / 仅本地 ONNX AI。
- **轻量本地 AI（主线 `minirbt-h256`）**：6 层 256 维、完整 21128 词表、`QUInt8` 动态量化（解压 **10.15 MB** / ZIP **7.16 MB**），运行于独立 `:ai_engine` 进程，不占宿主内存且超时自动降级。
- **账号昵称 + 等级联合审核**：`AccountRiskScorer` 对正文 AI 概率做正交 log-odds 融合，减少对高赞/真人账号（如「我是大肥鱼」）的误杀。
- **`@ 提及拦截`**：
  - 智能 `@` 拦截（防误杀）：纯 `@` 无正文或被 `@` 用户名命中关键词时屏蔽；
  - 激进模式（可选）：正文含任意 `@` 直接屏蔽（自动忽略楼中楼 `回复 @某人 :` 前缀与邮箱）。
- **评论菜单快捷标记与全站 UID 黑名单**：评论「⋮」菜单新增「标记为AI并屏蔽此用户」，并在独立二级页 `MarkedUsersActivity` 中管理。
- **共享 UID 名单**：默认同步公开 `uids.txt` 并自动屏蔽，可按 UID 本机排除。上报默认关闭；打开后只上报带评论的菜单标记。网络失败不影响本机标记。
- **COUI-Kit 17.0.1 三分栏界面**：**总览 / 规则 / 沙盒**，自动跟随系统深色 / 浅色模式。
- **实时热更新**：通过 LSPosed `RemotePreferences` 实时同步配置，无需重启 B 站。

## 模块结构

- `:core`：纯 Kotlin JVM 规则引擎与树过滤器（`FilterConfig`、`CommentFilterEngine`、`HeuristicScorer`、`AccountRiskScorer`、`PinnedCommentRegistry`、`ReplyTreeFilter`、`WordPieceTokenizer`）及单元测试。
- `:app`：Xposed API 102 模块入口（`XposedEntry`）、双 Moss 与评论菜单 Hook（`BiliCommentHook` / `BiliCommentMenuHook`）、隔离推理进程（`AiInferenceProvider` / `OnnxCommentClassifier`）、配置存储（`PrefsStore`）及 COUI-Kit 设置界面（`MainActivity` / `MarkedUsersActivity`）。
- `ml_trainer`：教师模型训练脚本（`retrain_v4.py`）与主线 `minirbt-h256` 蒸馏量化导出脚本（`train_minirbt_distill.py`）。

## 构建说明

- 应用 ID：`io.github.tomorisuki2333.blockerai`。
- 环境要求：JDK 17、Android SDK 37.1、`minSdk = 31`（Android 12+）、`arm64-v8a`。
- 运行测试与打包 Release：
  ```powershell
  $env:JAVA_HOME = "C:\Program Files\Microsoft\jdk-17.0.20.101-hotspot"
  .\gradlew.bat :core:test :app:testDebugUnitTest :app:assembleRelease
  ```
- Release 签名只读取本机文件，不把密钥库或密码放进仓库：
  1. 将密钥库放到本机路径，例如 `app/release.jks`。
  2. 复制 `keystore.properties.example` 为仓库根目录下的 `keystore.properties`。
  3. 在 `keystore.properties` 中填写 `storeFile`、`storePassword`、`keyAlias`、`keyPassword`。
  4. `keystore.properties` 与 `*.jks` 已被 `.gitignore` 忽略。缺少该文件时，Release 构建会回退到 debug 签名。

## 共享名单

- 公开名单只含 UID。审核队列、昵称和评论不进入公开文件。
- 客户端不携带 GitHub token。上报走维护者在 Debian 服务器上自托管的只写 HTTPS 入口 `https://blocker.kawaiii.moe/api/blockerai/intake`，审核通过后由服务端推送到公开名单。
- 公开名单地址默认指向本仓库的 `shared/uids.txt`（`https://raw.githubusercontent.com/Tomorisuki2333/io.github.tomorisuki2333.blockerai/main/shared/uids.txt`）；上报入口地址默认指向 `https://blocker.kawaiii.moe/api/blockerai/intake`，可在模块设置中修改。上报开关仍默认关闭。
- 本机标记文件仍是 `marked_ai_users.json`。同步只更新共享 UID 缓存，不会覆盖或清空本机标记。

## 支持作用域

- `tv.danmaku.bili`（国内版）
- `com.bilibili.app.in`（Play 国际版）
- `com.bilibili.app.blue`（概念版）
- `tv.danmaku.bilibilihd`（HD 版）
