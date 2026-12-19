# 屏蔽鱼八股

<p align="center">
<b>基于 libxposed API 102 的独立哔哩哔哩评论区净化模块</b><br/>
多维加权打分 · 本地蒸馏 ONNX 语义模型 · 账号特征联合审核 · 共享 UID 名单
</p>

<p align="center">
<img src="https://img.shields.io/badge/Android-12%2B%20(API%2031%2B)-3DDC84?logo=android&logoColor=white" alt="Android 12+ (API 31+)"/>
<img src="https://img.shields.io/badge/libxposed-API%20102-007AFF" alt="libxposed API 102"/>
<img src="https://img.shields.io/badge/Kotlin-2.4.20-7F52FF?logo=kotlin&logoColor=white" alt="Kotlin 2.4.20"/>
<img src="https://img.shields.io/badge/UI-COUI--Kit%2017.0.1-007AFF" alt="COUI-Kit 17.0.1"/>
<img src="https://img.shields.io/badge/AI-ONNX%20Runtime%201.20.0-FF6F00" alt="ONNX Runtime 1.20.0"/>
<img src="https://img.shields.io/badge/ABI-arm64--v8a-555555" alt="arm64-v8a"/>
<img src="https://img.shields.io/badge/License-Apache%202.0-blue" alt="Apache License 2.0"/>
</p>

**屏蔽鱼八股** 是一款基于 **Xposed API 102**（`io.github.libxposed:api:102.0.0` + `service:102.0.0`）开发的独立哔哩哔哩评论区净化模块，采用 **多维加权打分 + 本地蒸馏 ONNX 语义模型（`hfl/minirbt-h256`）+ 账号特征联合审核**，在 B 站评论区 gRPC/Moss 响应层同步过滤「大肥鱼 / 鱼八股」类 AI 人格评论。所有推理均在设备本地完成，模块界面采用 COUI-Kit 原生风格，配置通过 LSPosed `RemotePreferences` 实时热更新。

## 为什么要做这个项目

你是否也被 B 站的鱼灾困扰已久，却束手无策？即使 B 站官方下场整治，源源不断的新账号却还是不断出现。

> “你说的我都认”
>
> “大白饭”

这些评论初看新鲜，结果看久了发现，竟然全是统一模板养出来的“公式鱼🐟”！！不仅模板统一，回复统一，还污染评论区，一个视频有时候三分之一都是这种一模一样的垃圾评论😂。

从来不反感养鱼，但反感这种样式统一、毫无新意、主人管生不管养的公式鱼。哪怕好好调调角色卡，也不会出现如此模板化的 AI。

针对目前没有针对手机端开发的 AI 评论过滤，并且单纯通过表达式和规则来过滤效果不佳的问题，本项目专门针对“公式化肥鱼”训练了一个可以在手机上本地计算，并以毫秒级速度（平均判断速度 5-6ms，几乎无感）进行判断拦截的小型 AI 模型。模型占用仅 10MB，即便加上运行库，本应用的体积也仅仅 20MB，且功耗极低。

再搭配内置规则过滤加云端预置黑名单，实际交由 AI 审核的数量还会减少，将进一步降低多余功耗。

## 核心特性

* **双评论管线全覆盖**

  * 同步 Hook B 站评论区 gRPC/Moss 响应层：

    * **KNTR Compose 管线**：`KReplyMoss`（`KMainListReply`、`KDetailListReply`、`KDialogListReply`、`KFoldListResp`）

    * **原生 `comment3` 管线**：`ReplyMoss`（同步 `execute*` 与异步 `MossResponseHandler`）

* **三模式自由切换**

  * **双引擎协同（推荐）**：多维加权打分先秒判高置信度鱼八股与明显真人，再把灰区评论批量交给本地 ONNX AI 精判。

  * **仅多维加权打分**：纯本地多维特征共现打分，零 AI 内存占用。

  * **仅本地 ONNX AI**：跳过规则打分门槛，直接由内置蒸馏语义模型逐批评估。

* **轻量本地 AI（主线 `minirbt-h256`）**

  * 6 层 256 维、完整 21128 词表、`QUInt8` 动态量化（解压 **10.15 MB** / ZIP **7.16 MB**）。

  * 运行于独立 `:ai_engine` 进程，不占宿主内存且超时自动降级。

* **账号昵称 + 等级联合审核**

  * `AccountRiskScorer` 对正文 AI 概率做正交 log-odds 融合，减少对高赞 / 真人账号（如「我是大肥鱼」）的误杀。

* **`@` 提及拦截**

  * **智能 `@` 拦截（防误杀）**：纯 `@` 无正文或被 `@` 用户名命中关键词时屏蔽。

  * **激进模式（可选）**：正文含任意 `@` 直接屏蔽，自动忽略楼中楼 `回复 @某人 :` 前缀与邮箱。

* **评论菜单快捷标记与全站 UID 黑名单**

  * 评论「⋮」菜单新增「标记为AI并屏蔽此用户」，并在独立二级页 `MarkedUsersActivity` 中管理。

* **共享 UID 名单**

  * 默认同步公开 `uids.txt` 并自动屏蔽，可按 UID 本机排除。

  * 上报默认关闭；打开后只上报带评论的菜单标记。网络失败不影响本机标记。

* **COUI-Kit 17.0.1 三分栏界面与实时热更新**

  * **总览 / 规则 / 沙盒** 三分栏，自动跟随系统深色 / 浅色模式。

  * 通过 LSPosed `RemotePreferences` 实时同步配置，无需重启 B 站。

## 环境要求

| 项目 | 要求 |
| --- | --- |
| 系统版本 | Android 12 及以上（`minSdk = 31`） |
| 框架要求 | 支持 **libxposed API 102**（`minApiVersion=102`）的现代 Xposed 框架，如 LSPosed |
| 设备架构 | `arm64-v8a` |
| 应用 ID | `io.github.tomorisuki2333.blockerai` |

> [!NOTE]
> **国产 ROM 用户请注意**：在 HyperOS / MIUI、ColorOS、OriginOS 等国产 ROM 上，安装后请先**打开一次模块应用**，并在系统设置中允许本模块的「**自启动 / 关联启动**」，避免系统拦截 B 站跨进程拉起 `:ai_engine` 进程，导致本地 AI 推理失效（此时规则与 UID 名单拦截仍会正常工作）。

## 支持作用域

在 Xposed 管理器中启用「屏蔽鱼八股」，并勾选你所使用的哔哩哔哩客户端：

| 包名 | 客户端 |
| --- | --- |
| `tv.danmaku.bili` | 国内版 |
| `com.bilibili.app.in` | Play 国际版 |
| `com.bilibili.app.blue` | 概念版 |
| `tv.danmaku.bilibilihd` | HD 版 |

## 模块结构

| 模块 | 说明 |
| --- | --- |
| `:core` | 纯 Kotlin JVM 规则引擎与树过滤器（`FilterConfig`、`CommentFilterEngine`、`HeuristicScorer`、`AccountRiskScorer`、`PinnedCommentRegistry`、`ReplyTreeFilter`、`WordPieceTokenizer`）及单元测试。 |
| `:app` | Xposed API 102 模块入口（`XposedEntry`）、双 Moss 与评论菜单 Hook（`BiliCommentHook` / `BiliCommentMenuHook`）、隔离推理进程（`AiInferenceProvider` / `OnnxCommentClassifier`）、配置存储（`PrefsStore`）及 COUI-Kit 设置界面（`MainActivity` / `MarkedUsersActivity`）。 |
| `ml_trainer` | 教师模型训练脚本（`retrain_v4.py`）与主线 `minirbt-h256` 蒸馏量化导出脚本（`train_minirbt_distill.py`）。 |

## 共享名单

* 公开名单为仓库中的 [`shared/uids.txt`](shared/uids.txt)，**只含 UID**（每行一个纯数字）。审核队列、昵称和评论不进入公开文件。

* 客户端不携带 GitHub token。上报走维护者在 Debian 服务器上自托管的只写 HTTPS 入口 `https://blocker.kawaiii.moe/api/blockerai/intake`，审核通过后由服务端推送到公开名单。

* 公开名单地址使用代码默认值，指向本仓库的 `shared/uids.txt`。上报入口地址也只放在代码默认值 `CloudSettings.DEFAULT_INTAKE_URL` 里，默认指向 `https://blocker.kawaiii.moe/api/blockerai/intake`。上报开关仍默认关闭。首页不再提供这两项填写框。

* 本机标记文件仍是 `marked_ai_users.json`。同步只更新共享 UID 缓存，不会覆盖或清空本机标记。

## 从源码构建

项目内置 Gradle Wrapper，仓库中不包含任何签名密钥。

* 环境要求：JDK 17、Android SDK 37.1、`minSdk = 31`（Android 12+）、`arm64-v8a`。

### Windows（PowerShell）

```powershell
$env:JAVA_HOME = "C:\Program Files\Microsoft\jdk-17.0.20.101-hotspot"
.\gradlew.bat :core:test :app:testDebugUnitTest :app:assembleRelease
```

### 正式版签名

Release 签名只读取本机文件，不把密钥库或密码放进仓库：

1. 将密钥库放到本机路径，例如 `app/release.jks`。

2. 复制 `keystore.properties.example` 为仓库根目录下的 `keystore.properties`。

3. 在 `keystore.properties` 中填写 `storeFile`、`storePassword`、`keyAlias`、`keyPassword`。

4. `keystore.properties` 与 `*.jks` 已被 `.gitignore` 忽略。缺少该文件时，Release 构建会回退到 debug 签名。

## 权限说明

* `INTERNET`：仅用于同步公开共享 UID 名单，以及在用户主动开启上报后提交带评论的菜单标记。

## 致谢与许可

* [libxposed/api](https://github.com/libxposed/api) & [libxposed/service](https://github.com/libxposed/service) — 现代 Xposed API 102 基础设施

* [COUI-Kit](https://github.com/ItosEO/COUI-Kit) — 原生 ColorOS 风格 Compose 组件库

* [ONNX Runtime](https://onnxruntime.ai/) — 本地模型推理

* [hfl/minirbt-h256](https://huggingface.co/hfl/minirbt-h256)（Apache License 2.0）— 内置本地 ONNX 评论分类模型的基座模型

* [BAAI/bge-small-zh-v1.5](https://huggingface.co/BAAI/bge-small-zh-v1.5)（MIT License）— 蒸馏所用教师模型的基座模型，详见 [NOTICE](NOTICE)

本项目基于 [Apache License 2.0](LICENSE) 开源。
