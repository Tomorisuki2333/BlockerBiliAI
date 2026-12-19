# 只写上报入口

这个目录只保存入口源码，不会在本次工作中部署，也不会创建公开或私有 GitHub 仓库。

## 你需要自己托管的两样东西

1. 公开名单地址：一个可匿名 HTTPS GET 的 `uids.txt`，一行一个 UID。
2. 上报入口地址：把 `worker.js` 部署成只写 HTTPS 函数，例如 Cloudflare Worker。

客户端默认这两项都为空。在模块「共享名单」里填入 HTTPS 地址后才会联网。不要把 GitHub token 写进 Android 工程。

## Worker 配置

- `GITHUB_TOKEN`：只放在 Worker 密钥里，权限限制为写入私有审核仓库。
- `REVIEW_REPO`：`owner/private-review-repo`
- `REVIEW_BRANCH`：默认 `main`

入口只接受 `POST` 的 `report` 和 `withdraw`，不提供列出审核队列的接口。审核完成后，昵称和评论继续留在私有仓库。通过后由维护者把 UID 追加到公开 `uids.txt`。
