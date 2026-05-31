---
title: Vercel 单 HTML 部署 SOP
description: 单 HTML 页面部署到 Vercel production 的配置、验证与常见问题清单。
---

# Vercel 单 HTML 部署 SOP

## 前置条件

- 已安装 Vercel CLI：`npm install -g vercel`
- 已登录：`vercel login`
- 项目目录下有一个 HTML 文件（如 `my-page.html`）

---

## 步骤 1：准备 vercel.json

单 HTML 文件必须配置 rewrite，否则 Vercel 找不到入口返回 404。

```bash
cat > vercel.json << 'EOF'
{
  "rewrites": [
    { "source": "/(.*)", "destination": "/my-page.html" }
  ]
}
EOF
```

> 将 `my-page.html` 替换为你的实际文件名。

---

## 步骤 2：首次部署（关联项目）

```bash
vercel deploy --prod -y --no-wait
```

如果是新项目，Vercel 会自动创建并关联。已有 `.vercel/project.json` 则直接部署。

---

## 步骤 3：关闭 SSO 保护（公开访问）

Vercel 默认对 `.vercel.app` 域名开启登录保护，需手动关闭。

```bash
# 获取 token
TOKEN=$(python3 -c "import json; print(json.load(open('$HOME/Library/Application Support/com.vercel.cli/auth.json')).get('token',''))")

# 获取 teamId（从 .vercel/project.json 中查看）
TEAM_ID=$(python3 -c "import json; print(json.load(open('.vercel/project.json')).get('orgId',''))")

# 获取 project name
PROJECT=$(python3 -c "import json; print(json.load(open('.vercel/project.json')).get('projectName',''))")

# 关闭 SSO
curl -s -X PATCH "https://api.vercel.com/v9/projects/$PROJECT?teamId=$TEAM_ID" \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"ssoProtection": null}'
```

> 或者绑定自定义域名，自定义域名自动豁免 SSO，无需此步骤。

---

## 步骤 4：重新部署（使 SSO 关闭生效）

```bash
vercel deploy --prod -y --no-wait
```

---

## 步骤 5：验证部署

```bash
# 查看部署状态
vercel inspect <deployment-url>

# Playwright 页面检查
# 使用 Playwright 或浏览器打开部署地址进行页面检查
```

检查要点：
- 页面标题是否正确
- 是否公开可访问（非 Login 页面）
- 是否 404
- 有无 JS 错误

---

## 快速检查清单

- [ ] `vercel.json` 存在且 destination 指向正确的 HTML 文件
- [ ] `vercel deploy --prod` 成功
- [ ] SSO 保护已关闭（或已绑自定义域名）
- [ ] 重新部署使设置生效
- [ ] Playwright 验证页面正常、公开、无报错

---

## 常见问题

| 现象 | 原因 | 解决 |
|------|------|------|
| 404 | 没有 `vercel.json` 或 destination 错误 | 创建/修正 `vercel.json` |
| Login – Vercel | SSO 保护开启 | 关闭 SSO 或绑自定义域名 |
| 关闭 SSO 后仍要登录 | 需要重新部署 | 再次 `vercel deploy --prod` |
