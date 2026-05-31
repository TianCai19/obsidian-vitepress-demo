---
layout: home

hero:
  name: Obsidian Notes Demo
  text: 用 VitePress 发布精选 Obsidian 笔记
  tagline: 一个轻量的 Markdown 内容站 demo，支持本地预览、Vercel 与 GitHub Pages 部署。
  actions:
    - theme: brand
      text: 查看笔记
      link: /notes/
    - theme: alt
      text: On-Policy 示例
      link: /notes/on-policy-llm-training

features:
  - title: 从 Obsidian 精选
    details: 先挑选适合公开展示的技术笔记，保留 Markdown 阅读体验，避免全量同步带来的隐私与附件复杂度。
  - title: 双部署目标
    details: Vercel 使用静态输出目录，GitHub Pages 通过 Actions 发布同一份构建产物。
  - title: 可继续扩展
    details: 后续可以加入 Obsidian 批量同步、附件转换、双链重写和自动目录生成。
---

<script setup>
import { withBase } from 'vitepress'
</script>

## Demo 内容

当前站点包含 3 篇从 Obsidian Vault 中整理出的技术笔记：

- [为什么 On-Policy 是 LLM 训练的关键转折点](/notes/on-policy-llm-training)
- [macOS pip externally-managed-environment 问题](/notes/pip-externally-managed-environment)
- [Vercel 单 HTML 部署 SOP](/notes/vercel-single-html-deploy)

## 目录约定

```text
obsidian-vitepress-demo/
├── docs/
│   ├── index.md
│   ├── notes/
│   └── .vitepress/
├── .github/workflows/deploy.yml
├── package.json
└── vercel.json
```
