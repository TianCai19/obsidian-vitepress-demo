# Notes

<script setup>
import { withBase } from 'vitepress'
</script>

这里收录从 Obsidian Vault 中精选整理的 demo 笔记。首版只放入少量适合公开展示的 Markdown 内容，后续可以继续扩展为自动同步流程。

<div class="note-grid">
  <a class="note-card" :href="withBase('/notes/on-policy-llm-training')">
    <span class="note-tag">LLM / RL</span>
    <strong>为什么 On-Policy 是 LLM 训练的关键转折点</strong>
    <p>从 SFT 到 RL、PPO、GRPO 与可验证奖励，建立 LLM on-policy 训练的技术地图。</p>
  </a>
  <a class="note-card" :href="withBase('/notes/pip-externally-managed-environment')">
    <span class="note-tag">Python / macOS</span>
    <strong>macOS pip externally-managed-environment 问题</strong>
    <p>记录 macOS 系统 Python 触发 externally-managed-environment 的原因与处理方式。</p>
  </a>
  <a class="note-card" :href="withBase('/notes/vercel-single-html-deploy')">
    <span class="note-tag">Vercel / Deploy</span>
    <strong>Vercel 单 HTML 部署 SOP</strong>
    <p>单 HTML 页面部署到 Vercel production 的配置、验证与常见问题清单。</p>
  </a>
</div>
