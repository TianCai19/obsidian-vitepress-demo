import { defineConfig } from 'vitepress'

const isGitHubPages = process.env.DEPLOY_TARGET === 'github-pages'
const repository = process.env.GITHUB_REPOSITORY?.split('/')[1]
const base = isGitHubPages && repository ? `/${repository}/` : '/'

export default defineConfig({
  title: 'Obsidian Notes Demo',
  description: 'A VitePress demo site built from selected Obsidian notes.',
  base,
  cleanUrls: true,
  lastUpdated: true,
  head: [
    ['link', { rel: 'icon', type: 'image/svg+xml', href: `${base}logo.svg` }]
  ],
  themeConfig: {
    logo: '/logo.svg',
    nav: [
      { text: 'Home', link: '/' },
      { text: 'Notes', link: '/notes/' }
    ],
    sidebar: {
      '/notes/': [
        {
          text: 'Demo Notes',
          items: [
            { text: 'On-Policy LLM Training', link: '/notes/on-policy-llm-training' },
            { text: 'pip externally-managed-environment', link: '/notes/pip-externally-managed-environment' },
            { text: 'Vercel Single HTML Deploy', link: '/notes/vercel-single-html-deploy' }
          ]
        }
      ]
    },
    search: {
      provider: 'local'
    },
    outline: {
      level: [2, 3]
    },
    footer: {
      message: 'Built with VitePress from selected Obsidian notes.'
    }
  }
})
