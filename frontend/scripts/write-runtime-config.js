// Generates dist/config.js at build time.
//
// public/config.js ships localhost defaults for local development and is what
// a static host would otherwise publish verbatim, which pins the browser to
// http://localhost:8001. The Docker image replaces this file at container
// startup; a static host has no such step, so we do it here from the build env.
import { writeFileSync, existsSync } from 'node:fs'
import { resolve } from 'node:path'

const apiUrl = process.env.VITE_API_URL || ''
const wsUrl = process.env.VITE_WS_URL || apiUrl.replace(/^http/, 'ws').replace(/\/api\/v1\/?$/, '')
const widgetUrl = process.env.VITE_WIDGET_URL || apiUrl.replace(/\/api\/v1\/?$/, '')

if (!apiUrl) {
  console.warn('[runtime-config] VITE_API_URL is not set; keeping the bundled config.js')
  process.exit(0)
}

const outPath = resolve(process.cwd(), 'dist/config.js')

if (!existsSync(resolve(process.cwd(), 'dist'))) {
  console.error('[runtime-config] dist/ not found — run the build before this script')
  process.exit(1)
}

const contents = `// Generated at build time from the deployment environment.
self.APP_CONFIG = {
  API_URL: ${JSON.stringify(apiUrl)},
  WS_URL: ${JSON.stringify(wsUrl)},
  WIDGET_URL: ${JSON.stringify(widgetUrl)},

  FIREBASE_API_KEY: "",
  FIREBASE_AUTH_DOMAIN: "",
  FIREBASE_PROJECT_ID: "",
  FIREBASE_MESSAGING_SENDER_ID: "",
  FIREBASE_APP_ID: "",
  FIREBASE_STORAGE_BUCKET: "",
  FIREBASE_MEASUREMENT_ID: "",
  FIREBASE_VAPID_KEY: "",

  RAZORPAY_KEY_ID: "",
  GTM_ID: "",
  GOOGLE_FONTS_API_KEY: "",

  NODE_ENV: "production",
  HOST: "0.0.0.0"
};
`

writeFileSync(outPath, contents)
console.log(`[runtime-config] wrote ${outPath} with API_URL=${apiUrl}`)
