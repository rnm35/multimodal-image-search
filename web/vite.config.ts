import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// The build goes into the API's static folder, which FastAPI serves (and the Cloudflare
// Worker caches). In development, API calls go to a local server on port 8000.
// The API's Content-Security-Policy for the page (apps/api/main.py page_csp, with thumbnails
// on the same host). The browser tests are served with it, so code it would block fails
// there; tests/test_api.py checks the two stay the same.
const CSP =
  "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' blob: data:; " +
  "connect-src 'self'; font-src 'self'; object-src 'none'; base-uri 'none'; " +
  "form-action 'self'; frame-ancestors 'none'";

export default defineConfig({
  plugins: [react()],
  build: { outDir: "../apps/api/web", emptyOutDir: true },
  server: { proxy: { "/api": "http://127.0.0.1:8000", "/thumbs": "http://127.0.0.1:8000" } },
  preview: { headers: { "content-security-policy": CSP } },
});
