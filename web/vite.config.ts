import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// The build goes into the API's static folder, which FastAPI serves (and the Cloudflare
// Worker caches). In development, API calls go to a local server on port 8000.
export default defineConfig({
  plugins: [react()],
  build: { outDir: "../apps/api/web", emptyOutDir: true },
  server: { proxy: { "/api": "http://127.0.0.1:8000", "/thumbs": "http://127.0.0.1:8000" } },
});
