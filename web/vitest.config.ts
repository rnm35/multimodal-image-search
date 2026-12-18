import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

// Unit tests for the app's logic and components, in a simulated DOM (jsdom).
// Browser tests (e2e/) run in Playwright instead.
export default defineConfig({
  plugins: [react()],
  test: {
    environment: "jsdom",
    include: ["src/**/*.test.{ts,tsx}"],
    restoreMocks: true,
    setupFiles: ["src/test-setup.ts"],
  },
});
