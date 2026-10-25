import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// In development the Vite server proxies /api to the FastAPI backend, so the app and
// the API share one origin. Override the target with TABJEPA_API=http://host:port.
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      "/api": { target: process.env.TABJEPA_API ?? "http://127.0.0.1:8000", changeOrigin: true },
    },
  },
});
