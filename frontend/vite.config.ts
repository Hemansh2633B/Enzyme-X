import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// The dashboard talks to the Enzyme-X API through relative /api URLs.
// In dev, Vite proxies them to the local backend so the browser stays
// same-origin (works both locally and behind the Arena preview proxy).
export default defineConfig({
  plugins: [react()],
  build: {
    rollupOptions: {
      output: {
        // Stable vendor chunk: cached across app deploys. The cytoscape
        // graph view is React.lazy() so it splits separately on demand.
        manualChunks: { "react-vendor": ["react", "react-dom"] },
      },
    },
  },
  server: {
    host: "0.0.0.0",
    port: 5173,
    allowedHosts: true,
    proxy: {
      "/api": {
        target: "http://127.0.0.1:8000",
        changeOrigin: true,
      },
    },
  },
  preview: {
    host: "0.0.0.0",
    port: 4173,
    allowedHosts: true,
  },
});
