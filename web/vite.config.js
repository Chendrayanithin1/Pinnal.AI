import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// The app talks only to the local Pinnal API (python -m uvicorn pinnal.api.app:app --port 8000).
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    strictPort: true,
    proxy: {
      "/api": "http://127.0.0.1:8000",
      "/assets": "http://127.0.0.1:8000",
    },
  },
});
