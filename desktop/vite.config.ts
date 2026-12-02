import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Tauri expects a fixed dev port and its own messages left on screen.
// VITE_POLL=1 watches files by polling instead of inotify, for machines that hit the
// per-user inotify limit (EMFILE: too many open files, watch ...).
export default defineConfig({
  plugins: [react()],
  clearScreen: false,
  server: {
    port: 1420,
    strictPort: true,
    watch: {
      ignored: ["**/src-tauri/**"],
      usePolling: process.env.VITE_POLL === "1",
      interval: 300,
    },
  },
});
