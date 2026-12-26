import { defineConfig } from 'vitest/config';
import react from '@vitejs/plugin-react';
import tailwindcss from '@tailwindcss/vite';

export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    port: 5173,
    proxy: {
      '/api': 'http://localhost:8080',
      '/ws': {
        target: 'ws://localhost:8080',
        ws: true,
      },
      '/healthz': 'http://localhost:8080',
    },
  },
  test: {
    globals: true,
    environment: 'jsdom',
    setupFiles: ['./src/test/setup.ts'],
    css: false,
    restoreMocks: true,
    include: ['src/**/*.{test,spec}.{ts,tsx}'],
  },
  build: {
    target: 'es2022',
    sourcemap: false,
    chunkSizeWarningLimit: 750,
    rollupOptions: {
      output: {
        manualChunks(id) {
          const p = id.replace(/\\/g, '/');
          if (!p.includes('node_modules/')) return undefined;
          if (p.includes('/node_modules/three/')) return 'three-vendor';
          if (
            p.includes('/node_modules/framer-motion/') ||
            p.includes('/node_modules/motion-dom/') ||
            p.includes('/node_modules/motion-utils/')
          ) {
            return 'motion-vendor';
          }
          if (
            p.includes('/node_modules/recharts/') ||
            p.includes('/node_modules/d3-') ||
            p.includes('/node_modules/victory-vendor/') ||
            p.includes('/node_modules/react-smooth/') ||
            p.includes('/node_modules/decimal.js-light/')
          ) {
            return 'charts-vendor';
          }
          if (
            p.includes('/node_modules/react/') ||
            p.includes('/node_modules/react-dom/') ||
            p.includes('/node_modules/react-is/') ||
            p.includes('/node_modules/react-router') ||
            p.includes('/node_modules/scheduler/')
          ) {
            return 'react-vendor';
          }
          if (p.includes('/node_modules/lucide-react/')) return 'icons-vendor';
          return undefined;
        },
      },
    },
  },
});
