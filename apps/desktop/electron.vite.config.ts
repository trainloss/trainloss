import { fileURLToPath } from 'node:url';
import react from '@vitejs/plugin-react';
import { defineConfig } from 'electron-vite';

const fromHere = (path: string) => fileURLToPath(new URL(path, import.meta.url));

export default defineConfig({
  main: {
    resolve: {
      alias: { '@shared': fromHere('./src/shared') },
    },
  },
  preload: {
    resolve: {
      alias: { '@shared': fromHere('./src/shared') },
    },
  },
  renderer: {
    resolve: {
      alias: {
        '@renderer': fromHere('./src/renderer/src'),
        '@shared': fromHere('./src/shared'),
      },
    },
    plugins: [react()],
    build: { minify: true },
  },
});
