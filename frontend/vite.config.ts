import { defineConfig, loadEnv } from 'vite';
import react from '@vitejs/plugin-react';
import tailwindcss from '@tailwindcss/vite';

export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, '.', 'VITE_');
  return {
    base: env.VITE_BASE || '/',
    plugins: [react(), tailwindcss()],
    worker: {
      format: 'es',
    },
    server: {
      proxy: {
        '/api': 'http://127.0.0.1:8000',
      },
    },
  };
});
