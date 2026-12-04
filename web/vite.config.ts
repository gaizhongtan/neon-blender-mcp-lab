import { defineConfig, loadEnv } from 'vite';
import react from '@vitejs/plugin-react';

export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, '.', '');
  // Dev-only proxy target (runs strictly in Node during `vite dev`, never bundled into `web/dist/`).
  const devBackendTarget = env.VITE_DEV_BACKEND_URL || 'http://127.0.0.1:8765';

  return {
    base: '/',
    plugins: [react()],
    server: {
      host: '127.0.0.1',
      port: 5173,
      proxy: {
        '/api': {
          target: devBackendTarget,
          changeOrigin: true,
        },
        '/artifacts': {
          target: devBackendTarget,
          changeOrigin: true,
        },
        '/mcp': {
          target: devBackendTarget,
          changeOrigin: true,
        },
        '/ws': {
          target: devBackendTarget,
          changeOrigin: true,
          ws: true,
        },
      },
    },
    preview: {
      host: '127.0.0.1',
      port: 4173,
    },
    build: {
      outDir: 'dist',
      emptyOutDir: true,
      sourcemap: false,
      minify: 'esbuild',
      target: 'es2022',
      chunkSizeWarningLimit: 900,
      rollupOptions: {
        output: {
          manualChunks: {
            react: ['react', 'react-dom'],
            three: ['three'],
          },
        },
      },
    },
  };
});
