/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{ts,tsx}'],
  theme: {
    extend: {
      colors: {
        canvas: '#0B0F14',
        panel: {
          DEFAULT: '#111823',
          hover: '#182230',
        },
        edge: '#1E2A3A',
        ink: {
          DEFAULT: '#E6EDF3',
          dim: '#8B98A9',
          faint: '#5A6675',
        },
        accent: {
          DEFAULT: '#22D3EE',
          violet: '#A78BFA',
        },
        ok: '#34D399',
        warn: '#FBBF24',
        danger: '#F87171',
      },
      fontFamily: {
        sans: [
          '-apple-system',
          'Segoe UI',
          'Roboto',
          'Helvetica Neue',
          'Arial',
          'Noto Sans',
          'sans-serif',
        ],
        mono: [
          'ui-monospace',
          'SFMono-Regular',
          'Menlo',
          'Consolas',
          'monospace',
        ],
      },
    },
  },
  plugins: [],
};
