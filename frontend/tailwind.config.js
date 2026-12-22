/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,jsx,ts,tsx}"],
  theme: {
    extend: {
      fontFamily: {
        sans: ['"IBM Plex Sans"', "system-ui", "-apple-system", "sans-serif"],
        mono: ['"IBM Plex Mono"', "ui-monospace", "SFMono-Regular", "monospace"],
      },
      colors: {
        frame: "#f8f4fa",
        sheet: "#ffffff",
        raised: "#f3edf7",
        active: "#ede2f5",
        line: "#e5dae9",
        rule: "#f1eaf5",
        control: "#cfc0da",
        ink: "#1e1026",
        muted: "#5f4d6b",
        accent: "#6b21a8",
        accentDark: "#581c87",
        crimson: "#be123c",
        crimsonDark: "#9f1239",
        chart2: "#be123c",
        chart3: "#9333ea",
      },
    },
  },
  plugins: [],
};
