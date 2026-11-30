import type { Config } from "tailwindcss";
export default {
  content: ["./app/**/*.{ts,tsx}", "./components/**/*.{ts,tsx}"],
  theme: {
    extend: {
      fontFamily: { sans: ["var(--font-sans)", "system-ui", "sans-serif"], serif: ["var(--font-serif)", "Georgia", "serif"],
        mono: ["var(--font-mono)", "ui-monospace", "monospace"] },
      colors: {
        ink: "#1f2a30", muted: "#66737d", line: "#e4e8eb", paper: "#fbfbf9",
        rec: { DEFAULT: "#2f5e9e", soft: "#eaf1fa" }, prop: { DEFAULT: "#b4562b", soft: "#fcf1e8" },
        ver: { DEFAULT: "#00796b", soft: "#e5f1ef" }, mt: { DEFAULT: "#6a4c93", soft: "#f2edf8" },
        bad: { DEFAULT: "#b03a2e", soft: "#fbe9e7" },
      },
    },
  },
  plugins: [],
} satisfies Config;
