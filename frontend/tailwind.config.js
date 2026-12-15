import typography from "@tailwindcss/typography";

// Neutral roles are CSS variables (src/index.css) so a component names the role once and the
// light/dark value switches with the `.dark` class. Accent colors (red/amber/blue...) stay literal.
const role = (name) => `rgb(var(--${name}) / <alpha-value>)`;

/** @type {import('tailwindcss').Config} */
export default {
  darkMode: "class",
  content: ["./index.html", "./src/**/*.{js,jsx}"],
  theme: {
    extend: {
      colors: {
        // text
        strong: role("strong"),
        body: role("body"),
        soft: role("soft"),
        muted: role("muted"),
        faint: role("faint"),
        // backgrounds
        surface: role("surface"),
        page: role("page"),
        canvas: role("canvas"),
        sunken: role("sunken"),
        subtle: role("subtle"),
        track: role("track"),
        // borders
        line: role("line"),
        "line-soft": role("line-soft"),
        "line-strong": role("line-strong"),
      },
    },
  },
  plugins: [typography],
};
