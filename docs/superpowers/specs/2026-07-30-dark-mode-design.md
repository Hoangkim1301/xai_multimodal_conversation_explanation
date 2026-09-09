# Dark Mode Design

## Goal

Add a user-controlled light/dark toggle to the existing frontend while reusing AssistantUI's built-in dark theme support and keeping the change minimal.

## Scope

- Add a Light/Dark toggle in the existing sidebar header.
- Persist the selected mode in `localStorage`.
- Preserve the current light appearance for first-time users.
- Apply dark styling to project-owned surfaces and controls that currently use hardcoded light colors.
- Leave AssistantUI runtime and prebuilt chat components unchanged.

## Design

The app will use a class-based Tailwind theme. `App.jsx` will own the small amount of theme state and will add or remove the `dark` class on `document.documentElement`. The stored value will be either `"light"` or `"dark"`; an absent or invalid value resolves to `"light"`.

AssistantUI's imported stylesheet already defines `:root` and `.dark` values for its `--aui-*` variables. The implementation will reuse those values instead of adding a custom theme provider, a new token layer, or another dependency.

Tailwind will be configured with `darkMode: "class"`. Existing project-owned JSX will receive targeted `dark:` utility classes for backgrounds, borders, text, hover states, placeholders, skeletons, and status surfaces where needed. AssistantUI's `<Thread />` and composer components will not be rewritten.

## Toggle

The toggle will be a native button in the sidebar header, next to the existing XAI Agent heading. It will:

- Show a sun/moon indicator and a short text label.
- Use an accessible `aria-label` describing the action, such as `Switch to dark mode` or `Switch to light mode`.
- Update immediately when clicked.
- Persist the new value under one local-storage key.

No system-preference mode or three-way theme selector is included in this change.

## Files

- Modify `frontend/tailwind.config.js` to select class-based dark mode.
- Modify `frontend/src/App.jsx` to manage the theme state, apply the root class, render the toggle, and add dark variants to its own surfaces.
- Modify `frontend/index.html` to avoid forcing a light-only body background.
- Modify project-owned frontend components with targeted `dark:` variants where their hardcoded light colors remain visible.

## Verification

- Run `npm run build` from `frontend/`.
- Open the app and confirm the toggle changes both the sidebar/modal and AssistantUI chat surfaces.
- Reload in dark mode and confirm the selection persists.
- Toggle back to light mode and confirm the original light styling remains usable.
- Check the sidebar and chat layout at desktop and narrow/mobile viewport widths.

## Non-Goals

- No new theme library or dependency.
- No global redesign or palette replacement.
- No refactor of AssistantUI components.
- No backend changes.
- No unrelated cleanup of existing frontend styling.
