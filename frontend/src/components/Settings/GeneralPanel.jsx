import { Switch } from "../ui/switch";
import SettingRow from "./SettingRow";

const THEMES = [
  { value: "light", label: "Light" },
  { value: "dark", label: "Dark" },
];

/** "General" tab: preferences kept in this browser. */
export default function GeneralPanel({
  theme,
  onThemeChange,
  thinking, // null when the current model has no thinking toggle
  onOpenScenarioGen, // null unless the plugin is on and a model is connected
}) {
  return (
    <div className="divide-y divide-border">
      <SettingRow label="Appearance" description="Saved in this browser.">
        <div role="group" aria-label="Appearance" className="flex rounded-lg bg-muted p-0.5">
          {THEMES.map((item) => (
            <button
              key={item.value}
              type="button"
              aria-pressed={theme === item.value}
              onClick={() => onThemeChange(item.value)}
              className="rounded-md px-3 py-1 text-xs font-medium text-muted-foreground aria-pressed:bg-card aria-pressed:text-foreground aria-pressed:shadow-xs"
            >
              {item.label}
            </button>
          ))}
        </div>
      </SettingRow>
      {thinking && (
        <SettingRow label="Thinking mode" description="Let the model reason before it answers.">
          <Switch
            aria-label="Thinking mode"
            checked={thinking.enabled}
            onCheckedChange={thinking.onChange}
          />
        </SettingRow>
      )}
      {onOpenScenarioGen && (
        <SettingRow label="Scenario generator" description="Create test scenarios for a model.">
          <button
            type="button"
            onClick={onOpenScenarioGen}
            className="rounded-lg border border-border px-3 py-1.5 text-xs font-medium text-foreground hover:bg-muted"
          >
            Open
          </button>
        </SettingRow>
      )}
    </div>
  );
}
