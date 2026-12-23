import type { ReactNode } from "react";

interface ToggleSwitchProps {
  checked: boolean;
  onChange: (checked: boolean) => void;
  label: ReactNode;
  ariaLabel: string;
  title?: string;
  accent?: "indigo" | "emerald" | "sky";
}

const TRACK_ON_STYLES: Record<NonNullable<ToggleSwitchProps["accent"]>, string> = {
  indigo: "bg-indigo-600 dark:bg-cyan-500",
  emerald: "bg-emerald-600 dark:bg-emerald-500",
  sky: "bg-sky-600 dark:bg-sky-500",
};

export function ToggleSwitch({
  checked,
  onChange,
  label,
  ariaLabel,
  title,
  accent = "indigo",
}: ToggleSwitchProps) {
  return (
    <div
      className="inline-flex items-center gap-2 text-xs font-medium text-slate-600 dark:text-zinc-300 select-none"
      title={title}
    >
      <button
        type="button"
        role="switch"
        aria-checked={checked}
        aria-label={ariaLabel}
        onClick={() => onChange(!checked)}
        className={`relative inline-flex h-5 w-11 shrink-0 cursor-pointer items-center rounded-full transition-colors duration-200 focus:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500 focus-visible:ring-offset-1 dark:focus-visible:ring-cyan-400 dark:focus-visible:ring-offset-zinc-900 ${
          checked
            ? TRACK_ON_STYLES[accent]
            : "bg-slate-300 dark:bg-zinc-700"
        }`}
      >
        <span
          aria-hidden="true"
          className={`pointer-events-none absolute text-[9px] font-bold tracking-tight transition-opacity duration-150 ${
            checked
              ? "left-1.5 text-white opacity-100"
              : "right-1.5 text-slate-600 dark:text-zinc-300 opacity-100"
          }`}
        >
          {checked ? "ON" : "OFF"}
        </span>
        <span
          aria-hidden="true"
          className={`inline-block h-4 w-4 transform rounded-full bg-white shadow-sm ring-0 transition-transform duration-200 ${
            checked ? "translate-x-6" : "translate-x-0.5"
          }`}
        />
      </button>
      <span
        onClick={() => onChange(!checked)}
        className="inline-flex items-center gap-1 cursor-pointer"
      >
        {label}
      </span>
    </div>
  );
}
