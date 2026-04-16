"use client";

import { Lightbulb, CheckCircle, BookOpen } from "lucide-react";
import { cn } from "@/lib/utils";
import type { TutoringMode } from "@/types";
import {
  TUTORING_MODE_LABELS,
  TUTORING_MODE_DESCRIPTIONS,
} from "@/types";

interface SettingsPanelProps {
  isOpen: boolean;
  mode: TutoringMode;
  onModeChange: (mode: TutoringMode) => void;
}

const MODE_ICONS: Record<TutoringMode, typeof Lightbulb> = {
  hint: Lightbulb,
  check_step: CheckCircle,
  explain: BookOpen,
};

export function SettingsPanel({
  isOpen,
  mode,
  onModeChange,
}: SettingsPanelProps) {
  if (!isOpen) return null;

  return (
    <aside className="w-72 shrink-0 border-r border-surface-200 bg-white/50 backdrop-blur-sm overflow-y-auto">
      <div className="p-4 space-y-6">
        {/* Mode Selection */}
        <section>
          <h2 className="flex items-center gap-2 text-sm font-semibold text-surface-700 mb-3">
            <span className="flex h-5 w-5 items-center justify-center rounded bg-primary-100 text-primary-600">
              <Lightbulb className="h-3 w-3" />
            </span>
            Tutoring Mode
          </h2>
          <div className="space-y-2">
            {(Object.keys(TUTORING_MODE_LABELS) as TutoringMode[]).map((m) => {
              const Icon = MODE_ICONS[m];
              const isSelected = mode === m;
              return (
                <button
                  key={m}
                  onClick={() => onModeChange(m)}
                  className={cn(
                    "w-full rounded-lg border p-3 text-left transition-all duration-200",
                    isSelected
                      ? "border-primary-500 bg-primary-50 shadow-sm"
                      : "border-surface-200 bg-white hover:border-surface-300 hover:bg-surface-50"
                  )}
                >
                  <div className="flex items-center gap-2">
                    <Icon
                      className={cn(
                        "h-4 w-4",
                        isSelected ? "text-primary-600" : "text-surface-400"
                      )}
                    />
                    <span
                      className={cn(
                        "font-medium",
                        isSelected ? "text-primary-700" : "text-surface-700"
                      )}
                    >
                      {TUTORING_MODE_LABELS[m]}
                    </span>
                  </div>
                  <p className="mt-1 text-xs text-surface-500 ml-6">
                    {TUTORING_MODE_DESCRIPTIONS[m]}
                  </p>
                </button>
              );
            })}
          </div>
        </section>


      </div>
    </aside>
  );
}

