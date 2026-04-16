"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { Settings, Trash2, Calculator, Columns2 } from "lucide-react";
import { cn } from "@/lib/utils";

interface HeaderProps {
  onToggleSettings: () => void;
  settingsOpen: boolean;
  onClearChat: () => void;
  messageCount: number;
  isDemo?: boolean;
}

export function Header({
  onToggleSettings,
  settingsOpen,
  onClearChat,
  messageCount,
  isDemo,
}: HeaderProps) {
  const pathname = usePathname();

  return (
    <header className="flex items-center justify-between border-b border-surface-200 bg-white/80 px-4 py-3 backdrop-blur-sm">
      {/* Logo and title */}
      <div className="flex items-center gap-3">
        <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-gradient-to-br from-primary-500 to-primary-600 text-white shadow-md">
          <Calculator className="h-5 w-5" />
        </div>
        <div>
          <h1 className="font-display text-xl font-semibold text-surface-900">
            Math Tutor
            {isDemo && (
              <span className="ml-2 text-sm font-normal text-primary-500">
                Demo
              </span>
            )}
          </h1>
        </div>
      </div>

      {/* Actions */}
      <div className="flex items-center gap-2">
        {/* Mode toggle */}
        <Link
          href={pathname === "/demo" ? "/" : "/demo"}
          className="btn-ghost flex items-center gap-2 text-surface-500 hover:text-surface-700"
          title={pathname === "/demo" ? "Single chat" : "Demo comparison"}
        >
          <Columns2 className="h-4 w-4" />
          <span className="hidden sm:inline text-sm">
            {pathname === "/demo" ? "Single" : "Demo"}
          </span>
        </Link>

        {/* Clear chat button */}
        {messageCount > 0 && (
          <button
            onClick={onClearChat}
            className="btn-ghost flex items-center gap-2 text-surface-500 hover:text-surface-700"
            title="Clear chat"
          >
            <Trash2 className="h-4 w-4" />
            <span className="hidden sm:inline text-sm">Clear</span>
          </button>
        )}

        {/* Settings toggle (hidden in demo mode) */}
        {!isDemo && (
          <button
            onClick={onToggleSettings}
            className={cn(
              "btn-ghost flex items-center gap-2",
              settingsOpen
                ? "text-primary-600 bg-primary-50"
                : "text-surface-500 hover:text-surface-700"
            )}
            title="Toggle settings"
          >
            <Settings className="h-4 w-4" />
            <span className="hidden sm:inline text-sm">Settings</span>
          </button>
        )}
      </div>
    </header>
  );
}

