"use client";

import { useState, useRef, useEffect } from "react";
import { ChatArea } from "@/components/chat/ChatArea";
import { ChatInput } from "@/components/chat/ChatInput";
import { SettingsPanel } from "@/components/settings/SettingsPanel";
import { Header } from "@/components/layout/Header";
import type {
  ChatMessage,
  TutoringMode,
  PromptType,
  BaseModelChoice,
  DemoChatResponse,
} from "@/types";
import {
  PROMPT_TYPE_LABELS,
  PROMPT_TYPE_DESCRIPTIONS,
  BASE_MODEL_LABELS,
} from "@/types";
import { cn } from "@/lib/utils";
import { ChevronDown, FileText } from "lucide-react";

export default function DemoPage() {
  const [messagesBase, setMessagesBase] = useState<ChatMessage[]>([]);
  const [messagesCustom, setMessagesCustom] = useState<ChatMessage[]>([]);
  const [isLoadingBase, setIsLoadingBase] = useState(false);
  const [isLoadingCustom, setIsLoadingCustom] = useState(false);

  const [mode, setMode] = useState<TutoringMode>("hint");
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [promptType, setPromptType] = useState<PromptType>("optimized");
  const [baseModelChoice, setBaseModelChoice] = useState<BaseModelChoice>("base");

  const baseEndRef = useRef<HTMLDivElement>(null);
  const customEndRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    baseEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messagesBase]);

  useEffect(() => {
    customEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messagesCustom]);

  const handleSend = async (question: string, attempt?: string) => {
    if (!question.trim()) return;

    const userMessage: ChatMessage = {
      id: crypto.randomUUID(),
      role: "user",
      content: attempt
        ? `**Question:** ${question}\n\n**My attempt:** ${attempt}`
        : question,
      timestamp: Date.now(),
      metadata: { mode },
    };

    setMessagesBase((prev) => [...prev, userMessage]);
    setMessagesCustom((prev) => [...prev, userMessage]);
    setIsLoadingBase(true);
    setIsLoadingCustom(true);

    try {
      const response = await fetch("/api/chat/demo", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question,
          attempt: attempt || undefined,
          mode,
          grade: "6",
          dont_reveal_answer: true,
          prompt_type: promptType,
          base_model: baseModelChoice,
        }),
      });

      if (!response.ok) {
        throw new Error("Failed to get response");
      }

      const data: DemoChatResponse = await response.json();

      const baseMessage: ChatMessage = {
        id: crypto.randomUUID(),
        role: "assistant",
        content: data.base.response,
        timestamp: Date.now(),
        metadata: { refusal: data.base.refusal },
      };
      setMessagesBase((prev) => [...prev, baseMessage]);

      const customMessage: ChatMessage = {
        id: crypto.randomUUID(),
        role: "assistant",
        content: data.custom.response,
        timestamp: Date.now(),
        metadata: { refusal: data.custom.refusal },
      };
      setMessagesCustom((prev) => [...prev, customMessage]);
    } catch (error) {
      const errorMsg: ChatMessage = {
        id: crypto.randomUUID(),
        role: "assistant",
        content:
          "Sorry, I had trouble processing your request. Please try again!",
        timestamp: Date.now(),
        metadata: { refusal: false },
      };
      setMessagesBase((prev) => [...prev, errorMsg]);
      setMessagesCustom((prev) => [
        ...prev,
        { ...errorMsg, id: crypto.randomUUID() },
      ]);
      console.error("Demo chat error:", error);
    } finally {
      setIsLoadingBase(false);
      setIsLoadingCustom(false);
    }
  };

  const handleClear = () => {
    setMessagesBase([]);
    setMessagesCustom([]);
  };

  return (
    <div className="flex h-screen flex-col">
      <Header
        onToggleSettings={() => setSettingsOpen(!settingsOpen)}
        settingsOpen={settingsOpen}
        onClearChat={handleClear}
        messageCount={messagesBase.length + messagesCustom.length}
        isDemo
      />

      <div className="flex flex-1 overflow-hidden">
        <SettingsPanel
          isOpen={settingsOpen}
          mode={mode}
          onModeChange={setMode}
        />

        <main className="flex flex-1 flex-col overflow-hidden">
          {/* Prompt type toggle */}
          <div className="flex items-center gap-3 border-b border-surface-200 bg-white/60 px-4 py-2">
            <FileText className="h-4 w-4 text-surface-400" />
            <span className="text-xs font-medium text-surface-500">System Prompt:</span>
            <div className="flex rounded-lg border border-surface-200 bg-surface-50 p-0.5">
              {(["minimal", "slim", "optimized"] as PromptType[]).map((pt) => (
                <button
                  key={pt}
                  onClick={() => setPromptType(pt)}
                  className={cn(
                    "rounded-md px-3 py-1 text-xs font-medium transition-all",
                    promptType === pt
                      ? "bg-white text-surface-800 shadow-sm"
                      : "text-surface-500 hover:text-surface-700"
                  )}
                  title={PROMPT_TYPE_DESCRIPTIONS[pt]}
                >
                  {PROMPT_TYPE_LABELS[pt]}
                </button>
              ))}
            </div>
            <span className="text-xs text-surface-400">
              {PROMPT_TYPE_DESCRIPTIONS[promptType]}
            </span>
          </div>

          <div className="flex flex-1 overflow-hidden">
            {/* Base model pane */}
            <div className="flex flex-1 flex-col overflow-hidden border-r border-surface-200">
              <div className="flex h-10 items-center gap-2 border-b border-surface-200 bg-surface-50 px-4">
                <span className="h-2 w-2 rounded-full bg-surface-400" />
                <span className="text-sm font-medium text-surface-600">
                  Base Model
                </span>
                <div className="relative">
                  <select
                    value={baseModelChoice}
                    onChange={(e) => setBaseModelChoice(e.target.value as BaseModelChoice)}
                    className="appearance-none rounded-md border border-surface-200 bg-white py-0.5 pl-2 pr-6 text-xs font-medium text-surface-600 shadow-sm transition-colors hover:border-surface-300 focus:border-primary-400 focus:outline-none focus:ring-1 focus:ring-primary-400"
                  >
                    {(Object.keys(BASE_MODEL_LABELS) as BaseModelChoice[]).map((choice) => (
                      <option key={choice} value={choice}>
                        {BASE_MODEL_LABELS[choice]}
                      </option>
                    ))}
                  </select>
                  <ChevronDown className="pointer-events-none absolute right-1 top-1/2 h-3 w-3 -translate-y-1/2 text-surface-400" />
                </div>
              </div>
              <ChatArea
                messages={messagesBase}
                isLoading={isLoadingBase}
                chatEndRef={baseEndRef}
                hideEmptyState
              />
            </div>

            {/* Custom checkpoint pane */}
            <div className="flex flex-1 flex-col overflow-hidden">
              <div className="flex h-10 items-center gap-2 border-b border-surface-200 bg-primary-50 px-4">
                <span className="h-2 w-2 rounded-full bg-primary-500" />
                <span className="text-sm font-medium text-primary-700">
                  Custom Checkpoint
                </span>
                <span className="badge text-xs bg-primary-100 text-primary-600">
                  Fine-tuned
                </span>
              </div>
              <ChatArea
                messages={messagesCustom}
                isLoading={isLoadingCustom}
                chatEndRef={customEndRef}
                hideEmptyState
              />
            </div>
          </div>

          <ChatInput onSend={handleSend} isLoading={isLoadingBase || isLoadingCustom} mode={mode} />
        </main>
      </div>
    </div>
  );
}
