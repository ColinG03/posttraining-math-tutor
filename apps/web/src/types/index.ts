// =============================================================================
// Tutoring Mode
// =============================================================================

export type TutoringMode = "hint" | "check_step" | "explain";

export const TUTORING_MODE_LABELS: Record<TutoringMode, string> = {
  hint: "Hint",
  check_step: "Check Step",
  explain: "Explain",
};

export const TUTORING_MODE_DESCRIPTIONS: Record<TutoringMode, string> = {
  hint: "Get guiding questions to discover the answer yourself",
  check_step: "Have your work checked and get feedback",
  explain: "Get the concept explained without the direct answer",
};

// =============================================================================
// Grade Level
// =============================================================================

export type GradeLevel =
  | "K"
  | "1"
  | "2"
  | "3"
  | "4"
  | "5"
  | "6"
  | "7"
  | "8"
  | "9"
  | "10"
  | "11"
  | "12";

export const GRADE_LEVELS: GradeLevel[] = [
  "K",
  "1",
  "2",
  "3",
  "4",
  "5",
  "6",
  "7",
  "8",
  "9",
  "10",
  "11",
  "12",
];

// =============================================================================
// Chat Types
// =============================================================================

export type MessageRole = "user" | "assistant" | "system";

export interface ChatMessage {
  id: string;
  role: MessageRole;
  content: string;
  timestamp: number;
  metadata?: {
    mode?: TutoringMode;
    grade?: GradeLevel;
    refusal?: boolean;
  };
}

// =============================================================================
// Prompt Type (demo mode)
// =============================================================================

export type PromptType = "minimal" | "slim" | "optimized";

export const PROMPT_TYPE_LABELS: Record<PromptType, string> = {
  minimal: "Minimal",
  slim: "Slim",
  optimized: "Optimized",
};

export const PROMPT_TYPE_DESCRIPTIONS: Record<PromptType, string> = {
  minimal: "",
  slim: "Short Socratic prompt — concise and direct",
  optimized: "Detailed prompt with explicit tutoring rules",
};

// =============================================================================
// Base Model Choice (demo mode — which model to compare against)
// =============================================================================

export type BaseModelChoice = "base" | "large";

export const BASE_MODEL_LABELS: Record<BaseModelChoice, string> = {
  base: "Qwen3 4B (untrained)",
  large: "Qwen3 235B",
};

// =============================================================================
// API Types
// =============================================================================

export interface ChatRequest {
  question: string;
  attempt?: string;
  mode: TutoringMode;
  grade: GradeLevel;
  dont_reveal_answer: boolean;
  topic_tags?: string[];
}

export interface DemoChatRequest extends ChatRequest {
  prompt_type: PromptType;
  base_model: BaseModelChoice;
}

export interface ChatResponse {
  response: string;
  refusal: boolean;
  citations?: string[];
  debug?: {
    selected_policy: string;
  };
}

export interface DemoChatResponse {
  base: ChatResponse;
  custom: ChatResponse;
}

