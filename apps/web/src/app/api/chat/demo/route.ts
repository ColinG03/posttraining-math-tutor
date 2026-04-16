import { NextRequest, NextResponse } from "next/server";
import type { ChatRequest, DemoChatResponse } from "@/types";

const API_URL = process.env.API_URL || "http://localhost:8000";

export async function POST(request: NextRequest) {
  try {
    const body: ChatRequest = await request.json();

    const response = await fetch(`${API_URL}/chat/demo`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify(body),
    });

    if (!response.ok) {
      const errorText = await response.text();
      console.error("Backend error:", errorText);
      return NextResponse.json(
        { error: "Failed to get response from tutor" },
        { status: response.status }
      );
    }

    const data: DemoChatResponse = await response.json();
    return NextResponse.json(data);
  } catch (error) {
    console.error("Demo API route error:", error);

    if (error instanceof TypeError && error.message.includes("fetch")) {
      const fallback = {
        response:
          "The tutor service is not available right now. Make sure the API server is running on port 8000.",
        refusal: false,
        debug: { selected_policy: "error_fallback" },
      };
      return NextResponse.json(
        { base: fallback, custom: fallback },
        { status: 200 }
      );
    }

    return NextResponse.json(
      { error: "Internal server error" },
      { status: 500 }
    );
  }
}
