import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { beforeEach, describe, expect, it, vi } from "vitest";
import * as clientModule from "../api/client";
import { ChatPage } from "../pages/ChatPage";

describe("ChatPage", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    vi.spyOn(clientModule.api, "getCourses").mockResolvedValue({
      total_courses: 1,
      total_chunks: 100,
      courses: [{ course: "CS2040C", chunks: 100 }],
    });
  });

  it("streams sources, tokens, verified answer, and highlights clicked citation", async () => {
    const source = {
      number: 1,
      course: "CS2040C",
      relative_path: "Y2S1/CS2040C/L03a.pdf",
      unit_type: "page",
      unit_number: 21,
      score: 0.912,
      label: "[1] CS2040C | L03a.pdf | page 21",
      text: "T(n) = O(f(n)) if there exist constants c > 0 and n0 > 0.",
    };

    vi.spyOn(clientModule, "streamAsk").mockImplementation(async (_req, cb) => {
      cb.onRouting?.({ route_mode: "auto_routed", requested_course: null, routed_course: "CS2040C", confidence: 0.85, margin: 0.5, top_courses: [] });
      cb.onSources?.([source]);
      cb.onToken?.("Big O is an asymptotic upper bound [1].");
      cb.onFinal?.({
        answer: "Big O is an asymptotic upper bound [1].",
        answer_kind: "generated",
        warnings: [],
        routing: { route_mode: "auto_routed", requested_course: null, routed_course: "CS2040C", confidence: 0.85, margin: 0.5, top_courses: [] },
        sources: [source],
        verification_enabled: true,
        cache_hit: false,
        trace_id: "abcdef123456",
        elapsed_ms: 2150,
        stage_timings_ms: { retrieval: 150, local_chat: 1200 },
      });
    });

    const user = userEvent.setup();
    render(
      <MemoryRouter>
        <ChatPage />
      </MemoryRouter>,
    );

    await user.type(screen.getByLabelText(/Ask a course question/i), "What is Big O?");
    await user.click(screen.getByRole("button", { name: /^Ask$/i }));

    await waitFor(() => {
      expect(screen.getByText(/Citations Verified/i)).toBeInTheDocument();
    });
    expect(screen.getByText(/CS2040C · auto_routed/i)).toBeInTheDocument();
    expect(screen.getByText(/L03a\.pdf/i)).toBeInTheDocument();

    const chip = screen.getByRole("button", { name: "[1]" });
    await user.click(chip);
    expect(document.getElementById("source-card-1")?.getAttribute("data-highlighted")).toBe("true");
  });
});
