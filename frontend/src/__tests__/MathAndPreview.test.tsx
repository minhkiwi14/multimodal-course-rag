import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { MathText, splitMathSegments } from "../components/MathText";
import { SourceCard } from "../components/SourceCard";

describe("MathText (KaTeX rendering)", () => {
  it("renders inline and display LaTeX via KaTeX while preserving clickable citations", async () => {
    const onSelect = vi.fn();
    const user = userEvent.setup();
    const { container } = render(
      <MathText
        text={String.raw`The standard form is \( y' + p(t)y = g(t) \) [1] and costs $100. $$T(n) \le c \cdot f(n)$$`}
        onSelectCitation={onSelect}
      />,
    );

    expect(container.querySelectorAll(".katex").length).toBe(2);
    expect(container.textContent).toContain("$100");

    await user.click(screen.getByRole("button", { name: "[1]" }));
    expect(onSelect).toHaveBeenCalledWith(1);
  });

  it("splits mixed math segments accurately", () => {
    const segs = splitMathSegments("Before $x^2 + 1$ after");
    expect(segs).toEqual([
      { kind: "text", value: "Before " },
      { kind: "math", value: "x^2 + 1", display: false },
      { kind: "text", value: " after" },
    ]);
  });
});

describe("SourceCard PDF slide preview", () => {
  it("toggles View Original Slide for PDF sources and hides it for non-PDF sources", async () => {
    const user = userEvent.setup();
    render(
      <SourceCard
        highlighted
        source={{
          number: 7,
          course: "CS4248",
          relative_path: "Y4S1/CS4248/Lecture slides/12. MT.pdf",
          unit_type: "page",
          unit_number: 49,
          score: 0.791,
          label: "[7] CS4248 | 12. MT.pdf | page 49",
          text: "BLEU formula slide",
        }}
      />,
    );

    const btn = screen.getByRole("button", { name: /View Original Slide/i });
    await user.click(btn);
    const img = screen.getByAltText(/Original slide preview: 12\. MT\.pdf page 49/i);
    expect(img).toHaveAttribute(
      "src",
      "/api/sources/preview?path=Y4S1%2FCS4248%2FLecture%20slides%2F12.%20MT.pdf&page=49",
    );

    const { queryByRole } = render(
      <SourceCard
        highlighted
        source={{
          number: 1,
          course: "CS2040C",
          relative_path: "uploads/CS2040C/notes.md",
          unit_type: "document",
          unit_number: null,
          score: 0.85,
          label: "[1] CS2040C | notes.md",
          text: "Markdown notes",
        }}
      />,
    );
    expect(queryByRole("button", { name: /View Original Slide/i })).not.toBeInTheDocument();
  });
});
