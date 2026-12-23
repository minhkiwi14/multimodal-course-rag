import { describe, expect, it, vi } from "vitest";
import { fireEvent, render, screen } from "@testing-library/react";
import { MarkdownTableText, parseMarkdownBlocks } from "./MarkdownTable";
import { SourceCard } from "./SourceCard";
import { ToggleSwitch } from "./ToggleSwitch";
import type { SourceItem } from "../api/types";

describe("Multimodal rendering (Step 3D)", () => {
  it("parses and renders Markdown tables alongside prose and clickable citations", () => {
    const md = [
      "Comparison summary [1]:",
      "",
      "| Feature | TCP | UDP |",
      "| --- | --- | --- |",
      "| Reliability | Guaranteed [1] | Best-effort [2] |",
      "| Flow Control | Yes | No |",
    ].join("\n");

    const blocks = parseMarkdownBlocks(md);
    expect(blocks).toHaveLength(2);
    expect(blocks[1].kind).toBe("table");

    const onSelect = vi.fn();
    render(<MarkdownTableText text={md} onSelectCitation={onSelect} />);

    expect(screen.getByRole("table")).toBeInTheDocument();
    expect(screen.getByText("Feature")).toBeInTheDocument();
    expect(screen.getByText("Best-effort")).toBeInTheDocument();

    const citeButtons = screen.getAllByRole("button", { name: "[1]" });
    fireEvent.click(citeButtons[0]);
    expect(onSelect).toHaveBeenCalledWith(1);
  });

  it("renders recovered original figure and preserved caption inside SourceCard", () => {
    const imgSource: SourceItem = {
      number: 1,
      course: "CS2105",
      relative_path: "Y2S1/CS2105/Lecture Slides/Lec_4&5_Transport_Layer.pdf",
      unit_type: "page",
      unit_number: 21,
      score: 0.912,
      label: "[1] CS2105 | Lec_4&5_Transport_Layer.pdf | page 21",
      text: "[Figure p.21] Reliable Data Transfer: Service Model",
      asset_type: "image",
      caption: "Reliable Data Transfer: Service Model",
      asset_path: "processed/assets/bf9d3d0463d8/p21_fig1.png",
      asset_url: "/api/sources/asset?path=bf9d3d0463d8/p21_fig1.png",
    };

    render(<SourceCard source={imgSource} highlighted />);

    expect(screen.getByText("Figure")).toBeInTheDocument();
    const img = screen.getByRole("img", { name: "Reliable Data Transfer: Service Model" });
    expect(img).toHaveAttribute("src", "/api/sources/asset?path=bf9d3d0463d8/p21_fig1.png");
    expect(screen.getByText("Reliable Data Transfer: Service Model")).toBeInTheDocument();
  });

  it("renders Table badge and structured HTML table inside SourceCard", () => {
    const tableSource: SourceItem = {
      number: 2,
      course: "CS2100",
      relative_path: "Y1S2/CS2100/Lecture Slides/Lect22_Cache1_full.pdf",
      unit_type: "page",
      unit_number: 28,
      score: 0.85,
      label: "[2] CS2100 | Lect22_Cache1_full.pdf | page 28",
      text: "| Valid | Tag | Data |\n| --- | --- | --- |\n| 1 | 0x3A | Block 0 |",
      asset_type: "table",
      caption: "4. Direct Mapped Cache: Cache Structure",
    };

    render(<SourceCard source={tableSource} highlighted />);

    expect(screen.getByText("Table")).toBeInTheDocument();
    expect(screen.getByRole("table")).toBeInTheDocument();
    expect(screen.getByText("0x3A")).toBeInTheDocument();
  });

  it("renders Web badge and clickable external URL for MCP web search sources", () => {
    const webSource: SourceItem = {
      number: 1,
      course: "WEB",
      relative_path: "https://www.rfc-editor.org/rfc/rfc9000.html",
      unit_type: "web",
      unit_number: null,
      score: 1.0,
      label: "[1] WEB | https://www.rfc-editor.org/rfc/rfc9000.html | web",
      text: "RFC 9000: QUIC is a multiplexed, secure transport protocol running over UDP.",
      source_type: "web",
      title: "RFC 9000: QUIC Transport Protocol",
      url: "https://www.rfc-editor.org/rfc/rfc9000.html",
    };

    render(<SourceCard source={webSource} highlighted />);

    expect(screen.getByText("Web")).toBeInTheDocument();
    const link = screen.getByRole("link", { name: "https://www.rfc-editor.org/rfc/rfc9000.html" });
    expect(link).toHaveAttribute("href", "https://www.rfc-editor.org/rfc/rfc9000.html");
    expect(screen.queryByText("View Original Slide")).not.toBeInTheDocument();
  });

  it("renders accessible ON/OFF ToggleSwitch and invokes onChange on click", () => {
    const onChange = vi.fn();
    const { rerender } = render(
      <ToggleSwitch
        checked={false}
        onChange={onChange}
        ariaLabel="Web Search (MCP)"
        label="Web Search (MCP)"
        accent="sky"
      />,
    );

    const sw = screen.getByRole("switch", { name: "Web Search (MCP)" });
    expect(sw).toHaveAttribute("aria-checked", "false");
    expect(screen.getByText("OFF")).toBeInTheDocument();

    fireEvent.click(sw);
    expect(onChange).toHaveBeenCalledWith(true);

    rerender(
      <ToggleSwitch
        checked={true}
        onChange={onChange}
        ariaLabel="Web Search (MCP)"
        label="Web Search (MCP)"
        accent="sky"
      />,
    );
    expect(sw).toHaveAttribute("aria-checked", "true");
    expect(screen.getByText("ON")).toBeInTheDocument();
  });
});
