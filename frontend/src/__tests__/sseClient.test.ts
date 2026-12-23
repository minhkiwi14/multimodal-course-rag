import { describe, expect, it } from "vitest";
import { extractSseFrames } from "../api/client";

describe("extractSseFrames", () => {
  it("parses complete frames and retains partial trailing chunks", () => {
    const chunk1 = 'event: status\ndata: {"message":"Searching"}\n\nevent: token\ndata: {"delta":"Big';
    const r1 = extractSseFrames(chunk1);
    expect(r1.frames).toHaveLength(1);
    expect(r1.frames[0]).toEqual({ event: "status", data: { message: "Searching" } });
    expect(r1.remainder).toContain("event: token");

    const chunk2 = r1.remainder + ' O"}\n\n';
    const r2 = extractSseFrames(chunk2);
    expect(r2.frames).toHaveLength(1);
    expect(r2.frames[0]).toEqual({ event: "token", data: { delta: "Big O" } });
    expect(r2.remainder).toBe("");
  });

  it("handles CRLF line endings cleanly", () => {
    const raw = 'event: routing\r\ndata: {"routed_course":"CS2040C"}\r\n\r\n';
    const { frames } = extractSseFrames(raw);
    expect(frames).toEqual([{ event: "routing", data: { routed_course: "CS2040C" } }]);
  });
});
