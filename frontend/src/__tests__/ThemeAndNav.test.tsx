import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { Layout } from "../components/Layout";
import { ThemeProvider } from "../context/ThemeContext";
import { api } from "../api/client";

describe("ThemeProvider and Layout navigation", () => {
  beforeEach(() => {
    window.localStorage.clear();
    document.documentElement.classList.remove("dark");
    vi.restoreAllMocks();
  });

  it("toggles Light/Dark mode and persists to localStorage", async () => {
    vi.spyOn(api, "getHealth").mockResolvedValue({
      status: "ok",
      version: "0.1.0",
      index: { status: "ok", storage_mode: "local", points: 56245, expected_points: 56245, startup_seconds: 4.5, detail: null },
      ollama: { status: "ok", base_url: "http://127.0.0.1:11434", installed_models: ["qwen2.5:7b"], required_models: ["qwen2.5:7b"], missing_models: [], detail: null },
    });

    const user = userEvent.setup();
    render(
      <ThemeProvider>
        <MemoryRouter>
          <Layout>
            <div>Body</div>
          </Layout>
        </MemoryRouter>
      </ThemeProvider>,
    );

    await waitFor(() => {
      expect(screen.getByTestId("health-badge")).toHaveTextContent("Ready · 56,245 chunks");
    });
    expect(screen.getByRole("link", { name: /Ask Assistant/i })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /Data Ingestion/i })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /Observability/i })).toBeInTheDocument();

    const toggle = screen.getByRole("button", { name: /Switch to Dark Mode/i });
    expect(document.documentElement.classList.contains("dark")).toBe(false);

    await user.click(toggle);
    expect(document.documentElement.classList.contains("dark")).toBe(true);
    expect(window.localStorage.getItem("courserag-theme")).toBe("dark");

    await user.click(screen.getByRole("button", { name: /Switch to Light Mode/i }));
    expect(document.documentElement.classList.contains("dark")).toBe(false);
    expect(window.localStorage.getItem("courserag-theme")).toBe("light");
  });
});
