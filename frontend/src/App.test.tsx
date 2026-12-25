import { afterEach, describe, expect, it, vi } from "vitest";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import App from "./App";

afterEach(() => { cleanup(); vi.restoreAllMocks(); });

describe("Phase 8 demo UI", () => {
  it("submits a question and displays the response with its source", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue({ ok: true, json: async () => ({
      request_id: "demo-1", status: "answered", answer: "Réponse test.",
      publication_allowed: true, legal_answer_allowed: true,
      sources: [{ article_id: "DOC_1", article_number: "1", document_title: "DOC", text: "Passage.", url: "https://example.invalid/doc" }],
    }) }));
    render(<App />);
    fireEvent.change(screen.getByLabelText("Votre question"), { target: { value: "Question ?" } });
    fireEvent.click(screen.getByRole("button", { name: /Poser la question/ }));
    expect(await screen.findByText("Réponse test.")).toBeTruthy();
    expect(screen.getByText("Article 1")).toBeTruthy();
    expect(screen.getByRole("link", { name: /Ouvrir la source officielle/ }).getAttribute("href")).toBe("https://example.invalid/doc");
  });

  it("shows explicit inference errors and offers retry", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue({ ok: false, status: 503, json: async () => ({ detail: { code: "inference_unavailable" } }) }));
    render(<App />);
    fireEvent.change(screen.getByLabelText("Votre question"), { target: { value: "Question ?" } });
    fireEvent.click(screen.getByRole("button", { name: /Poser la question/ }));
    expect(await screen.findByRole("alert")).toBeTruthy();
    expect(screen.getByRole("button", { name: "Réessayer" })).toBeTruthy();
  });
});
