/**
 * @vitest-environment jsdom
 *
 * Скорочення під кількість слайдів у живому ході (`chat.rewrite`, TASK-20261213).
 *
 * Бекенд зберігає разом із файлом або прийнятий скорочений текст, або перший — і екран мусить
 * показувати рівно той, що зберігся: інакше викладач читає один текст, а качає інший.
 */

import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, createElement } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, describe, expect, it, vi } from "vitest";

import { useChat, type UseChatResult } from "./useChat";

interface Frame {
  event: string;
  payload: unknown;
}

// Сценарій потоку `/api/chat`: кадри по черзі; `hang` — після них потік висить до «Зупинити».
const script = vi.hoisted(() => ({ frames: [] as Frame[], hang: false }));

vi.mock("@/api/endpoints", () => ({
  askQuestion: async function* (_payload: unknown, signal: AbortSignal) {
    for (const frame of script.frames) {
      await Promise.resolve();
      yield { id: null, event: frame.event, payload: frame.payload };
    }
    if (script.hang) {
      await new Promise<never>((_, reject) => {
        signal.addEventListener("abort", () => reject(new DOMException("aborted", "AbortError")));
      });
    }
  },
}));

const ID = "m1";
const token = (delta: string): Frame => ({ event: "chat.token", payload: { messageId: ID, delta } });
const rewrite = (phase: "start" | "done" | "kept", text = ""): Frame => ({
  event: "chat.rewrite",
  payload: { messageId: ID, phase, target: 4, total: phase === "start" ? 6 : null, text },
});
const done: Frame = {
  event: "chat.done",
  payload: { messageId: ID, abstained: false, ttftMs: 1, tokensOut: 2 },
};

let host: HTMLDivElement | null = null;
let root: Root | null = null;
let chat: UseChatResult | null = null;

function Harness() {
  chat = useChat("s1");
  return null;
}

async function settle(): Promise<void> {
  await act(async () => {
    for (let i = 0; i < 20; i += 1) await new Promise((resolve) => setTimeout(resolve, 0));
  });
}

async function run(frames: Frame[], hang = false): Promise<UseChatResult> {
  script.frames = frames;
  script.hang = hang;
  host = document.createElement("div");
  document.body.append(host);
  root = createRoot(host);
  const client = new QueryClient();
  act(() => {
    root?.render(createElement(QueryClientProvider, { client }, createElement(Harness)));
  });
  act(() => chat?.ask("Зроби презентацію на 4 слайди"));
  await settle();
  if (!chat) throw new Error("хук не змонтовано");
  return chat;
}

afterEach(() => {
  act(() => root?.unmount());
  host?.remove();
  host = null;
  root = null;
  chat = null;
});

describe("useChat: chat.rewrite", () => {
  it("start — бульбашка очищується, рядок стану каже, що відбувається", async () => {
    const result = await run([token("Перший "), token("текст"), rewrite("start")], true);
    expect(result.live?.text).toBe("");
    expect(result.live?.notice).toEqual({
      text: "Текст не вміщується на 4 слайди навіть шрифтом 18 pt — скорочую (≈ 25 с)…",
      busy: true,
    });
    act(() => chat?.stop());
    await settle();
  });

  it("start → done — на екрані скорочений текст, рядок стану зникає", async () => {
    const result = await run([
      token("Перший текст"),
      rewrite("start"),
      token("Короткий"),
      rewrite("done"),
      done,
    ]);
    expect(result.live?.text).toBe("Короткий");
    expect(result.live?.notice).toBeNull();
    expect(result.live?.phase).toBe("done");
  });

  it("start → kept — повертається перший текст із поясненням", async () => {
    const result = await run([
      token("Перший текст"),
      rewrite("start"),
      token("Задовгий"),
      rewrite("kept", "Перший текст"),
      done,
    ]);
    expect(result.live?.text).toBe("Перший текст");
    expect(result.live?.notice).toEqual({ text: "Скоротити не вдалося — лишаю перший варіант.", busy: false });
  });

  it("«Зупинити» посеред скорочення — на екран повертається перший текст, бо його й збережено", async () => {
    await run([token("Перший текст"), rewrite("start"), token("Напів")], true);
    expect(chat?.live?.text).toBe("Напів");
    act(() => chat?.stop());
    await settle();
    expect(chat?.live?.text).toBe("Перший текст");
    expect(chat?.live?.notice).toEqual({ text: "Скорочення зупинено — лишаю перший варіант.", busy: false });
    expect(chat?.live?.phase).toBe("done");
  });

  it("без скорочення — рядка стану немає", async () => {
    const result = await run([token("Текст"), done]);
    expect(result.live?.text).toBe("Текст");
    expect(result.live?.notice).toBeNull();
  });
});
