/**
 * @vitest-environment jsdom
 *
 * Картка файлу під відповіддю (TASK-20261213).
 *
 * Викладач, що просив «на 4 слайди», рахує всі слайди файлу з титулом, тож картка показує
 * саме їх (`stats.total`), а не лише слайди змісту. Коли вийшло не стільки, скільки просили,
 * друге речення картки пояснює чому — бекенд складає його сам (`payload()["note"]`).
 * Без кількості картка та сама, що й раніше.
 */

import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeAll, describe, expect, it } from "vitest";

import type { MessageDocument } from "@/api/types";
import { initI18n } from "@/i18n";

import { DocumentCard } from "./ChatView";

let host: HTMLDivElement | null = null;
let root: Root | null = null;

beforeAll(async () => {
  await initI18n();
});

function render(node: React.ReactElement): HTMLDivElement {
  host = document.createElement("div");
  document.body.append(host);
  root = createRoot(host);
  act(() => {
    root?.render(node);
  });
  return host;
}

afterEach(() => {
  act(() => root?.unmount());
  host?.remove();
  host = null;
  root = null;
});

const PLAIN: MessageDocument = {
  format: "pptx",
  title: "Топогеодезична прив'язка",
  filename: "Топогеодезична прив'язка.pptx",
  stats: { slides: 6, questions: 3 },
};

function lines(el: HTMLElement): string[] {
  return Array.from(el.querySelectorAll("p")).map((p) => p.textContent ?? "");
}

describe("DocumentCard", () => {
  it("без кількості — як раніше: слайди змісту й питання, без пояснення", () => {
    const el = render(<DocumentCard messageId="m1" document={PLAIN} />);
    expect(lines(el)).toEqual([
      "Топогеодезична прив'язка",
      "Презентація PowerPoint · 6 слайдів · 3 питання",
    ]);
  });

  it("з кількістю — усі слайди файлу, з титулом", () => {
    const document = { ...PLAIN, stats: { slides: 3, total: 4, target_lo: 4, target_hi: 4, asked: 4 } };
    const el = render(<DocumentCard messageId="m1" document={document} />);
    expect(lines(el)[1]).toBe("Презентація PowerPoint · 4 слайди");
    expect(lines(el)).toHaveLength(2);
  });

  it("пояснення — другим рядком", () => {
    const note = "Текст скорочено, щоб уміститися в 4 слайди.";
    const document = { ...PLAIN, note, stats: { slides: 3, total: 4, target_hi: 4, rewritten: 1 } };
    const el = render(<DocumentCard messageId="m1" document={document} />);
    expect(lines(el)).toEqual([
      "Топогеодезична прив'язка",
      "Презентація PowerPoint · 4 слайди",
      note,
    ]);
  });
});
