/**
 * «Чи можна вже вимикати інтернет» — три пункти, кожен перевірено фактом.
 *
 * Сценарій першого запуску: інтернет є → застосунок завантажує свої моделі й
 * мовну модель → викладач дає один пробний документ → інтернет вимкнено.
 * Помилитися тут дорого: про відсутній файл, дізнавшись уже без мережі,
 * дозавантажити його нема звідки. Тому зелене — лише те, що підтверджено:
 * файли на диску, модель у LM Studio, документ, що пройшов увесь конвеєр.
 */

import { Check, Loader, Wifi, WifiOff, X } from "lucide-react";
import { useTranslation } from "react-i18next";

import type { SetupStatus } from "@/api/types";
import { Banner } from "@/components/ui/Primitives";
import { cn } from "@/lib/cn";

type ItemState = "ok" | "pending" | "missing";

interface Item {
  id: string;
  state: ItemState;
  title: string;
  hint?: string;
}

export function OfflineChecklist({ setup }: { setup: SetupStatus | undefined }) {
  const { t } = useTranslation();
  if (!setup) return null;

  const models = setup.models;
  const files = models.embeddings.present && models.docling.present && models.rerank.present;
  // Саме піднята, а не «є на диску»: підйом перевіряє, що модель влазить у
  // пам'ять. Дізнатися, що ні, треба, поки ще можна завантажити меншу.
  const loaded = setup.lmstudio.models.find((model) => model.loaded)?.key;
  const llm = Boolean(setup.lmstudio.ok && loaded);
  const docs = setup.documents ?? { ready: 0, failed: 0, processing: 0 };

  const items: Item[] = [
    {
      id: "files",
      state: files ? "ok" : models.download.state === "running" ? "pending" : "missing",
      title: t("setup.offlineFiles"),
      hint: files ? undefined : t("setup.offlineFilesMissing"),
    },
    {
      id: "llm",
      state: llm ? "ok" : "missing",
      title: t("setup.offlineLlm"),
      hint: llm ? loaded : t("setup.offlineLlmMissing"),
    },
    {
      id: "doc",
      state: docs.ready > 0 ? "ok" : docs.processing > 0 ? "pending" : "missing",
      title: t("setup.offlineDoc"),
      hint:
        docs.ready > 0
          ? t("setup.offlineDocReady", { count: docs.ready })
          : docs.processing > 0
            ? t("setup.offlineDocProcessing")
            : docs.failed > 0
              ? t("setup.offlineDocFailed")
              : t("setup.offlineDocNone"),
    },
  ];
  const ready = items.every((item) => item.state === "ok");

  return (
    <div className="space-y-3">
      <ul className="space-y-2">
        {items.map((item) => (
          <li key={item.id} className="flex items-start gap-3 rounded-lg border border-line p-3">
            <span
              className={cn(
                "mt-0.5 flex h-5 w-5 shrink-0 items-center justify-center rounded-full",
                item.state === "ok"
                  ? "bg-ok/15 text-ok"
                  : item.state === "pending"
                    ? "bg-accent/15 text-accent"
                    : "bg-danger/12 text-danger",
              )}
            >
              {item.state === "ok" ? (
                <Check size={12} />
              ) : item.state === "pending" ? (
                <Loader size={12} className="animate-spin" />
              ) : (
                <X size={12} />
              )}
            </span>
            <div className="min-w-0 flex-1">
              <p className="text-[0.8125rem] font-medium">{item.title}</p>
              {item.hint ? (
                <p className="mt-0.5 break-words text-[0.75rem] leading-snug subtle">{item.hint}</p>
              ) : null}
            </div>
          </li>
        ))}
      </ul>
      {ready ? (
        <Banner tone="ok" icon={<WifiOff size={15} />} title={t("setup.offlineReady")}>
          {t("setup.offlineReadyBody")}
        </Banner>
      ) : (
        <Banner tone="accent" icon={<Wifi size={15} />} title={t("setup.offlineNotYet")}>
          {t("setup.offlineNotYetBody")}
        </Banner>
      )}
    </div>
  );
}
