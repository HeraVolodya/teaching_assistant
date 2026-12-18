/**
 * Перший запуск: п'ять кроків, з можливістю повернутись.
 *
 * СЦЕНАРІЙ, ПІД ЯКИЙ ЗРОБЛЕНО ЕКРАН. Інтернет є лише на час налаштування:
 * викладач встановлює LM Studio, запускає застосунок — і майстер сам
 * завантажує файли моделей (крок 3) та мовну модель (крок 4). Крок 5
 * перевіряє фактами, чи можна вже вимикати мережу: файли на диску, модель у
 * пам'яті, пробний документ пройшов увесь конвеєр.
 *
 * ДВА ФАКТИ ВИЗНАЧАЮТЬ ЦЕЙ ЕКРАН.
 *
 * 1. Викладач не обирає квантизацію. Він взагалі не має відкривати вкладку
 *    Discover у LM Studio. Застосунок сам меряє відеопам'ять, сам називає
 *    модель і сам ставить кнопку «Завантажити цю модель», а після
 *    завантаження сам піднімає її в пам'ять.
 *
 * 2. Кнопка «Перевірити» показує стан зв'язку з LM Studio. Швидкість
 *    генерації з'являється під кожною відповіддю: 2.4 с до першого символу —
 *    це нормальна робота, а не збій.
 *
 * ЧОГО ТУТ СВІДОМО НЕМАЄ: вибору теки для матеріалів. Її задає адміністратор
 * при встановленні (`ASISTENT_DATA_DIR`), і бекенд не має ручки для зміни.
 * Показати поле, яке нічого не змінює, було б гірше, ніж чесно пояснити, хто
 * і де це налаштовує.
 */

import { useQueryClient } from "@tanstack/react-query";
import {
  Check,
  ChevronLeft,
  ChevronRight,
  CircleAlert,
  CloudDownload,
  Cpu,
  Download,
  FolderOpen,
  Gauge,
  Languages,
  Package,
  Play,
  RefreshCw,
  Square,
  X,
} from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { useSearchParams } from "react-router-dom";

import {
  cancelModelFilesDownload,
  downloadModel,
  loadLmStudioModel,
  startLmStudio,
  startModelFilesDownload,
} from "@/api/endpoints";
import type { ModelDownloadEvent, ModelFilesDownload, SetupStatus } from "@/api/types";
import { markSetupSeen } from "@/App";
import { OfflineChecklist } from "@/components/OfflineChecklist";
import { Button } from "@/components/ui/Button";
import { Badge, Banner, Progress, RadioCards, Section } from "@/components/ui/Primitives";
import { useModelFiles, useSetupStatus } from "@/hooks/queries";
import { DOWNLOAD_SETTLED, useLive } from "@/hooks/useAppEvents";
import { cn } from "@/lib/cn";
import { formatBytes } from "@/lib/format";
import { useUi } from "@/lib/store";
import { SUPPORTED_LANGUAGES, type Language } from "@/i18n";

const STEPS = 5;

const errorText = (error: unknown) => (error instanceof Error ? error.message : String(error));

export function SetupWizard({ onDone }: { onDone: () => void }) {
  const { t } = useTranslation();
  // `?step=3` — з налаштувань і з бейджів у шапці: мову й теку вдруге
  // проходити нема чого, потрібен саме крок із файлами чи мовною моделлю.
  const [params] = useSearchParams();
  const [step, setStep] = useState(() =>
    Math.min(STEPS, Math.max(1, Math.trunc(Number(params.get("step"))) || 1)),
  );
  // Ідентифікатор завантаження мовної моделі живе тут, а не в кроці: інакше
  // «Назад»/«Далі» посеред завантаження губили б його індикатор.
  const [llmDownloadId, setLlmDownloadId] = useState<string | null>(null);
  const { data: setup, refetch } = useSetupStatus();

  const finish = () => {
    markSetupSeen();
    onDone();
  };

  return (
    <div className="scroll-thin h-full overflow-y-auto bg-bg">
      <div className="mx-auto flex min-h-full max-w-2xl flex-col px-5 py-8">
        <header className="mb-6">
          <div className="flex items-center justify-between gap-3">
            <h1 className="text-[1.25rem] font-semibold tracking-tight">{t("setup.title")}</h1>
            <Button size="sm" variant="ghost" onClick={finish}>
              {t("setup.skip")}
            </Button>
          </div>
          <div className="mt-3 flex items-center gap-2">
            {Array.from({ length: STEPS }, (_, index) => (
              <span
                key={index}
                className={cn(
                  "h-1 flex-1 rounded-full transition",
                  index < step ? "bg-accent" : "bg-line",
                )}
              />
            ))}
          </div>
          <p className="mt-2 text-[0.75rem] tabular-nums subtle">
            {t("setup.step", { current: step, total: STEPS })}
          </p>
        </header>

        <div className="flex-1">
          {step === 1 ? <LanguageStep /> : null}
          {step === 2 ? <StorageStep setup={setup} /> : null}
          {step === 3 ? <ModelsStep setup={setup} /> : null}
          {step === 4 ? (
            <LmStudioStep
              setup={setup}
              onRefresh={() => void refetch()}
              downloadId={llmDownloadId}
              onDownloadStarted={setLlmDownloadId}
            />
          ) : null}
          {step === 5 ? (
            <Section title={t("setup.offlineTitle")} description={t("setup.offlineHint")}>
              <OfflineChecklist setup={setup} />
            </Section>
          ) : null}
        </div>

        <footer className="mt-6 flex items-center justify-between gap-3">
          <Button onClick={() => setStep((value) => Math.max(1, value - 1))} disabled={step === 1}>
            <ChevronLeft size={15} />
            {t("setup.back")}
          </Button>
          {step < STEPS ? (
            <Button variant="primary" onClick={() => setStep((value) => value + 1)}>
              {t("setup.next")}
              <ChevronRight size={15} />
            </Button>
          ) : (
            <Button variant="primary" onClick={finish}>
              <Check size={15} />
              {t("setup.finish")}
            </Button>
          )}
        </footer>
      </div>
    </div>
  );
}

function LanguageStep() {
  const { t } = useTranslation();
  const language = useUi((state) => state.language);
  const setLanguage = useUi((state) => state.setLanguage);

  return (
    <Section title={t("setup.langTitle")} description={t("setup.langHint")}>
      <div className="mb-3 flex items-center gap-2 text-muted">
        <Languages size={16} />
      </div>
      <RadioCards<Language>
        value={language}
        onChange={setLanguage}
        options={SUPPORTED_LANGUAGES.map((code) => ({
          value: code,
          label: code === "uk" ? "Українська" : "English",
        }))}
      />
    </Section>
  );
}

function StorageStep({ setup }: { setup: SetupStatus | undefined }) {
  const { t } = useTranslation();
  return (
    <Section title={t("setup.storageTitle")} description={t("setup.storageHint")}>
      <div className="flex items-start gap-2.5 rounded-lg border border-line bg-raised p-3">
        <FolderOpen size={16} className="mt-0.5 shrink-0 text-muted" />
        <div className="min-w-0">
          <p className="text-[0.6875rem] font-medium uppercase tracking-wide subtle">
            {t("setup.storagePath")}
          </p>
          <p className="mt-0.5 break-all font-mono text-[0.75rem]">{setup?.dataDir ?? "—"}</p>
        </div>
      </div>
      <p className="mt-3 text-[0.8125rem] leading-relaxed subtle">{t("setup.storageReadonly")}</p>
    </Section>
  );
}

/**
 * Файли моделей — чеклист із зеленим або червоним на ГРУПУ і одна кнопка.
 *
 * Групи названі за призначенням, а не за іменами моделей: «Пошук за
 * змістом», а не «Qwen3-Embedding-0.6B». Викладачеві потрібно знати, ЩО
 * перестане працювати без цих файлів, а не як вони називаються.
 *
 * Завантажує окремий процес бекенда (сам API в мережу не ходить), тож тут —
 * лише кнопка, прогрес і зупинка. Перервали — наступна спроба продовжує з
 * того самого байта, а не з нуля: 2.8 ГБ на повільному зв'язку це важливо.
 */
function ModelsStep({ setup }: { setup: SetupStatus | undefined }) {
  const { t } = useTranslation();
  const queryClient = useQueryClient();
  const { data: files, refetch } = useModelFiles(Boolean(setup));
  const models = files ?? setup?.models;
  const download = models?.download;
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Кінець завантаження → оновити майстер і шапку: проблема «бракує файлів»
  // мусить зникнути без перезапуску.
  const lastState = useRef(download?.state);
  useEffect(() => {
    const state = download?.state;
    if (lastState.current === "running" && state && state !== "running") {
      void queryClient.invalidateQueries({ queryKey: ["setup"] });
      void queryClient.invalidateQueries({ queryKey: ["health"] });
    }
    lastState.current = state;
  }, [download?.state, queryClient]);

  const groups = [
    {
      id: "search",
      title: t("setup.groupSearch"),
      why: t("setup.groupSearchWhy"),
      ok: models?.embeddings.present ?? false,
      dir: models?.embeddings.dir,
    },
    {
      id: "rerank",
      title: t("setup.groupRerank"),
      why: t("setup.groupRerankWhy"),
      ok: models?.rerank.present ?? false,
      dir: models?.rerank.dir,
    },
    {
      id: "parsing",
      title: t("setup.groupParsing"),
      why: t("setup.groupParsingWhy"),
      ok: models?.docling.present ?? false,
      dir: models?.docling.dir,
    },
  ];
  const allPresent = groups.every((group) => group.ok);
  const running = download?.state === "running";

  const start = () => {
    setBusy(true);
    setError(null);
    startModelFilesDownload()
      .catch((reason: unknown) => setError(errorText(reason)))
      .finally(() => {
        setBusy(false);
        void refetch();
      });
  };

  const stop = () => {
    setBusy(true);
    cancelModelFilesDownload()
      .catch(() => undefined)
      .finally(() => {
        setBusy(false);
        void refetch();
      });
  };

  return (
    <Section title={t("setup.modelsTitle")} description={t("setup.modelsHint")}>
      {setup?.stub ? (
        <div className="mb-3">
          <Banner tone="accent" title="Застосунок працює в режимі заглушок">
            Пошук і відповіді формуються без справжніх моделей. Це нормально для перевірки
            інтерфейсу, але для роботи з матеріалами потрібні файли моделей.
          </Banner>
        </div>
      ) : null}

      <ul className="space-y-2">
        {groups.map((group) => (
          <li key={group.id} className="flex items-start gap-3 rounded-lg border border-line p-3">
            <span
              className={cn(
                "mt-0.5 flex h-5 w-5 shrink-0 items-center justify-center rounded-full",
                group.ok ? "bg-ok/15 text-ok" : "bg-danger/12 text-danger",
              )}
            >
              {group.ok ? <Check size={12} /> : <X size={12} />}
            </span>
            <div className="min-w-0 flex-1">
              <p className="text-[0.8125rem] font-medium">{group.title}</p>
              <p className="mt-0.5 text-[0.75rem] leading-snug subtle">{group.why}</p>
              {group.dir ? (
                <p className="mt-1 break-all font-mono text-[0.6875rem] subtle">{group.dir}</p>
              ) : null}
            </div>
            <Badge tone={group.ok ? "ok" : "danger"}>
              {group.ok ? t("setup.modelsPresent") : t("setup.modelsMissing")}
            </Badge>
          </li>
        ))}
      </ul>

      {models && allPresent && !running ? (
        <div className="mt-3">
          <Banner tone="ok" icon={<Check size={15} />} title={t("setup.modelsAllPresent")} />
        </div>
      ) : null}

      {models && (!allPresent || running) ? (
        <div className="mt-3 space-y-3 rounded-xl border border-accent/35 bg-accent/[0.07] p-4">
          {running && download ? (
            <FilesProgress download={download} busy={busy} onStop={stop} />
          ) : (
            <div>
              <div className="flex flex-wrap items-center gap-3">
                <Button variant="primary" loading={busy} onClick={start}>
                  <CloudDownload size={15} />
                  {download?.state === "cancelled"
                    ? t("setup.modelsResume")
                    : download?.state === "failed"
                      ? t("setup.modelsRetry")
                      : t("setup.modelsDownload")}
                </Button>
                {models.missingBytes ? (
                  <span className="text-[0.75rem] tabular-nums subtle">
                    {t("setup.modelsDownloadSize", { size: formatBytes(models.missingBytes) })}
                  </span>
                ) : null}
              </div>
              {download?.state !== "cancelled" ? (
                <p className="mt-2 text-[0.75rem] leading-snug subtle">{t("setup.modelsDownloadHint")}</p>
              ) : null}
            </div>
          )}

          {download?.state === "failed" && download.message ? (
            <Banner tone="danger" icon={<CircleAlert size={15} />} title={t("setup.modelsFailed")}>
              <span className="break-words">{download.message}</span>
            </Banner>
          ) : null}
          {download?.state === "cancelled" ? (
            <Banner tone="warn" title={t("setup.modelsCancelled")}>
              {download.message}
            </Banner>
          ) : null}
          {error ? (
            <Banner tone="danger" icon={<CircleAlert size={15} />} title={t("setup.modelsFailed")}>
              <span className="break-words">{error}</span>
            </Banner>
          ) : null}

          {!running ? (
            <div className="border-t border-accent/20 pt-3">
              <p className="text-[0.75rem] leading-snug subtle">{t("setup.modelsFromMedia")}</p>
              {models.dir ? (
                <p className="mt-1 break-all font-mono text-[0.6875rem] subtle">{models.dir}</p>
              ) : null}
              <Button
                size="sm"
                className="mt-2"
                onClick={() => void queryClient.invalidateQueries({ queryKey: ["setup"] })}
              >
                <RefreshCw size={13} />
                {t("setup.modelsRecheck")}
              </Button>
            </div>
          ) : null}
        </div>
      ) : null}
    </Section>
  );
}

function FilesProgress({
  download,
  busy,
  onStop,
}: {
  download: ModelFilesDownload;
  busy: boolean;
  onStop: () => void;
}) {
  const { t } = useTranslation();
  const total = download.totalBytes ?? 0;
  const fraction = total > 0 ? download.doneBytes / total : 0;
  const counting = download.phase === "plan" || download.phase === "verify";
  const label =
    download.phase === "plan"
      ? t("setup.modelsPreparing")
      : download.phase === "verify"
        ? t("setup.modelsVerifying")
        : t("setup.modelsProgress", {
            done: formatBytes(download.doneBytes),
            total: formatBytes(total),
          });

  return (
    <div>
      <Progress value={fraction} indeterminate={counting || total === 0} />
      <div className="mt-2 flex flex-wrap items-center gap-x-3 gap-y-1 text-[0.75rem] tabular-nums subtle">
        <span>{label}</span>
        {!counting && total > 0 ? <span>{Math.floor(fraction * 100)} %</span> : null}
        {download.file && !counting ? (
          <span className="min-w-0 flex-1 truncate font-mono text-[0.6875rem]" title={download.file}>
            {download.file}
          </span>
        ) : (
          <span className="flex-1" />
        )}
        <Button size="sm" variant="ghost" loading={busy} onClick={onStop}>
          <Square size={12} />
          {t("setup.modelsStop")}
        </Button>
      </div>
    </div>
  );
}

type LmState = "not_installed" | "stopped" | "no_model" | "ready";

const FILE_PROBLEMS = new Set(["MODEL_FILES_MISSING", "EMBEDDER_MISSING", "RERANKER_MISSING"]);

/**
 * Мовна модель. Чотири стани картки — рівно ті, у яких LM Studio реально
 * буває, і в кожного стану РІВНО ОДНА наступна дія.
 */
function LmStudioStep({
  setup,
  onRefresh,
  downloadId,
  onDownloadStarted,
}: {
  setup: SetupStatus | undefined;
  onRefresh: () => void;
  downloadId: string | null;
  onDownloadStarted: (id: string | null) => void;
}) {
  const { t } = useTranslation();
  const queryClient = useQueryClient();
  const [starting, setStarting] = useState(false);
  const [requesting, setRequesting] = useState(false);
  const [loadingKey, setLoadingKey] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const progress = useLive((live) => (downloadId ? live.downloads[downloadId] : undefined));

  const lm = setup?.lmstudio;
  // Про файли моделей — крок 3; тут лише те, що стосується мовної моделі.
  const problems = (setup?.problems ?? []).filter((problem) => !FILE_PROBLEMS.has(problem.code));
  const recommendation = setup?.recommendation;
  const hardware = setup?.hardware;
  const loaded = lm?.models.find((model) => model.loaded);
  const chatModels = (lm?.models ?? []).filter((model) => model.kind !== "embedding");

  const state: LmState = !lm
    ? "not_installed"
    : lm.ok && loaded
      ? "ready"
      : lm.ok
        ? "no_model"
        : lm.cliAvailable
          ? "stopped"
          : "not_installed";

  // Поки LM Studio не готовий, перевіряємо самі: викладач саме зараз його
  // встановлює чи запускає, і кнопка «Перевірити» була б зайвим кроком.
  useSetupStatus(Boolean(setup), state === "ready" ? false : 5_000);

  const refreshAll = () => {
    void queryClient.invalidateQueries({ queryKey: ["setup"] });
    void queryClient.invalidateQueries({ queryKey: ["health"] });
  };

  const startDownload = (key: string) => {
    setRequesting(true);
    setError(null);
    onDownloadStarted(null);
    downloadModel(key)
      .then((started) => onDownloadStarted(started.downloadId))
      .catch((reason: unknown) => setError(errorText(reason)))
      .finally(() => setRequesting(false));
  };

  const loadModel = (key: string) => {
    setLoadingKey(key);
    setError(null);
    loadLmStudioModel(key)
      .catch((reason: unknown) => setError(errorText(reason)))
      .finally(() => {
        setLoadingKey(null);
        refreshAll();
      });
  };

  // Поки попереднє завантаження не завершилось, друге не запускаємо.
  const downloadBusy = requesting || Boolean(progress && !DOWNLOAD_SETTLED.has(progress.state ?? ""));

  return (
    <Section title={t("setup.llmTitle")} description={t("setup.llmHint")}>
      <div
        className={cn(
          "rounded-xl border p-4",
          state === "ready" ? "border-ok/40 bg-ok/[0.07]" : "border-line bg-raised",
        )}
      >
        <div className="mb-3 flex items-center gap-2">
          <Cpu size={16} className={state === "ready" ? "text-ok" : "text-muted"} />
          <p className="text-[0.875rem] font-semibold">
            {state === "ready"
              ? t("setup.llmReady")
              : state === "no_model"
                ? t("setup.llmNoModel")
                : state === "stopped"
                  ? t("setup.llmStopped")
                  : t("setup.llmNotInstalled")}
          </p>
          {lm?.baseUrl ? (
            <span className="ml-auto font-mono text-[0.6875rem] subtle">{lm.baseUrl}</span>
          ) : null}
        </div>

        {state === "not_installed" ? (
          <div className="space-y-2.5">
            <p className="text-[0.8125rem] leading-relaxed subtle">{t("setup.llmNotInstalledHint")}</p>
            <Button size="sm" onClick={onRefresh}>
              <RefreshCw size={13} />
              {t("setup.llmRecheck")}
            </Button>
          </div>
        ) : null}

        {state === "stopped" ? (
          <Button
            variant="primary"
            loading={starting}
            onClick={() => {
              setStarting(true);
              void startLmStudio()
                .catch(() => undefined)
                .finally(() => {
                  setStarting(false);
                  onRefresh();
                });
            }}
          >
            <Play size={14} />
            {t("setup.llmStartServer")}
          </Button>
        ) : null}

        {state === "no_model" ? (
          <div className="space-y-3">
            {recommendation?.modelKey ? (
              <div className="rounded-lg border border-accent/35 bg-accent/[0.07] p-3">
                <div className="mb-1 flex flex-wrap items-center gap-2">
                  <Gauge size={14} className="text-accent" />
                  <span className="text-[0.75rem] font-semibold uppercase tracking-wide text-accent">
                    {t("setup.recommended")}
                  </span>
                </div>
                <p className="text-[0.875rem] font-medium">{recommendation.title}</p>
                <p className="mt-0.5 flex flex-wrap gap-x-3 text-[0.75rem] tabular-nums subtle">
                  {recommendation.quant ? <span>{recommendation.quant}</span> : null}
                  {recommendation.contextLength ? (
                    <span>контекст {recommendation.contextLength}</span>
                  ) : null}
                  {recommendation.fileBytes ? <span>{formatBytes(recommendation.fileBytes)}</span> : null}
                </p>
                {hardware?.vramBytes ? (
                  <p className="mt-1 text-[0.75rem] subtle">
                    {t("setup.recommendedWhy", { vram: formatBytes(hardware.vramBytes) })}
                  </p>
                ) : null}
                {recommendation.archVerified === false ? (
                  <p className="mt-1.5 text-[0.75rem] text-warn">{t("setup.archUnverified")}</p>
                ) : null}
                <Button
                  variant="primary"
                  size="sm"
                  className="mt-2.5"
                  loading={requesting}
                  disabled={downloadBusy}
                  onClick={() => startDownload(recommendation.modelKey as string)}
                >
                  <Download size={13} />
                  {t("setup.llmLoadModel")}
                </Button>
                {!progress ? (
                  <p className="mt-2 text-[0.75rem] leading-snug subtle">{t("setup.llmDownloadHint")}</p>
                ) : (
                  <LlmProgress event={progress} onLoad={loadModel} loadingKey={loadingKey} />
                )}
              </div>
            ) : null}

            {chatModels.length ? (
              <div>
                <p className="mb-1 text-[0.6875rem] font-semibold uppercase tracking-wide subtle">
                  {t("setup.llmOnDisk")}
                </p>
                <ul className="space-y-1">
                  {chatModels.slice(0, 8).map((model) => (
                    <li
                      key={model.key}
                      className="flex flex-wrap items-center gap-2 rounded-lg border border-line px-2.5 py-1.5 text-[0.75rem]"
                    >
                      <Package size={13} className="shrink-0 text-muted" />
                      <span className="min-w-0 flex-1 truncate font-mono">{model.key}</span>
                      {model.quantization ? <Badge tone="neutral">{model.quantization}</Badge> : null}
                      {model.sizeBytes ? (
                        <span className="tabular-nums subtle">{formatBytes(model.sizeBytes)}</span>
                      ) : null}
                      <Button
                        size="sm"
                        loading={loadingKey === model.key}
                        disabled={Boolean(loadingKey) && loadingKey !== model.key}
                        onClick={() => loadModel(model.key)}
                      >
                        {t("setup.llmLoad")}
                      </Button>
                    </li>
                  ))}
                </ul>
              </div>
            ) : null}
          </div>
        ) : null}

        {state === "ready" && loaded ? (
          <div className="space-y-2">
            <p className="font-mono text-[0.8125rem]">{loaded.key}</p>
            <p className="flex flex-wrap gap-x-3 text-[0.75rem] tabular-nums subtle">
              {loaded.engine ? <span>{loaded.engine}</span> : null}
              {loaded.loadedContext ? <span>контекст {loaded.loadedContext}</span> : null}
              {loaded.quantization ? <span>{loaded.quantization}</span> : null}
            </p>
            <LmStudioProbe />
          </div>
        ) : null}

        {error ? (
          <div className="mt-3">
            <Banner tone="danger" icon={<CircleAlert size={15} />} title={t("setup.llmDownloadFailed")}>
              <span className="break-words">{error}</span>
            </Banner>
          </div>
        ) : null}
      </div>

      {problems.length ? (
        <ul className="mt-3 space-y-2">
          {problems.map((problem) => (
            <li key={problem.code}>
              <Banner tone="warn" title={problem.message} icon={<CircleAlert size={15} />}>
                {problem.hint}
              </Banner>
            </li>
          ))}
        </ul>
      ) : null}
    </Section>
  );
}

/** Завантаження мовної моделі: байти, потім підйом у пам'ять — одним рядком. */
function LlmProgress({
  event,
  onLoad,
  loadingKey,
}: {
  event: ModelDownloadEvent;
  onLoad: (key: string) => void;
  loadingKey: string | null;
}) {
  const { t } = useTranslation();
  const state = event.state ?? "";
  const percent = event.percent ?? null;

  if (state === "failed" || state === "error") {
    return (
      <div className="mt-2.5">
        <Banner tone="danger" icon={<CircleAlert size={15} />} title={t("setup.llmDownloadFailed")}>
          {event.message ? <span className="break-words">{event.message}</span> : null}
        </Banner>
      </div>
    );
  }
  if (state === "load_failed") {
    return (
      <div className="mt-2.5">
        <Banner
          tone="danger"
          icon={<CircleAlert size={15} />}
          title={t("setup.llmLoadFailed")}
          action={
            event.loadedKey ? (
              <Button
                size="sm"
                loading={loadingKey === event.loadedKey}
                onClick={() => onLoad(event.loadedKey as string)}
              >
                {t("setup.llmLoad")}
              </Button>
            ) : undefined
          }
        >
          {event.message}
        </Banner>
      </div>
    );
  }
  if (state === "downloaded") {
    return (
      <div className="mt-2.5">
        <Banner tone="accent" title={t("setup.llmDownloaded")}>
          {event.message}
        </Banner>
      </div>
    );
  }

  const label =
    state === "loading"
      ? t("setup.llmLoading")
      : state === "loaded"
        ? t("setup.llmLoaded")
        : state === "paused"
          ? t("setup.llmPaused")
          : state === "completed" || state === "already_downloaded"
            ? t("setup.llmDownloaded")
            : t("setup.llmDownloading");

  return (
    <div className="mt-2.5">
      <Progress
        value={(percent ?? 0) / 100}
        indeterminate={state === "loading" || (percent == null && state !== "loaded")}
        tone={state === "loaded" ? "ok" : state === "paused" ? "warn" : "accent"}
      />
      <p className="mt-1 flex flex-wrap gap-x-3 text-[0.6875rem] tabular-nums subtle">
        <span>{label}</span>
        {percent != null && state === "downloading" ? <span>{Math.floor(percent)} %</span> : null}
        {event.totalBytes && state === "downloading" ? (
          <span>
            {t("setup.modelsProgress", {
              done: formatBytes(event.downloadedBytes ?? 0),
              total: formatBytes(event.totalBytes),
            })}
          </span>
        ) : null}
      </p>
    </div>
  );
}

/**
 * «Перевірити» — одна кнопка, що економить десяток звернень у підтримку.
 *
 * Виміряти TTFT можна лише реальним ходом генерації, а окремої ручки для
 * цього бекенд не має. Тому перевірка робиться найдешевшим доступним
 * способом: повторним опитуванням `/setup/status`, яке чесно повідомляє
 * стан з'єднання. Число токенів за секунду з'явиться при першому справжньому
 * питанні — і воно показується під кожною відповіддю.
 */
function LmStudioProbe() {
  const { t } = useTranslation();
  const [checking, setChecking] = useState(false);
  const [result, setResult] = useState<string | null>(null);
  const { refetch } = useSetupStatus();

  return (
    <div className="flex flex-wrap items-center gap-2">
      <Button
        size="sm"
        loading={checking}
        onClick={() => {
          setChecking(true);
          const started = performance.now();
          void refetch()
            .then((response) => {
              const elapsed = Math.round(performance.now() - started);
              setResult(
                response.data?.lmstudio.ok
                  ? `Зв'язок є, відповідь за ${elapsed} мс`
                  : "Сервер не відповідає",
              );
            })
            .finally(() => setChecking(false));
        }}
      >
        {checking ? t("setup.llmTesting") : t("setup.llmTest")}
      </Button>
      {result ? <span className="text-[0.75rem] tabular-nums subtle">{result}</span> : null}
      <span className="text-[0.75rem] subtle">
        Швидкість генерації показується під кожною відповіддю.
      </span>
    </div>
  );
}
