import {
  App,
  applyDocumentTheme,
  applyHostStyleVariables,
  type McpUiHostContext,
} from '@modelcontextprotocol/ext-apps';

interface PrComment {
  author: string;
  body: string;
  createdAt?: string | null;
  url?: string | null;
}

interface PrRecord {
  number: number;
  title: string;
  url: string;
  isDraft: boolean;
  mergeable: string;
  baseRefName: string;
  headRefName: string;
  updatedAt?: string | null;
  reviewDecision?: string | null;
  rollupState?: string | null;
  ciPass: number;
  ciFail: number;
  ciPending: number;
  unresolvedThreads: number;
  behindNx2: boolean;
  latestOtherComment?: PrComment | null;
  flags: {
    failing: boolean;
    unresolved: boolean;
    behindOrConflict: boolean;
    ready: boolean;
  };
}

interface GpuTelemetry {
  available: boolean;
  name?: string;
  memoryUsedMib?: number;
  memoryTotalMib?: number;
  memoryUsedGb?: number;
  memoryTotalGb?: number;
  wddmBudgetMib: number;
  wddmBudgetGb: number;
  wddmUsedRatio?: number;
  wddmUsedPct?: number;
  temperatureC?: number;
  powerDrawW?: number;
  powerLimitW?: number;
  utilizationPct?: number;
  error?: string;
}

interface HostTelemetry {
  available: boolean;
  cpuPct?: number;
  ramUsedGb?: number;
  ramTotalGb?: number;
  ramPct?: number;
  diskFreeGb?: number;
  diskTotalGb?: number;
  diskPct?: number;
  pythonCount?: number;
  nodeCount?: number;
  pwshCount?: number;
  error?: string;
}

interface ServiceProbe {
  id: string;
  name: string;
  port: number | null;
  active: boolean;
  freeable: boolean;
  source?: string | null;
}

interface DeckSnapshot {
  tab: 'prs' | 'stack';
  repo: string;
  author: string;
  fetchedAt: string;
  nx2BaseSha?: string | null;
  prError?: string | null;
  prSummary: {
    total: number;
    failingCi: number;
    unresolved: number;
    behindOrConflict: number;
    ready: number;
  };
  prs: PrRecord[];
  gpu: GpuTelemetry;
  host: HostTelemetry;
  services: ServiceProbe[];
}

type FilterKey = 'all' | 'failing' | 'unresolved' | 'behindOrConflict' | 'ready';

const app = new App({ name: 'K3 Command Deck', version: '1.0.0' }, {});

let snapshot: DeckSnapshot | null = null;
let activeTab: 'prs' | 'stack' = 'prs';
let userPinnedTab = false;
let activeFilter: FilterKey = 'all';
let busyAction = false;

const subtitleEl = document.getElementById('deck-subtitle') as HTMLParagraphElement;
const refreshBtn = document.getElementById('btn-refresh') as HTMLButtonElement;
const tabPrsBtn = document.getElementById('tab-prs') as HTMLButtonElement;
const tabStackBtn = document.getElementById('tab-stack') as HTMLButtonElement;
const panelPrs = document.getElementById('panel-prs') as HTMLElement;
const panelStack = document.getElementById('panel-stack') as HTMLElement;
const bannerEl = document.getElementById('status-banner') as HTMLDivElement;
const filtersEl = document.getElementById('pr-filters') as HTMLDivElement;
const prListEl = document.getElementById('pr-list') as HTMLDivElement;
const gpuSectionEl = document.getElementById('gpu-section') as HTMLElement;
const hostSectionEl = document.getElementById('host-section') as HTMLElement;
const servicesSectionEl = document.getElementById('services-section') as HTMLElement;

function applyHostContext(ctx: McpUiHostContext | undefined): void {
  if (!ctx) return;
  if (ctx.theme) {
    applyDocumentTheme(ctx.theme);
  }
  if (ctx.styles?.variables) {
    applyHostStyleVariables(ctx.styles.variables);
  }
}

function setBanner(message: string | null, kind: 'info' | 'success' | 'error' = 'info'): void {
  if (!message) {
    bannerEl.hidden = true;
    bannerEl.textContent = '';
    bannerEl.className = 'status-banner';
    return;
  }
  bannerEl.hidden = false;
  bannerEl.textContent = message;
  bannerEl.className = `status-banner${kind === 'info' ? '' : ` is-${kind}`}`;
}

function setActiveTab(tab: 'prs' | 'stack', fromUser = false): void {
  activeTab = tab;
  if (fromUser) {
    userPinnedTab = true;
  }
  const showPrs = activeTab === 'prs';
  tabPrsBtn.classList.toggle('is-active', showPrs);
  tabStackBtn.classList.toggle('is-active', !showPrs);
  panelPrs.hidden = !showPrs;
  panelStack.hidden = showPrs;
}

function el<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  className?: string,
  text?: string,
): HTMLElementTagNameMap[K] {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

async function openExternalUrl(url: string): Promise<void> {
  if (!url) return;
  try {
    await app.openLink({ url });
  } catch (err) {
    setBanner(`Failed to open link: ${err instanceof Error ? err.message : String(err)}`, 'error');
  }
}

function formatPrContextText(pr: PrRecord): string {
  const lines = [
    `PR #${pr.number}: ${pr.title}`,
    `URL: ${pr.url}`,
    `Branches: ${pr.headRefName} -> ${pr.baseRefName} | Mergeable: ${pr.mergeable}${pr.behindNx2 ? ' (BEHIND nx2)' : ''}`,
    `CI: ${pr.ciPass} pass, ${pr.ciFail} fail, ${pr.ciPending} pending | Unresolved threads: ${pr.unresolvedThreads}`,
  ];
  if (pr.latestOtherComment) {
    lines.push(
      `Latest comment by @${pr.latestOtherComment.author}: ${pr.latestOtherComment.body}`,
    );
  }
  return lines.join('\n');
}

function renderFilters(data: DeckSnapshot): void {
  filtersEl.replaceChildren();
  const s = data.prSummary;
  const defs: Array<{ key: FilterKey; label: string; count: number }> = [
    { key: 'all', label: 'All', count: s.total },
    { key: 'failing', label: 'Failing CI', count: s.failingCi },
    { key: 'unresolved', label: 'Unresolved', count: s.unresolved },
    { key: 'behindOrConflict', label: 'Conflicts/Behind', count: s.behindOrConflict },
    { key: 'ready', label: 'Ready', count: s.ready },
  ];
  for (const d of defs) {
    const btn = el(
      'button',
      `chip${activeFilter === d.key ? ' is-active' : ''}`,
      `${d.label} (${d.count})`,
    );
    btn.type = 'button';
    btn.addEventListener('click', () => {
      activeFilter = d.key;
      if (snapshot) renderPrs(snapshot);
    });
    filtersEl.appendChild(btn);
  }
}

function filterPrs(prs: PrRecord[]): PrRecord[] {
  if (activeFilter === 'all') return prs;
  const flag = activeFilter;
  return prs.filter((pr) => pr.flags[flag]);
}

function renderPrs(data: DeckSnapshot): void {
  renderFilters(data);
  prListEl.replaceChildren();

  if (data.prError) {
    const errCard = el('div', 'empty-state', `PR fetch notice: ${data.prError}`);
    prListEl.appendChild(errCard);
  }

  const visible = filterPrs(data.prs);
  if (visible.length === 0) {
    prListEl.appendChild(
      el(
        'div',
        'empty-state',
        data.prs.length === 0 ? 'No open PRs found.' : 'No PRs match the active filter.',
      ),
    );
    return;
  }

  const caps = app.getHostCapabilities();
  const canAttachPill = Boolean(caps?.updateModelContext);
  const canAskAgent = Boolean(caps?.message);

  for (const pr of visible) {
    const card = el('article', 'pr-card');

    const head = el('div', 'pr-head');
    const titleWrap = el('div');
    const titleBtn = el('button', 'pr-title-btn', `#${pr.number} ${pr.title}`);
    titleBtn.type = 'button';
    titleBtn.addEventListener('click', () => {
      void openExternalUrl(pr.url);
    });
    const meta = el(
      'div',
      'pr-meta',
      `${pr.headRefName} -> ${pr.baseRefName}${pr.isDraft ? ' [DRAFT]' : ''}`,
    );
    titleWrap.append(titleBtn, meta);
    head.appendChild(titleWrap);

    const pills = el('div', 'pill-row');
    if (pr.ciFail > 0) {
      pills.appendChild(el('span', 'pill is-fail', `CI ${pr.ciFail} fail`));
    } else if (pr.ciPending > 0) {
      pills.appendChild(el('span', 'pill is-warn', `CI ${pr.ciPending} pending`));
    } else {
      pills.appendChild(el('span', 'pill is-pass', `CI ${pr.ciPass} pass`));
    }

    if (pr.unresolvedThreads > 0) {
      pills.appendChild(el('span', 'pill is-warn', `${pr.unresolvedThreads} unresolved`));
    }
    if (pr.behindNx2) {
      pills.appendChild(el('span', 'pill is-fail', 'Behind nx2'));
    }
    if (pr.mergeable === 'CONFLICTING') {
      pills.appendChild(el('span', 'pill is-fail', 'Conflicting'));
    }
    if (pr.flags.ready) {
      pills.appendChild(el('span', 'pill is-pass', 'Ready'));
    }

    card.append(head, pills);

    if (pr.latestOtherComment) {
      const comment = pr.latestOtherComment;
      const box = el('div', 'comment-box');
      const cHead = el('div', 'comment-header');
      cHead.appendChild(el('strong', undefined, `@${comment.author}`));
      if (comment.url) {
        const cLink = el('button', 'link-btn', 'Open comment');
        cLink.type = 'button';
        cLink.addEventListener('click', () => {
          if (comment.url) void openExternalUrl(comment.url);
        });
        cHead.appendChild(cLink);
      }
      box.append(cHead, el('div', undefined, comment.body));
      card.appendChild(box);
    }

    if (canAttachPill || canAskAgent) {
      const actions = el('div', 'pr-actions');
      if (canAttachPill) {
        const attachBtn = el('button', 'btn btn-sm', 'Attach PR Pill');
        attachBtn.type = 'button';
        attachBtn.addEventListener('click', async () => {
          try {
            await app.updateModelContext({
              content: [
                {
                  type: 'text',
                  text: formatPrContextText(pr),
                  _meta: { 'com.google.antigravity/ui': { label: `PR #${pr.number}` } },
                },
              ],
            });
            setBanner(`Attached context pill for PR #${pr.number}.`, 'success');
          } catch (err) {
            setBanner(
              `Failed to attach pill: ${err instanceof Error ? err.message : String(err)}`,
              'error',
            );
          }
        });
        actions.appendChild(attachBtn);
      }

      if (canAskAgent) {
        const askBtn = el('button', 'btn btn-sm btn-primary', 'Ask Agent');
        askBtn.type = 'button';
        askBtn.addEventListener('click', async () => {
          try {
            const prompt = `Inspect PR #${pr.number} (${pr.url}) in ${data.repo}: ${pr.ciFail} failing CI, ${pr.unresolvedThreads} unresolved threads${pr.behindNx2 ? ', behind nx2' : ''}. Summarize next actions.`;
            const res = await app.sendMessage({
              role: 'user',
              content: [{ type: 'text', text: prompt }],
            });
            if (res.isError) {
              setBanner('Host rejected message.', 'error');
            } else {
              setBanner(`Sent PR #${pr.number} prompt to conversation.`, 'success');
            }
          } catch (err) {
            setBanner(
              `Failed to send message: ${err instanceof Error ? err.message : String(err)}`,
              'error',
            );
          }
        });
        actions.appendChild(askBtn);
      }

      card.appendChild(actions);
    }

    prListEl.appendChild(card);
  }
}

function renderGpu(gpu: GpuTelemetry): void {
  gpuSectionEl.replaceChildren();
  const header = el('div', 'section-header');
  header.appendChild(el('h2', 'section-title', gpu.name || 'RTX 5080 GPU Telemetry'));
  if (!gpu.available) {
    gpuSectionEl.append(
      header,
      el('div', 'metric-sub', `GPU telemetry unavailable: ${gpu.error || 'nvidia-smi failed'}`),
    );
    return;
  }

  const pct = Math.min(100, Math.max(0, gpu.wddmUsedPct ?? 0));
  header.appendChild(
    el(
      'span',
      `pill ${pct >= 90 ? 'is-fail' : pct >= 75 ? 'is-warn' : 'is-pass'}`,
      `${gpu.memoryUsedGb ?? 0} / ${gpu.wddmBudgetGb} GB WDDM (${pct}%)`,
    ),
  );

  const track = el('div', 'vram-track');
  const fill = el(
    'div',
    `vram-fill${pct >= 90 ? ' is-danger' : pct >= 75 ? ' is-warn' : ''}`,
  );
  fill.style.width = `${pct}%`;
  track.appendChild(fill);

  const grid = el('div', 'metrics-grid');
  const boxes = [
    ['VRAM Used', `${gpu.memoryUsedMib ?? 0} MiB`, `Total ${gpu.memoryTotalGb ?? 16} GB`],
    ['Temperature', `${gpu.temperatureC ?? 0} °C`, `GPU Util ${gpu.utilizationPct ?? 0}%`],
    ['Power Draw', `${gpu.powerDrawW ?? 0} W`, `Limit ${gpu.powerLimitW ?? 0} W`],
  ];
  for (const [label, value, sub] of boxes) {
    const box = el('div', 'metric-box');
    box.append(
      el('div', 'metric-label', label),
      el('div', 'metric-value', value),
      el('div', 'metric-sub', sub),
    );
    grid.appendChild(box);
  }

  gpuSectionEl.append(header, track, grid);
}

function renderHost(host: HostTelemetry): void {
  hostSectionEl.replaceChildren();
  const header = el('div', 'section-header');
  header.appendChild(el('h2', 'section-title', 'Host Telemetry'));

  const reapBtn = el('button', 'btn btn-sm btn-danger', 'Reap Zombies');
  reapBtn.type = 'button';
  reapBtn.disabled = busyAction;
  reapBtn.addEventListener('click', () => {
    void runAppAction('app_reap_zombies', {});
  });
  header.appendChild(reapBtn);
  hostSectionEl.appendChild(header);

  if (!host.available) {
    hostSectionEl.appendChild(
      el('div', 'metric-sub', `Host telemetry unavailable: ${host.error || 'error'}`),
    );
    return;
  }

  const grid = el('div', 'metrics-grid');
  const cards = [
    ['CPU Load', `${host.cpuPct ?? 0}%`, 'Average processor load'],
    ['RAM Usage', `${host.ramUsedGb ?? 0} / ${host.ramTotalGb ?? 0} GB`, `${host.ramPct ?? 0}% used`],
    ['Disk (C:)', `${host.diskFreeGb ?? 0} GB free`, `of ${host.diskTotalGb ?? 0} GB (${host.diskPct ?? 0}% used)`],
    [
      'Agent Runtimes',
      `${host.pythonCount ?? 0} py / ${host.nodeCount ?? 0} node`,
      `${host.pwshCount ?? 0} PowerShell`,
    ],
  ];
  for (const [label, value, sub] of cards) {
    const box = el('div', 'metric-box');
    box.append(
      el('div', 'metric-label', label),
      el('div', 'metric-value', value),
      el('div', 'metric-sub', sub),
    );
    grid.appendChild(box);
  }
  hostSectionEl.appendChild(grid);
}

function renderServices(services: ServiceProbe[]): void {
  servicesSectionEl.replaceChildren();
  const header = el('div', 'section-header');
  header.appendChild(el('h2', 'section-title', 'Local Stack Ports'));
  servicesSectionEl.appendChild(header);

  const grid = el('div', 'services-grid');
  for (const svc of services) {
    const row = el('div', 'service-row');
    const info = el('div', 'service-info');
    info.appendChild(el('div', 'service-name', svc.name));
    const portLabel = svc.port ? `:${svc.port}${svc.source ? ` (${svc.source})` : ''}` : 'No port file';
    info.appendChild(el('div', 'service-port', portLabel));

    const right = el('div', 'pill-row');
    right.appendChild(
      el('span', `pill ${svc.active ? 'is-pass' : ''}`, svc.active ? 'ONLINE' : 'OFFLINE'),
    );

    if (svc.freeable && svc.active && svc.port) {
      const freeBtn = el('button', 'btn btn-sm btn-danger', 'Free Port');
      freeBtn.type = 'button';
      freeBtn.disabled = busyAction;
      const targetPort = svc.port;
      freeBtn.addEventListener('click', () => {
        void runAppAction('app_free_port', { port: targetPort });
      });
      right.appendChild(freeBtn);
    }

    row.append(info, right);
    grid.appendChild(row);
  }
  servicesSectionEl.appendChild(grid);
}

function renderSnapshot(data: DeckSnapshot): void {
  snapshot = data;
  if (!userPinnedTab && (data.tab === 'prs' || data.tab === 'stack')) {
    setActiveTab(data.tab, false);
  }
  subtitleEl.textContent = `${data.repo} (@${data.author}) • ${data.fetchedAt}`;
  renderPrs(data);
  renderGpu(data.gpu);
  renderHost(data.host);
  renderServices(data.services);
}

async function refreshDeck(): Promise<void> {
  if (busyAction) return;
  busyAction = true;
  refreshBtn.disabled = true;
  if (snapshot) {
    renderHost(snapshot.host);
    renderServices(snapshot.services);
  }
  setBanner('Refreshing Command Deck...', 'info');
  try {
    const res = await app.callServerTool({
      name: 'app_refresh_deck',
      arguments: {
        repo: snapshot?.repo || 'zortos293/Lichii',
        author: snapshot?.author || 'Fandry96',
        tab: activeTab,
      },
    });
    if (res.isError) {
      const errText = res.content?.find((c) => c.type === 'text')?.text || 'Refresh failed.';
      setBanner(errText, 'error');
      return;
    }
    if (res.structuredContent) {
      busyAction = false;
      renderSnapshot(res.structuredContent as unknown as DeckSnapshot);
      setBanner('Snapshot refreshed.', 'success');
    }
  } catch (err) {
    setBanner(`Refresh error: ${err instanceof Error ? err.message : String(err)}`, 'error');
  } finally {
    busyAction = false;
    refreshBtn.disabled = false;
    if (snapshot) {
      renderHost(snapshot.host);
      renderServices(snapshot.services);
    }
  }
}

async function runAppAction(toolName: string, args: Record<string, unknown>): Promise<void> {
  if (busyAction) return;
  busyAction = true;
  refreshBtn.disabled = true;
  try {
    const res = await app.callServerTool({ name: toolName, arguments: args });
    const msg = res.content?.find((c) => c.type === 'text')?.text || `${toolName} completed.`;
    setBanner(msg, res.isError ? 'error' : 'success');
    if (!res.isError) {
      busyAction = false;
      await refreshDeck();
    }
  } catch (err) {
    setBanner(`Action error: ${err instanceof Error ? err.message : String(err)}`, 'error');
  } finally {
    busyAction = false;
    refreshBtn.disabled = false;
    if (snapshot) {
      renderHost(snapshot.host);
      renderServices(snapshot.services);
    }
  }
}

tabPrsBtn.addEventListener('click', () => setActiveTab('prs', true));
tabStackBtn.addEventListener('click', () => setActiveTab('stack', true));
refreshBtn.addEventListener('click', () => {
  void refreshDeck();
});

app.ontoolinput = (params) => {
  const args = params.arguments as Record<string, unknown> | undefined;
  if (args?.tab === 'stack' || args?.tab === 'prs') {
    setActiveTab(args.tab, false);
  }
  subtitleEl.textContent = 'Loading telemetry...';
};

app.ontoolresult = (result) => {
  if (result.isError) {
    const msg = result.content?.find((c) => c.type === 'text')?.text || 'Tool returned an error.';
    setBanner(msg, 'error');
    return;
  }
  if (result.structuredContent) {
    renderSnapshot(result.structuredContent as unknown as DeckSnapshot);
    setBanner(null);
  }
};

app.onhostcontextchanged = (ctx) => {
  applyHostContext(ctx);
};

async function init(): Promise<void> {
  await app.connect();
  applyHostContext(app.getHostContext());
  if (snapshot) {
    renderSnapshot(snapshot);
  }
}

void init();
