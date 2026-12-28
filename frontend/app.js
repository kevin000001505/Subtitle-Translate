/* ============================================================
   Subtitle Library — frontend
   Sections:
     1. CONFIG & STATE
     2. API client
     3. Preferences (localStorage)
     4. Pickers (server, language, model, operation)
     5. Library grid
     5a. Title subtitle rows, and a title this app cannot reach
     5b. Benchmark candidates
     5c. Benchmark runs
     6. Selection
     7. Title panel
     8. Running jobs
     9. Jobs panel
    10. Utilities
    11. Init
   ============================================================ */

// 1. CONFIG & STATE ────────────────────────────────────────────
const API_BASE = '/api';

// What a sync job's row calls each reference it can align against.
const SYNC_REFERENCE = { auto: 'the best reference', srt: 'the English subtitle', audio: 'the audio' };

// The ops the toolbar offers: the label on its button, and the one line it adds to
// a job row. A job row whose op is not in this table is history: see renderJobs.
// A translate job names the languages it goes between once it knows them: the source language is
// empty until the job has found its source subtitle, which for a job that extracts or downloads
// one is minutes after the row appeared, so until then the row says only where it is going.
const OPS = {
    translate: { label: 'Translate', meta: (j) => `${j.source_lang ? `${j.source_lang} → ${j.target_lang}` : `to ${j.target_lang}`} with ${j.model}` },
    clean: { label: 'Clean up', meta: (j) => `keep only ${j.target_lang}` },
    sync: { label: 'Sync', meta: (j) => `${j.target_lang} against ${SYNC_REFERENCE[j.params.priority] || j.params.priority}` },
    benchmark: { label: 'Benchmark', meta: (j) => `to ${j.target_lang} with ${j.model}` },
};

// What a job row says about where the work came from (GLOSSARY: Job origin). Every job is in one
// list whoever asked for it, so the list has to say which: work this page queued, and work that
// arrived on its own through /translate, which today is Bazarr's post-processing hook.
const ORIGINS = {
    library: { label: 'Library', title: 'Queued from this page' },
    api: { label: 'API', title: 'Posted to /translate — Bazarr’s post-processing hook does this' },
    seerr: { label: 'Seerr', title: 'Asked for by a Seerr user' },
};

// The ops a finished job can be queued again as. A benchmark job belongs to its run, which is
// started again as a run, so its row offers no Rerun (the backend refuses one).
const RERUNNABLE_OPS = ['translate', 'sync', 'convert', 'clean'];

function ordinal(n) {
    const tens = n % 100;
    if (tens >= 11 && tens <= 13) return `${n}th`;
    return `${n}${['th', 'st', 'nd', 'rd'][n % 10] || 'th'}`;
}

const STATUS_LABEL = {
    done: 'Done', partial: 'Partial', missing: 'Missing',
    running: 'Running', unavailable: 'No file', unmapped: 'Path not mapped',
};
const SOURCE_LANG = 'en';
// Which badges each status filter chip shows. A show part way done still has episodes to translate,
// so it counts as missing.
const STATUS_GROUPS = { missing: ['missing', 'partial'], running: ['running'], done: ['done'] };

// What every tab says when there is no media server to ask: it names the one
// setting that configures one.
const NO_MEDIA_SERVER = 'No media server configured. Set JELLYFIN_URL in .env and restart the backend.';

// What the Benchmark tab says about the naming it matched for one side of a pair.
// A naming no alias recognises, and one that says Chinese without saying which
// Chinese, are shown rather than resolved by guesswork: scoring Traditional output
// against a Simplified reference looks exactly like a bad model.
const NAMING_NOTE = {
    ambiguous: 'cannot tell Traditional from Simplified',
    unrecognised: 'no alias recognises this naming',
};

// What a registered case says about the reference file it was snapshotted from.
// The case always holds its own copy, so none of these stops it being run: they
// say whether a score taken today is comparable with one taken months ago.
const REFERENCE_NOTE = {
    changed: 'the file on disk is no longer this text',
    missing: 'the file on disk is gone',
    unchecked: 'not checked since it was registered',
};

// Why a candidate could not become a case. Coverage is reported with its own
// number, so it is not in here.
const SKIP_REASON = {
    'no pair': 'has a subtitle in only one of the two languages',
    'no file': 'has no video file',
    unreadable: 'the media server lists a subtitle that is not on disk',
};

const state = {
    config: null,
    server: null,
    lang: 'zh-TW',
    op: 'translate',
    localModels: [],            // what llama-swap serves, for the language checker's own picker
    sourceLang: SOURCE_LANG,    // benchmark only: the language a pair is scored from
    kind: 'all',
    status: 'all',              // the status filter: all, or a key of STATUS_GROUPS
    query: '',
    titles: [],
    selection: new Map(),       // key -> { kind, id, show_id?, label }
    cases: new Map(),           // benchmark only: case id -> title, the cases a run would take
    benchmarkModels: new Map(), // benchmark only: "backend|model" -> { backend, model }
    panel: null,                // the title open in the panel
    expandedEpisodes: new Set(),   // the episodes whose subtitle rows the show panel is showing (#84)
    activeJobs: 0,
};

const $ = id => document.getElementById(id);

// 2. API client ────────────────────────────────────────────────
async function api(path, options = {}) {
    const res = await fetch(`${API_BASE}${path}`, {
        headers: { 'Content-Type': 'application/json' },
        ...options,
    });
    const body = await res.json().catch(() => ({}));
    if (!res.ok) {
        const detail = Array.isArray(body.detail) ? body.detail.map(d => d.msg).join('; ') : body.detail;
        throw new Error(detail || `HTTP ${res.status}`);
    }
    return body;
}

// 3. Preferences ───────────────────────────────────────────────
const prefs = {
    get(key, fallback) {
        try { return localStorage.getItem(`subtitle-library.${key}`) ?? fallback; } catch { return fallback; }
    },
    set(key, value) {
        try { localStorage.setItem(`subtitle-library.${key}`, value); } catch { /* private mode */ }
    },
};

// 4. Pickers ───────────────────────────────────────────────────
function renderServerTabs() {
    const tabs = $('server-tabs');
    const servers = state.config.servers;
    tabs.classList.toggle('hidden', servers.length < 2);
    tabs.innerHTML = '';
    for (const s of servers) {
        const b = el('button', { textContent: s.label, className: s.name === state.server ? 'active' : '' });
        b.onclick = () => {
            if (s.name === state.server) return;
            state.server = s.name;
            prefs.set('server', s.name);
            state.selection.clear();
            updateRunButton();
            renderServerTabs();
            if (state.op === 'benchmark') loadCandidates();
            else loadLibrary();
        };
        tabs.append(b);
    }
}

function renderLanguages() {
    const select = $('lang');
    select.innerHTML = '';
    for (const l of state.config.languages) {
        select.append(el('option', { value: l.code, textContent: `${l.name} (${l.code})` }));
    }
    select.value = state.lang;
    select.onchange = () => {
        state.lang = select.value;
        updateRunButton();
        // The target language is the one control both tabs share, so the tab in
        // front is the one that reloads: the grid would otherwise take back the
        // state line the candidate list is using.
        if (state.op === 'benchmark') loadCandidates();
        else loadLibrary();
    };

    // The source language is data on the Benchmark tab only: a translate job always
    // translates the English source.
    const source = $('source-lang');
    source.innerHTML = '';
    for (const l of state.config.languages) {
        source.append(el('option', { value: l.code, textContent: `${l.name} (${l.code})` }));
    }
    source.value = state.sourceLang;
    source.onchange = () => {
        state.sourceLang = source.value;
        prefs.set('source_lang', source.value);
        loadCandidates();
    };
}

async function loadModels() {
    const select = $('model');
    const note = $('model-note');
    select.innerHTML = '<option>Loading models…</option>';
    let body;
    try {
        body = await api('/models');
    } catch (e) {
        body = { local: [], local_error: e.message, gemini: null };
    }
    state.localModels = body.local;
    select.innerHTML = '';
    if (body.local.length) {
        const group = el('optgroup', { label: 'Local (llama-swap)' });
        for (const m of body.local) {
            group.append(el('option', {
                value: `llama-swap|${m.id}`,
                textContent: m.loaded ? `${m.name} ● loaded` : m.name,
            }));
        }
        select.append(group);
    }
    if (body.gemini) {
        const group = el('optgroup', { label: 'Cloud' });
        group.append(el('option', { value: `gemini|${body.gemini.id}`, textContent: body.gemini.name }));
        select.append(group);
    }
    if (!select.options.length) {
        select.append(el('option', { value: '', textContent: 'No model available' }));
    }
    note.classList.toggle('hidden', !body.local_error);
    note.textContent = body.local_error ? `Local models unavailable: ${body.local_error}` : '';

    // Last pick, else the configured default, else any TranslateGemma model, else the first.
    const values = [...select.options].map(o => o.value).filter(Boolean);
    const preferred = [prefs.get('model', ''), `llama-swap|${state.config.default_model}`,
                       values.find(v => /translategemma/i.test(v))];
    select.value = preferred.find(v => v && values.includes(v)) || values[0] || '';
    select.onchange = () => {
        prefs.set('model', select.value);
        updateRunButton();
    };
    renderBenchmarkModels(body, select.value);
    updateRunButton();
    updateBenchmarkButton();
}

async function loadSettings() {
    const input = $('parallel');
    const show = settings => {
        input.max = settings.max_local_parallel_requests;
        input.value = settings.local_parallel_requests;
        input.dataset.saved = settings.local_parallel_requests;
    };
    try {
        show(await api('/settings'));
    } catch (e) {
        input.disabled = true;
        return;
    }
    input.onchange = async () => {
        const value = Number(input.value);
        if (!Number.isInteger(value) || value < 1 || value > Number(input.max)) {
            input.value = input.dataset.saved;
            toast(`Pick a whole number from 1 to ${input.max}`);
            return;
        }
        try {
            show(await api('/settings', { method: 'PUT', body: JSON.stringify({ local_parallel_requests: value }) }));
            toast(`The local model now gets at most ${value} request${value === 1 ? '' : 's'} at once`);
        } catch (e) {
            input.value = input.dataset.saved;
            toast(`Could not change it: ${e.message}`);
        }
    };
}

// The language checker a clean job asks about a subtitle its own rules cannot place.
async function openSettings() {
    let settings;
    try {
        settings = await api('/settings');
    } catch (e) {
        toast(`Could not read the settings: ${e.message}`);
        return;
    }
    $('checker').value = settings.language_checker;
    // TranslateGemma only translates, so it is not offered. The saved model always is, even while
    // llama-swap is not answering or no longer lists it.
    const ids = state.localModels.map(m => m.id).filter(id => !(/translate/i.test(id) && /gemma/i.test(id)));
    if (!ids.includes(settings.language_check_model)) ids.unshift(settings.language_check_model);
    const select = $('check-model');
    select.innerHTML = '';
    for (const id of ids) select.append(el('option', { value: id, textContent: id }));
    select.value = settings.language_check_model;
    $('jev-key').value = '';
    $('jev-key').placeholder = settings.typesafe_api_key_set ? 'Saved. Type a new key to replace it' : 'Paste your key';
    showCheckerFields();
    $('settings-dialog').showModal();
}

function showCheckerFields() {
    const jev = $('checker').value === 'jev';
    $('jev-field').classList.toggle('hidden', !jev);
    $('check-model-field').classList.toggle('hidden', jev);
}

async function saveSettings() {
    const body = { language_checker: $('checker').value };
    if (body.language_checker === 'jev') {
        // An empty box means the saved key stays: the page is never told what it is.
        const key = $('jev-key').value.trim();
        if (key) body.typesafe_api_key = key;
    } else {
        body.language_check_model = $('check-model').value;
    }
    try {
        await api('/settings', { method: 'PUT', body: JSON.stringify(body) });
        $('jev-key').value = '';
        $('settings-dialog').close();
        toast('Settings saved');
    } catch (e) {
        toast(`Could not save: ${e.message}`);
    }
}

function renderBenchmarkModels(body, fallbackKey) {
    // The Benchmark tab compares several models in one run, so it gets a multi-select
    // picker while Translate keeps its single select.
    const box = $('benchmark-models');
    box.innerHTML = '';
    const available = [
        ...body.local.map(m => ({ backend: 'llama-swap', model: m.id,
                                  label: m.loaded ? `${m.name} ●` : m.name })),
        ...(body.gemini ? [{ backend: 'gemini', model: body.gemini.id, label: body.gemini.name }] : []),
    ];
    state.benchmarkModels.clear();
    if (!available.length) {
        box.append(el('span', { className: 'muted', textContent: 'No model available' }));
        return;
    }
    let saved = [];
    try {
        const parsed = JSON.parse(prefs.get('benchmark_models', '[]'));
        if (Array.isArray(parsed)) saved = parsed;
    } catch { saved = []; }
    const keys = new Set(available.map(m => `${m.backend}|${m.model}`));
    const initial = new Set(saved.filter(k => keys.has(k)));
    if (!initial.size && fallbackKey && keys.has(fallbackKey)) initial.add(fallbackKey);
    if (!initial.size) initial.add(`${available[0].backend}|${available[0].model}`);
    for (const m of available) {
        const key = `${m.backend}|${m.model}`;
        const picked = initial.has(key);
        if (picked) state.benchmarkModels.set(key, { backend: m.backend, model: m.model });
        const check = el('input', { type: 'checkbox', checked: picked });
        check.onchange = () => {
            if (check.checked) state.benchmarkModels.set(key, { backend: m.backend, model: m.model });
            else state.benchmarkModels.delete(key);
            prefs.set('benchmark_models', JSON.stringify([...state.benchmarkModels.keys()]));
            updateBenchmarkButton();
        };
        box.append(el('label', { className: 'model-pick' }, check, el('span', { textContent: m.label })));
    }
}

function setOp(op) {
    const leavingBenchmark = state.op === 'benchmark' && op !== 'benchmark';
    state.op = op;
    for (const b of document.querySelectorAll('#op-tabs .op')) {
        b.classList.toggle('active', b.dataset.op === op);
        for (const node of document.querySelectorAll(`.op-${b.dataset.op}`)) {
            node.classList.toggle('hidden', b.dataset.op !== op);
        }
    }
    const benchmarking = op === 'benchmark';
    // A clean job translates a title that has no Traditional Chinese yet, so it needs the model too,
    // and it only ever keeps the one language, so it offers no other.
    $('model-field').classList.toggle('hidden', op !== 'translate' && op !== 'clean');
    $('lang-field').classList.toggle('hidden', op === 'clean');
    if (op === 'clean' && state.lang !== state.config.default_lang) {
        state.lang = $('lang').value = state.config.default_lang;
        if (!leavingBenchmark) loadLibrary();
    }
    // Only translating and benchmarking send requests to a model.
    $('parallel-field').classList.toggle('hidden', op === 'sync');
    $('run-row').classList.toggle('hidden', benchmarking);
    $('grid').classList.toggle('hidden', benchmarking);
    $('benchmark').classList.toggle('hidden', !benchmarking);
    // Search, the kind filter and reload belong to the grid, and the candidate
    // list is not it. They come back with the grid.
    for (const id of ['search', 'kind-filter', 'status-filter', 'reload']) {
        $(id).classList.toggle('hidden', benchmarking);
    }
    updateRunButton();
    // The grid and the candidate list share the one state line, so whichever is in
    // front writes it: loadCandidates for the list, the library's own load for the grid.
    if (benchmarking) {
        $('library-state').classList.add('hidden');
        loadCandidates();
        loadCases();
        loadRuns();
    } else if (leavingBenchmark) {
        loadLibrary();
    }
}

// 5. Library grid ──────────────────────────────────────────────
async function loadLibrary(refresh = false) {
    const status = $('library-state');
    if (!state.server) {
        status.textContent = NO_MEDIA_SERVER;
        status.classList.remove('hidden');
        $('grid').innerHTML = '';
        return;
    }
    status.textContent = 'Loading library…';
    status.classList.remove('hidden');
    try {
        const body = await api(`/library/${state.server}?lang=${encodeURIComponent(state.lang)}${refresh ? '&refresh=true' : ''}`);
        state.titles = body.titles;
        // Forget the cards of titles the library no longer lists, so the cache holds one library.
        const keep = new Set(body.titles.map(t => `${state.server}|${selectionKey(t.kind, t.id)}`));
        for (const key of [...cardCache.keys()]) if (!keep.has(key)) cardCache.delete(key);
        renderGrid();
    } catch (e) {
        state.titles = [];
        $('grid').innerHTML = '';
        status.textContent = `Could not load the library: ${e.message}`;
    }
}

// The titles the kind filter and the search let through, before the status filter: what the status
// chips count.
function searchedTitles() {
    const q = state.query.trim().toLowerCase();
    return state.titles.filter(t =>
        (state.kind === 'all' || t.kind === state.kind) && (!q || t.name.toLowerCase().includes(q)));
}

function visibleTitles() {
    const group = STATUS_GROUPS[state.status];
    return searchedTitles().filter(t => !group || group.includes(t.status));
}

function renderStatusCounts(searched) {
    for (const chip of document.querySelectorAll('#status-filter .chip')) {
        const group = STATUS_GROUPS[chip.dataset.status];
        if (!group) continue;
        const label = chip.dataset.label || (chip.dataset.label = chip.textContent);
        const n = searched.filter(t => group.includes(t.status)).length;
        chip.textContent = n ? `${label} ${n}` : label;
    }
}

function badgeText(t) {
    if (t.kind === 'show' && (t.status === 'partial' || t.status === 'done')) return `${t.done}/${t.total}`;
    return STATUS_LABEL[t.status] || t.status;
}

// Cards already built, by server and title, with the answer each was built from. A library reload
// (every finished job asks for one) and every keystroke in the search used to rebuild every card,
// poster image included; a card whose title answers exactly as before is now put back as it is, so
// its poster does not load again and the grid does not flash.
const cardCache = new Map();   // "server|key" -> { sig, node }

function cardFor(t) {
    const key = `${state.server}|${selectionKey(t.kind, t.id)}`;
    const sig = JSON.stringify(t);
    const hit = cardCache.get(key);
    if (hit && hit.sig === sig) return hit.node;
    const node = card(t);
    cardCache.set(key, { sig, node });
    return node;
}

function renderGrid() {
    const grid = $('grid');
    const searched = searchedTitles();
    const titles = visibleTitles();
    const status = $('library-state');
    status.classList.toggle('hidden', titles.length > 0);
    status.textContent = state.titles.length ? 'No titles match.' : 'This library is empty.';
    renderStatusCounts(searched);
    grid.innerHTML = '';
    for (const t of titles) grid.append(cardFor(t));
    paintSelection();
}

// Select every title the grid shows that has a file to work on: with the status filter on Missing,
// one press selects everything still to translate.
function selectShown() {
    selectMany(visibleTitles().filter(t => !unreachable(t))
        .map(t => ({ kind: t.kind, id: t.id, label: t.name })), true);
}

function card(t) {
    const key = selectionKey(t.kind, t.id);
    const node = el('article', { className: `card ${unreachable(t) ? 'unavailable' : ''}` });
    node.dataset.key = key;
    node.dataset.name = t.name;
    // Why this card has nothing to select, in the badge's own words. Empty when it has a live tick box.
    node.dataset.reason = unreachable(t) ? (STATUS_LABEL[t.status] || t.status) : '';

    const wrap = el('div', { className: 'poster-wrap' });
    const img = el('img', { className: 'poster', loading: 'lazy', alt: '', src: `${API_BASE}${t.poster}` });
    img.onerror = () => { img.remove(); wrap.prepend(el('div', { className: 'poster-fallback', textContent: t.name })); };
    // The tick box is the card's only select target, and an unreachable title has nothing to select.
    const tick = el('button', { type: 'button', className: 'select-box', title: 'Select', disabled: unreachable(t) });
    wrap.append(
        img,
        el('span', { className: `badge ${t.status}`, textContent: badgeText(t) }),
        tick,
        el('span', { className: 'kind-tag', textContent: t.kind === 'show' ? 'Series' : 'Movie' }),
    );
    node.append(wrap, el('div', { className: 'card-body' },
        el('div', { className: 'card-title', textContent: t.name, title: t.name }),
        el('div', { className: 'card-meta', textContent: [t.year, t.kind === 'show' && t.total ? `${t.total} episode${t.total === 1 ? '' : 's'}` : ''].filter(Boolean).join(' · ') }),
    ));

    tick.onclick = (e) => {
        e.stopPropagation();          // ticking selects; it never opens the panel
        toggleSelection({ kind: t.kind, id: t.id, label: t.name });
    };
    // Clicking the card itself opens the title's panel, so a click cannot queue work by accident.
    // It does that for a title this app cannot reach too: the panel is where such a title explains
    // itself (#85), and it stays open until the operator closes it.
    node.onclick = () => openPanel(t);
    // Opening a panel was once a button a keyboard user could reach; the card's click is now the
    // only way in, so the card carries that gesture too. The tick box stays a control of its own.
    node.tabIndex = 0;
    node.onkeydown = (e) => {
        if (e.target !== node) return;                    // the tick box answers its own Enter and Space
        if (e.key !== 'Enter' && e.key !== ' ') return;
        e.preventDefault();                               // Space must not scroll the grid away
        openPanel(t);
    };
    return node;
}

function unreachable(t) { return t.status === 'unavailable' || t.status === 'unmapped'; }

// The setting that decides whether this app can reach a title's file. It is the operator's own
// variable in .env, named after the media server it maps (media_servers.py: JELLYFIN_PATH_MAP).
function pathMapVariable() { return `${state.server.toUpperCase()}_PATH_MAP`; }

function unmappedHint(name, serverPath) {
    return `${name}: ${serverPath} is outside ${pathMapVariable()} in .env, so this app can't reach the file`;
}

// 5a. Title subtitle rows, and a title this app cannot reach (#85)
// Such a title used to answer a click with a toast, which is gone in four seconds: an operator could
// not read it at their own pace and could not copy the path out of it. The words now stand in that
// title's own panel, and name the three things an operator needs - why the file is out of reach, the
// path exactly as the media server gave it, and the setting to add it to.
//
// The path is its own element, not part of a sentence, because copying it out is the point.
const PATH_IS_OUTSIDE_THE_MAP = (what) =>
    `This ${what}'s file is outside ${pathMapVariable()}, so this app cannot read its subtitle files.`;
const ADD_THE_PATH = (what) =>
    `Add that path to ${pathMapVariable()} in .env and reload the library.`;
const NO_FILE_AT_ALL = (what) =>
    `This ${what} has no file at all: the media server lists it with no path.`;
const NO_REACHABLE_EPISODE = () =>
    `No episode of this show has a file this app can reach: no rule in ${pathMapVariable()} covers these paths.`;
const NO_EPISODE_HAS_A_FILE = () =>
    'No episode of this show has a file at all: the media server lists them with no path.';

function unreachableWhyRows(what, serverPath) {
    const rows = el('div', { className: 'panel-why' });
    if (serverPath) {
        rows.append(el('p', { textContent: PATH_IS_OUTSIDE_THE_MAP(what) }),
                    el('p', { className: 'panel-path' }, el('code', { textContent: serverPath })),
                    el('p', { textContent: ADD_THE_PATH(what) }));
        return rows;
    }
    rows.append(el('p', { textContent: NO_FILE_AT_ALL(what) }));
    return rows;
}

// What a panel counts, in words an operator can read against the rows under it. The empty case says
// both halves - no file beside it, and nothing inside the video - so an empty list is never ambiguous
// about which of the two it means.
function subtitleInventory(entries) {
    const files = entries.filter(s => !s.embedded).length;
    const tracks = entries.length - files;
    const part = (count, words) => count ? `${count} ${words}${count === 1 ? '' : 's'}` : '';
    const counted = [part(files, 'subtitle file'), part(tracks, 'subtitle track inside the video')];
    if (counted.some(Boolean)) return counted.filter(Boolean).join(' · ');
    return 'no subtitle file beside it, and no subtitle track inside the video';
}

// A badge counts only the file that makes a title done for the toolbar's language (ADR 0007), so a panel can show
// a `missing` badge beside a subtitle it does count as nothing. That reads as a contradiction unless
// the panel says what the badge counts.
function badgeCountsOnly() {
    return el('p', { className: 'panel-note', textContent: `The badge counts only the ${state.lang}.srt beside the video, whoever wrote it.` });
}

// The whole of a movie's panel body: why this app cannot reach the title when it cannot, what the
// media server reported for it, and the rows that say so one by one.
function moviePanelRows(t) {
    const entries = t.subtitles ?? [];              // the library entry already carries them (#80, #81)
    const rows = unreachable(t) ? [unreachableWhyRows('title', t.server_path)] : [];
    rows.push(el('p', { className: 'panel-subtitle-count', textContent: subtitleInventory(entries) }),
              subtitleRows(entries),
              badgeCountsOnly());
    return rows;
}

// The reason a whole show gives for itself when no episode of it has a file this app can reach. Each
// episode row still carries its own path, so the show says only what is true of all of them.
function showWhyRows(show) {
    return el('div', { className: 'panel-why' },
               el('p', { textContent: show.server_path ? NO_REACHABLE_EPISODE() : NO_EPISODE_HAS_A_FILE() }));
}

// The rows themselves.
// What one subtitle of a title says in its panel: the entry the media server reported, the naming
// this service read its language off, and what that naming says about that language. The words are
// the Benchmark tab's own (NAMING_NOTE), so a `.zho.srt` reads the same in both tabs. The row's own
// status is `naming_status`, because `status` is its title's badge and one row carries both.
//
// A naming can carry a word beside its language, and the row shows it as the free text it is: Bazarr
// writes `forced`, `hi` and `sdh`, and a name this service writes for the translation of a subtitle
// held in another format carries that format before the language it wrote. Showing `forced` as a
// language would say a forced subtitle covers only foreign dialogue in another language. The row also
// says when the name is one this service writes for a translation of its own - it says what the name
// is, and not who made the file, because a hand-made file named the same way carries the same mark.
//
// A file Jellyfin listed that carries no naming of this title is still listed, by its filename: an
// `.ass` beside the video, a subtitle under `Subs/`, and `Arrival.srt` - the video's own name with no
// language in it. Leaving any of them out would read as a title that has no such file. A name left
// over from the `(AI)` naming this app used to write carries no naming of the video either -
// `Arrival(AI).zh-TW.srt` begins with `(AI)`, not with `Arrival.` - and the row still lists it by
// its filename.
//
// An entry inside the video (#81) has no file to name, so the row names it by the stream the media
// server probed it at, and says which of the two it is: only a file beside the video is something
// this app could overwrite. Such an entry names a language through the tag the server reported for
// it, so a track with no tag has no naming for a different reason than a file with none. It carries
// no word beside its language and never this app's own mark: a tag is not a name this app wrote.
//
// One row can carry an awaiting scan mark (GLOSSARY, #83): the sidecar a finished translate or
// convert job wrote, which the media server has not listed yet. Its naming and its language read
// exactly as any other row's - it is the same file - and the mark is the only difference, so an open
// panel and the badge beside it cannot disagree about that file. The panel redraws its rows from the
// grid's own entries when a job for the title finishes (openPanel → renderMoviePanel,
// reloadLibraryAndPanel), so a panel never keeps a list the grid has already replaced.
const NO_NAMING_OF_THIS_TITLE = 'no naming of this title';
const NO_LANGUAGE_IN_ITS_TAG = 'no language in its tag';
const IMAGE_SUBTITLE = 'image subtitle';
const MARKER_BESIDE_THE_LANGUAGE = 'a word the name puts beside its language; it names no language';
// What the app's own record says, not what the name looks like (ADR 0007): the row carries this
// only where the `translations` table holds the file's path, so it is a claim about who wrote the
// file and no longer a remark about how it is spelled.
const OWN_TRANSLATION_NAME = "translated by this app";
const AWAITING_SCAN_NOTE = "awaiting the media server's scan";

// The one warning a naming's reading carries, in the Benchmark tab's words and its own class, so a
// panel's row and a candidate pair's side cannot drift into two vocabularies. A naming that reads
// as matched carries none.
function namingChip(namingStatus) {
    const note = NAMING_NOTE[namingStatus];
    return note ? el('span', { className: `chip-warn ${namingStatus}`, textContent: note }) : null;
}

function subtitleRow(s) {
    // The backend path is the row's title, not its text: a panel wants the file name, and the full
    // path only when a mount or a path map looks wrong. A track inside the video has no path at all.
    const row = el('div', { className: `subtitle-row ${s.naming_status}${s.embedded ? ' embedded' : ''}`,
                            title: s.path || '' });
    row.append(el('span', { className: 'subtitle-kind', textContent: s.embedded ? 'inside the video' : 'file' }));
    row.append(el('span', { className: 'subtitle-name', textContent: s.embedded ? s.label : s.filename }));
    if (s.image) row.append(el('span', { className: 'chip-warn image', textContent: IMAGE_SUBTITLE }));
    if (s.naming) {
        row.append(el('code', { className: 'subtitle-naming', textContent: s.naming }));
        if (s.marker) row.append(el('code', { className: 'subtitle-marker', textContent: s.marker,
                                             title: MARKER_BESIDE_THE_LANGUAGE }));
    } else {
        row.append(el('span', { className: 'chip-warn unrecognised',
            textContent: s.embedded ? NO_LANGUAGE_IN_ITS_TAG : NO_NAMING_OF_THIS_TITLE }));
    }
    if (s.langs.length) row.append(el('span', { className: 'subtitle-langs', textContent: s.langs.join(' / ') }));
    // The note explains a naming the row could show, and the chip above already explains a row with
    // no naming to show: one row says each thing once.
    if (s.naming) {
        const chip = namingChip(s.naming_status);
        if (chip) row.append(chip);
    }
    if (s.awaiting_scan) row.append(el('span', { className: 'chip-warn awaiting', textContent: AWAITING_SCAN_NOTE }));
    if (s.ai) row.append(el('span', { className: 'subtitle-ai', textContent: OWN_TRANSLATION_NAME }));
    if (s.title) row.append(el('span', { className: 'subtitle-track-title', textContent: s.title }));
    return row;
}

function subtitleRows(subtitles) {
    // The panel's rows, in the order the backend answered them, whatever the toolbar's language:
    // the list is a fact about the folder and about the job queue, and the badge beside it is neither.
    const rows = el('div', { className: 'subtitle-rows' });
    for (const s of subtitles) rows.append(subtitleRow(s));
    return rows;
}

// 5b. Benchmark candidates ────────────────────────────────────
let candidateRequestId = 0;

async function loadCandidates() {
    const reqId = ++candidateRequestId;
    const status = $('benchmark-state');
    const list = $('candidates');
    status.classList.remove('hidden');
    list.innerHTML = '';
    if (!state.server) {
        status.textContent = NO_MEDIA_SERVER;
        return;
    }
    if (state.sourceLang === state.lang) {
        status.textContent = 'Pick two different languages: a benchmark scores a translation against a human one.';
        return;
    }
    status.textContent = 'Looking for titles with both subtitles…';
    const query = new URLSearchParams({ server: state.server, source_lang: state.sourceLang,
                                        target_lang: state.lang });
    try {
        const body = await api(`/benchmark/candidates?${query}`);
        if (reqId !== candidateRequestId) return;
        renderCandidates(body.candidates);
    } catch (e) {
        if (reqId !== candidateRequestId) return;
        status.textContent = `Could not look for candidates: ${e.message}`;
    }
}

async function registerCandidate(candidate, button) {
    // One row, one candidate: the list names each episode separately, because each
    // holds its own dialogue. Registering a whole show in one call is in the API
    // (kind: "show") and has no control here yet.
    button.disabled = true;
    try {
        const body = await api('/benchmark/cases', {
            method: 'POST',
            body: JSON.stringify({ server: state.server, kind: candidate.kind, id: candidate.id,
                                   source_lang: state.sourceLang, target_lang: state.lang }),
        });
        toast(registrationOutcome(body));
        loadCases();
    } catch (e) {
        toast(`Could not register: ${e.message}`);
    } finally {
        button.disabled = false;
    }
}

function registrationOutcome(body) {
    // The number alone would hide a refusal, and a refusal is the whole reason
    // coverage is measured: it is named with the coverage found.
    const lines = body.created.map(c => `${c.title}: registered, ${percent(c.coverage)} covered`);
    for (const r of body.refused) {
        lines.push(`${r.title}: refused, only ${percent(r.coverage)} of it covered` +
                   ` (${percent(body.threshold)} needed)`);
    }
    for (const s of body.skipped) lines.push(`${s.title}: ${SKIP_REASON[s.reason] || s.reason}`);
    return lines.join(' · ') || 'Nothing to register';
}

async function loadCases() {
    const status = $('cases-state');
    try {
        renderCases((await api('/benchmark/cases')).cases);
    } catch (e) {
        status.classList.remove('hidden');
        status.textContent = `Could not read the test cases: ${e.message}`;
    }
}

async function checkReferences() {
    // Reading the files is an action, never a page load: the button is the action.
    const button = $('check-references');
    button.disabled = true;
    try {
        const cases = (await api('/benchmark/cases/check', { method: 'POST' })).cases;
        renderCases(cases);
        const moved = cases.filter(c => c.reference.status !== 'matched');
        toast(moved.length ? `${moved.length} reference(s) no longer match their snapshot`
                           : 'Every reference still matches its snapshot');
    } catch (e) {
        toast(`Could not check the references: ${e.message}`);
    } finally {
        button.disabled = false;
    }
}

async function removeCase(id) {
    try {
        await api(`/benchmark/cases/${id}`, { method: 'DELETE' });
        loadCases();
    } catch (e) {
        toast(`Could not remove the case: ${e.message}`);
    }
}

function renderCases(cases) {
    const status = $('cases-state');
    const list = $('cases');
    list.innerHTML = '';
    status.classList.toggle('hidden', cases.length > 0);
    // A case that has been removed cannot be run, so it leaves the selection with it.
    const registered = new Set(cases.map(c => c.id));
    for (const id of [...state.cases.keys()]) if (!registered.has(id)) state.cases.delete(id);
    updateBenchmarkButton();
    if (!cases.length) {
        status.textContent = 'No test case registered yet. Register a candidate above.';
        return;
    }
    for (const c of cases) {
        const row = el('li', { className: 'candidate' });
        const pick = el('input', { type: 'checkbox', checked: state.cases.has(c.id) });
        pick.onchange = () => {
            if (pick.checked) state.cases.set(c.id, c.title); else state.cases.delete(c.id);
            updateBenchmarkButton();
        };
        row.append(el('label', { className: 'candidate-name' }, pick,
                      el('span', { textContent: ` ${c.title}` })));
        const detail = el('span', { className: 'candidate-naming' });
        detail.append(el('span', { className: 'muted',
                                   textContent: `${c.source_lang}→${c.target_lang} · ` }),
                      el('code', { textContent: c.target_naming }),
                      el('span', { className: 'muted',
                                   textContent: ` ${c.reference.cues} cues · ${percent(c.coverage)} covered` }));
        const note = REFERENCE_NOTE[c.reference.status];
        if (note) detail.append(el('span', { className: `chip-warn ${c.reference.status}`, textContent: note }));
        detail.append(el('button', { className: 'link', textContent: 'Remove',
                                     onclick: () => removeCase(c.id) }));
        row.append(detail);
        list.append(row);
    }
}

function percent(share) { return `${Math.round(share * 100)}%`; }

// 5c. Benchmark runs ──────────────────────────────────────────
function updateBenchmarkButton() {
    const button = $('run-benchmark');
    const cases = state.cases.size;
    const models = state.benchmarkModels.size;
    const parts = [
        cases ? `${cases} test case${cases === 1 ? '' : 's'}` : '',
        models ? `${models} model${models === 1 ? '' : 's'}` : 'no model selected',
    ].filter(Boolean);
    $('case-selection').textContent = cases ? `Selected: ${parts.join(' · ')}` : 'No test case selected';
    button.disabled = !cases || !models;
    button.textContent = cases ? `Benchmark ${cases} selected` : 'Benchmark';
}

async function runBenchmark() {
    const models = [...state.benchmarkModels.values()];
    if (!models.length) return;
    const button = $('run-benchmark');
    button.disabled = true;
    try {
        const body = await api('/benchmark/runs', {
            method: 'POST',
            body: JSON.stringify({ cases: [...state.cases.keys()], models,
                                   size: Number($('sample-size').value) || undefined }),
        });
        const label = models.length === 1 ? models[0].model : `${models.length} models`;
        toast(`Queued ${body.queued} benchmark job${body.queued === 1 ? '' : 's'} with ${label}`);
        refreshJobs();
        loadRuns();
    } catch (e) {
        toast(`Could not start the run: ${e.message}`);
    } finally {
        updateBenchmarkButton();
    }
}

async function loadRuns() {
    const status = $('runs-state');
    try {
        renderRuns((await api('/benchmark/runs')).runs);
    } catch (e) {
        status.classList.remove('hidden');
        status.textContent = `Could not read the runs: ${e.message}`;
    }
}

async function deleteRun(id) {
    try {
        await api(`/benchmark/runs/${id}`, { method: 'DELETE' });
        toast(`Deleted run ${id}`);
        loadRuns();
    } catch (e) {
        toast(`Could not delete run ${id}: ${e.message}`);
    }
}

function renderRuns(runs) {
    const status = $('runs-state');
    const list = $('runs');
    list.innerHTML = '';
    status.classList.toggle('hidden', runs.length > 0);
    if (!runs.length) {
        status.textContent = 'No run yet. Select test cases and models, then press Benchmark.';
        return;
    }
    for (const r of runs) {
        const row = el('li', { className: 'candidate' });
        row.append(el('span', { className: 'candidate-name',
                                textContent: `Run ${r.id} — ${when(r.created_at)}` }));
        const detail = el('span', { className: 'candidate-naming' });
        detail.append(el('span', { className: 'muted',
                                   textContent: `${r.paragraphs} paragraph${r.paragraphs === 1 ? '' : 's'}`
                                              + ` · ${r.sample_size}/case in whole chunks`
                                              + ` · temperature ${r.temperature}` }),
                      el('button', { className: 'link', textContent: 'Read',
                                     onclick: () => openRun(r.id) }),
                      el('button', { className: 'link', textContent: 'Delete',
                                     onclick: () => deleteRun(r.id) }));
        row.append(detail);
        list.append(row);
    }
}

async function openRun(id) {
    $('run-title').textContent = `Run ${id}`;
    $('run-meta').textContent = 'Loading…';
    $('run-figures').innerHTML = '';
    $('run-rows').innerHTML = '';
    $('run-dialog').showModal();
    let body;
    try {
        body = await api(`/benchmark/runs/${id}`);
    } catch (e) {
        $('run-meta').textContent = `Could not read this run: ${e.message}`;
        return;
    }
    const models = body.models.map(m => m.model);
    $('run-meta').textContent = `${body.results.length} paragraph(s) · ${body.sample_size}/case in whole chunks`
        + ` · temperature ${body.temperature} · ${models.join(', ') || 'no model answered'}`;
    renderRunFigures(body.models, body.temperature);
    renderRunRows(body.results);
}

const FAILURE_LABEL = {
    unusable: 'missing lines',
    unanswered: 'no reply',
    echoed: 'echoed source',
};

function failureSummary(cf) {
    if (!cf || !cf.total) return '0';
    const parts = [
        cf.unusable && `${cf.unusable} unusable`,
        cf.unanswered && `${cf.unanswered} unanswered`,
        cf.echoed && `${cf.echoed} echoed`,
    ].filter(Boolean);
    return `${cf.total} (${parts.join(', ')})`;
}

function renderRunFigures(models, temperature) {
    // Models come back ranked by corpus-level chrF descending, with each model's
    // contract-failure counts and retries beside its score (never folded into it),
    // and per-case figures underneath.
    const box = $('run-figures');
    box.innerHTML = '';
    if (!models || !models.length) return;
    const table = el('table', { className: 'run-table' },
        el('thead', {}, el('tr', {},
            el('th', { textContent: '#' }),
            el('th', { textContent: 'Model' }),
            el('th', { className: 'num', textContent: 'Corpus chrF' }),
            el('th', { className: 'num', textContent: 'Scored' }),
            el('th', { textContent: 'Contract failures' }),
            el('th', { className: 'num', textContent: 'Retries' }))));
    const tbody = el('tbody');
    models.forEach((m, index) => {
        const hasFailures = m.contract_failures && m.contract_failures.total > 0;
        tbody.append(el('tr', { className: 'run-model-row' },
            el('td', { className: 'num muted', textContent: `${index + 1}` }),
            el('td', {},
                el('span', { className: 'run-figure-model', textContent: m.model }),
                el('span', { className: 'muted', textContent: ` · ${m.backend}` })),
            el('td', { className: 'num run-figure-score', textContent: chrf(m.chrf) }),
            el('td', { className: 'num muted', textContent: `${m.scored}/${m.paragraphs}` }),
            el('td', { className: hasFailures ? 'run-failures' : 'muted',
                       textContent: failureSummary(m.contract_failures) }),
            el('td', { className: 'num muted', textContent: `${m.retries ?? 0}` })));
        for (const c of m.cases) {
            const caseFailures = c.contract_failures && c.contract_failures.total > 0;
            tbody.append(el('tr', { className: 'run-case-row' },
                el('td', {}),
                el('td', { className: 'muted run-case-name', textContent: c.case || `Case ${c.case_id}` }),
                el('td', { className: 'num muted', textContent: chrf(c.chrf) }),
                el('td', { className: 'num muted', textContent: `${c.scored}/${c.paragraphs}` }),
                el('td', { className: caseFailures ? 'run-failures' : 'muted',
                           textContent: failureSummary(c.contract_failures) }),
                el('td', { className: 'num muted', textContent: `${c.retries ?? 0}` })));
        }
    });
    table.append(tbody);
    box.append(table,
               el('p', { className: 'muted run-figure-note',
                         textContent: `Corpus-level chrF at temperature ${temperature} (pooled across scored paragraphs; contract failures excluded).` }));
}

// A chrF figure as it is read: 0 to 100, two decimals, because two models can sit
// within a point of each other at this temperature.
function chrf(score) { return score === null || score === undefined ? '—' : score.toFixed(2); }

function renderRunRows(results) {
    // Source, reference and the model's output in one row each, because a figure is
    // not always enough: the operator reads the three and judges for themselves.
    const box = $('run-rows');
    box.innerHTML = '';
    for (const r of results) {
        const failed = r.status && r.status !== 'ok';
        const head = el('div', { className: 'run-row-head muted' },
            `${r.case || `Case ${r.case_id}`} · paragraph ${r.paragraph} · ${r.model}`,
            failed ? ' · ' : ` · chrF ${chrf(r.chrf)}`);
        if (failed) {
            head.append(el('span', { className: 'chip-warn',
                                     textContent: `${r.status}: ${FAILURE_LABEL[r.status] || r.status}` }));
        }
        if (r.retries) {
            head.append(` · ${r.retries} ${r.retries === 1 ? 'retry' : 'retries'}`);
        }
        box.append(el('article', { className: 'run-row' },
            head,
            el('div', { className: 'run-texts' },
                column('Source', r.source), column('Reference', r.reference),
                column(r.model, r.output || '(nothing came back)'))));
    }
}

function column(heading, text) {
    return el('div', { className: 'run-text' },
              el('div', { className: 'run-text-head muted', textContent: heading }),
              el('div', { textContent: text }));
}

function when(seconds) {
    try { return new Date(seconds * 1000).toLocaleString(); } catch { return `${seconds}`; }
}

function candidateLabel(c) {
    const episode = `S${String(c.season).padStart(2, '0')}E${String(c.number).padStart(2, '0')}`;
    return c.kind === 'episode' ? `${c.show} ${episode} — ${c.name}` : c.name;
}

function namingSide(side) {
    const naming = el('code', { textContent: side.naming });
    const chip = namingChip(side.status);
    return chip ? [naming, chip] : [naming];
}

function renderCandidates(candidates) {
    const status = $('benchmark-state');
    const list = $('candidates');
    list.innerHTML = '';
    if (!candidates.length) {
        status.textContent = `No title has a subtitle in both ${state.sourceLang} and ${state.lang}.`;
        return;
    }
    status.classList.add('hidden');
    for (const c of candidates) {
        const row = el('li', { className: 'candidate' });
        row.append(el('span', { className: 'candidate-name', textContent: candidateLabel(c) }));
        const naming = el('span', { className: 'candidate-naming' });
        naming.append(el('span', { className: 'muted', textContent: `${state.sourceLang}: ` }),
                      ...namingSide(c.source),
                      el('span', { className: 'muted', textContent: ` ${state.lang}: ` }),
                      ...namingSide(c.target));
        naming.append(el('button', { className: 'link', textContent: 'Register',
                                     onclick: (e) => registerCandidate(c, e.target) }));
        row.append(naming);
        list.append(row);
    }
}

// 6. Selection ─────────────────────────────────────────────────
function selectionKey(kind, id) { return `${kind}:${id}`; }

function setSelection(item, on) {
    const key = selectionKey(item.kind, item.id);
    if (on) state.selection.set(key, item); else state.selection.delete(key);
}

function toggleSelection(item, on) {
    setSelection(item, on ?? !state.selection.has(selectionKey(item.kind, item.id)));
    paintSelection();
    updateRunButton();
}

// One control that stands for many titles: a season checkbox changes every reachable episode of
// its season. They are set together, so the grid and the toolbar answer once, not once each.
function selectMany(items, on) {
    for (const item of items) setSelection(item, on);
    paintSelection();
    updateRunButton();
}

// Every card's selected border and tick box state, read back from the selection. A show card is
// marked when the show itself is selected or any one episode of it is. The tick box's own words
// come from the same pass, so it never offers a gesture the card does not have.
function paintSelection() {
    const episodeShows = new Set([...state.selection.values()]
        .filter(i => i.kind === 'episode').map(i => selectionKey('show', i.show_id)));
    for (const node of document.querySelectorAll('.card')) {
        const key = node.dataset.key;
        const on = state.selection.has(key) || episodeShows.has(key);
        const reason = node.dataset.reason;
        const tick = node.querySelector('.select-box');
        node.classList.toggle('selected', on);
        tick.setAttribute('aria-pressed', on ? 'true' : 'false');
        if (reason) {
            tick.setAttribute('aria-label', `${node.dataset.name}: ${reason}`);
            tick.title = `${reason}: nothing to select`;
            continue;
        }
        tick.setAttribute('aria-label', `${on ? 'Deselect' : 'Select'} ${node.dataset.name}`);
        tick.title = on ? 'Deselect' : 'Select';
    }
}

function updateRunButton() {
    if (state.op === 'benchmark') return;   // the Benchmark tab has its own run control
    const n = state.selection.size;
    const items = [...state.selection.values()];
    const shows = items.filter(i => i.kind === 'show').length;
    const episodes = items.filter(i => i.kind === 'episode').length;
    const movies = n - shows - episodes;
    const parts = [movies && `${movies} movie${movies > 1 ? 's' : ''}`,
                   shows && `${shows} show${shows > 1 ? 's' : ''}`,
                   episodes && `${episodes} episode${episodes > 1 ? 's' : ''}`].filter(Boolean);
    $('selection-count').textContent = n ? `Selected: ${parts.join(', ')}` : 'Nothing selected';
    $('clear-selection').classList.toggle('hidden', !n);
    const run = $('run');
    run.textContent = n ? `${OPS[state.op].label} ${n} selected` : OPS[state.op].label;
    const translatingToSource = state.op === 'translate' && state.lang === SOURCE_LANG;
    run.disabled = !n || translatingToSource || ((state.op === 'translate' || state.op === 'clean') && !$('model').value);
    run.title = translatingToSource ? 'English is the source language: pick another language to translate into' : '';
}

function clearSelection() {
    state.selection.clear();
    paintSelection();
    updateRunButton();
}

// 7. Title panel ───────────────────────────────────────────────
// One panel for both kinds of title: clicking a card opens it. A show's panel is today's episodes
// dialog. A movie's panel names its subtitle entries - the library entry carries them (#80, #81) -
// and, for a title this app cannot reach, the reason why (#85). Opening a movie's panel asks the
// media server nothing.
async function openPanel(t) {
    state.panel = t;
    renderPanelHead(t);
    const whole = $('panel-all');
    const panelBody = $('panel-body');
    $('panel-all-row').hidden = t.kind !== 'show';
    if (t.kind !== 'show') {
        whole.checked = false;
        whole.disabled = true;                 // a movie is selected from its card's tick box
        renderMoviePanel(t);
        $('panel-dialog').showModal();
        return;
    }
    t.seasons = null;                          // never redraw rows from an earlier load
    state.expandedEpisodes.clear();            // a panel opens with every episode row collapsed
    panelBody.hidden = false;
    panelBody.innerHTML = '<p class="muted">Loading episodes…</p>';
    whole.checked = state.selection.has(selectionKey('show', t.id));
    whole.disabled = true;                     // until the episodes say whether any is reachable
    whole.onchange = () => {
        toggleSelection({ kind: 'show', id: t.id, label: t.name }, whole.checked);
        if (whole.checked) clearEpisodesOf(t.id);
        if (t.seasons) renderSeasons(t.seasons);   // keep the load error visible
    };
    $('panel-dialog').showModal();
    try {
        const body = await api(`/library/${state.server}/shows/${encodeURIComponent(t.id)}?lang=${encodeURIComponent(state.lang)}`);
        if (state.panel !== t) return;           // another title was opened meanwhile
        t.seasons = body.seasons;
        renderSeasons(t.seasons);
    } catch (e) {
        if (state.panel !== t) return;
        whole.disabled = !whole.checked;         // still lets a ticked show be unticked
        panelBody.innerHTML = '';
        panelBody.append(el('p', { className: 'muted', textContent: `Could not load episodes: ${e.message}` }));
    }
}

// A movie's panel body, drawn from the library entry the grid already holds: opening one asks the
// media server nothing, and so does redrawing it after a job finished.
function renderMoviePanel(t) {
    const panelBody = $('panel-body');
    panelBody.innerHTML = '';
    panelBody.append(...moviePanelRows(t));
    panelBody.hidden = false;
}

function renderPanelHead(t) {
    $('panel-title').textContent = t.year ? `${t.name} (${t.year})` : t.name;
    const poster = $('panel-poster');
    // A title with no poster shows nothing rather than the browser's broken-image mark.
    poster.classList.remove('hidden');
    poster.onerror = () => poster.classList.add('hidden');
    poster.src = `${API_BASE}${t.poster}`;
    const summary = $('panel-summary');
    summary.innerHTML = '';
    if (t.kind === 'show') {
        summary.textContent = `${state.lang} subtitles: ${t.done ?? 0} of ${t.total ?? 0} episodes`;
        return;
    }
    // A movie's panel names the title with its badge and, when it has one, its convertible mark.
    summary.append(el('span', { className: `badge pill ${t.status}`, textContent: STATUS_LABEL[t.status] || t.status }));
    if (t.convert_source) {
        summary.append(' · a ', el('code', { textContent: `.${t.convert_source}.srt` }), ' subtitle sits beside it');
    }
}

// The grid's own entries are what an open panel redraws from, so every page that re-reads the
// library re-reads the panel with it: a finished job moves a badge, a convertible mark and an
// awaiting scan mark together, and so does clearing the finished jobs, which drops the queue record
// two of those read from (#83). A panel that kept the older answer would contradict the card below
// it.
function reloadLibraryAndPanel() {
    return loadLibrary().then(refreshOpenPanel);
}

// A finished job changes the badge, the convertible mark and the subtitle list a panel names, so an
// open panel cannot keep the answer it read before the job. It re-reads them from the entry the
// grid just reloaded, and a show re-reads its rows as it did before.
function refreshOpenPanel() {
    const opened = state.panel;
    if (!opened || !$('panel-dialog').open) return;
    const fresh = state.titles.find(t => t.kind === opened.kind && t.id === opened.id);
    if (!fresh) return;                            // the title left the grid: keep what was read
    renderPanelHead(fresh);
    if (opened.kind === 'show') reloadPanelEpisodes();
    else renderMoviePanel(fresh);   // the grid's own entries, so the awaiting scan mark shows here without a reload
}

async function reloadPanelEpisodes() {
    const show = state.panel;
    try {
        const body = await api(`/library/${state.server}/shows/${encodeURIComponent(show.id)}?lang=${encodeURIComponent(state.lang)}`);
        if (state.panel !== show) return;        // the panel moved on to another title
        show.seasons = body.seasons;
        renderSeasons(body.seasons);
    } catch { /* keep the old rows */ }
}

function clearEpisodesOf(showId) {
    for (const [key, item] of state.selection) if (item.kind === 'episode' && item.show_id === showId) state.selection.delete(key);
}

function renderSeasons(seasons) {
    const box = $('panel-body');
    const show = state.panel;
    const wholeShow = state.selection.has(selectionKey('show', show.id));
    const anyReachable = seasons.some(s => s.episodes.some(e => !unreachable(e)));
    $('panel-all').disabled = !anyReachable;
    // Every control below carries a key naming what it belongs to. The redraw throws away the node
    // the keyboard user is standing on, so pressing one would send them back to the top of the
    // panel: the redraw hands focus back to the new node carrying the pressed one's key.
    const pressed = document.activeElement?.dataset?.focusKey;
    box.innerHTML = '';
    // A show whose every episode is unreachable explains itself the way a title does (#85), instead
    // of the card flashing a toast that says the same thing for four seconds.
    if (unreachable(show)) box.append(showWhyRows(show));
    for (const s of seasons) {
        const available = s.episodes.filter(e => !unreachable(e));
        const picked = available.filter(e => wholeShow || state.selection.has(selectionKey('episode', e.id)));
        const seasonBox = el('input', { type: 'checkbox', disabled: wholeShow || !available.length });
        seasonBox.checked = available.length > 0 && picked.length === available.length;
        seasonBox.indeterminate = picked.length > 0 && picked.length < available.length;
        seasonBox.dataset.focusKey = `season:${s.season}`;
        seasonBox.onchange = () => {
            selectMany(available.map(e => episodeItem(show, s, e)), seasonBox.checked);
            renderSeasons(seasons);
        };
        const section = el('section', { className: 'season' },
            el('label', { className: 'season-head' }, seasonBox,
                el('span', { textContent: s.season === 0 ? 'Specials' : `Season ${s.season}` }),
                el('span', { className: 'muted', textContent: `${s.episodes.filter(e => e.status === 'done').length}/${available.length} done` })));
        for (const e of s.episodes) {
            const entries = e.subtitles ?? [];          // one read of this episode's entries
            section.append(episodeRow(show, s, e, wholeShow, seasons, entries));
            const rows = expandedSubtitleRows(e, entries);
            if (rows) section.append(rows);              // only an expanded episode shows its rows
        }
        box.append(section);
    }
    if (pressed) {
        for (const node of box.querySelectorAll('[data-focus-key]')) {
            if (node.dataset.focusKey === pressed) { node.focus(); return; }
        }
    }
}

// One episode's row. Its checkbox, number, name, badge and episode subtitle mark (GLOSSARY) all sit
// under the label that makes clicking the row select it, so the row keeps the select area it had
// before these marks existed. Only the expand control sits outside that label: it opens the episode
// into the same subtitle rows a movie's panel shows, and must not select the episode on the way.
function episodeRow(show, season, e, wholeShow, seasons, entries) {
    const unavailable = unreachable(e);
    const box = el('input', { type: 'checkbox', disabled: wholeShow || unavailable });
    box.checked = !unavailable && (wholeShow || state.selection.has(selectionKey('episode', e.id)));
    box.dataset.focusKey = `episode:${e.id}`;
    box.onchange = () => {
        toggleSelection(episodeItem(show, season, e), box.checked);
        renderSeasons(seasons);
    };
    const row = el('div', { className: `episode ${unavailable ? 'unavailable' : ''}` },
        el('label', { className: 'ep-select' },
            box,
            el('span', { textContent: `E${String(e.number).padStart(2, '0')}` }),
            el('span', { className: 'ep-name', textContent: e.name }),
            el('span', { className: `badge pill ${e.status}`, textContent: STATUS_LABEL[e.status] || e.status,
                         title: e.status === 'unmapped' ? unmappedHint(e.name, e.server_path) : '' }),
            el('span', { className: 'ep-mark', textContent: episodeSubtitleMark(e, entries) })));
    if (entries.length || unavailable) row.append(episodeExpandControl(season, e, seasons));
    return row;                                  // no entries and no explanation: the mark says there are none
}

// The episode subtitle mark (GLOSSARY), readable in a sixty-episode list without expanding.
// The count of files leads, because a file no naming resolves is still a file the episode has.
// Then the languages these namings can name - for a `.zho.srt` both Chinese codes, which is what
// the expanded rows say too, and what the panel never resolves to one of them.
//
// A row whose badge is `unmapped` says nothing: no path-map rule reaches that episode's folder, so
// nothing this page read says what it holds. The badge already names the path the app cannot reach,
// and "no subtitles" there would read as a second, contradicting claim about the same folder.
function episodeSubtitleMark(e, entries) {
    if (e.status === 'unmapped') return '';
    if (!entries.length) return 'no subtitles';
    const langs = [...new Set(entries.flatMap(s => s.langs))];
    const files = `${entries.length} subtitle${entries.length === 1 ? '' : 's'}`;
    return langs.length ? `${files} · ${langs.join('/')}` : files;
}

// The control that opens one episode row. A button, so it is reachable by keyboard as by pointer, and
// aria-expanded carries its state to a screen reader. It redraws the panel from the answer the page
// already has: an episode's entries came with the season list, so expanding asks nothing.
//
// An unreachable row's control is named `Why` rather than `Subtitles`, because what it opens first is
// the explanation of the row - and for a row whose entries are only tracks inside the video, that
// explanation is the part the operator can act on.
function episodeExpandControl(season, e, seasons) {
    const open = state.expandedEpisodes.has(e.id);
    const why = unreachable(e);
    const toggle = el('button', { type: 'button', className: 'ep-expand',
                                  textContent: open ? 'Hide' : (why ? 'Why' : 'Subtitles') });
    toggle.dataset.focusKey = `expand:${e.id}`;
    const where = `S${String(season.season).padStart(2, '0')}E${String(e.number).padStart(2, '0')}`;
    toggle.setAttribute('aria-expanded', open ? 'true' : 'false');
    toggle.setAttribute('aria-label', why ? `Why ${e.name} (${where}) is not reachable, and what subtitles it has`
                                          : `${open ? 'Hide' : 'Show'} subtitles for ${e.name} (${where})`);
    toggle.onclick = () => {
        if (open) state.expandedEpisodes.delete(e.id); else state.expandedEpisodes.add(e.id);
        renderSeasons(seasons);
    };
    return toggle;
}

// An expanded episode's rows, or null for a row that is collapsed. The rows a movie's panel shows,
// indented under the episode row they belong to, built from the same entries the episode subtitle mark
// counted, so the mark and the list cannot disagree. An unreachable row opens with the reason first:
// which path this app cannot reach, then whatever the media server reported inside that episode.
function expandedSubtitleRows(e, entries) {
    if (!state.expandedEpisodes.has(e.id)) return null;
    const why = unreachable(e) ? [unreachableWhyRows('episode', e.server_path)] : [];
    const rows = entries.length ? [subtitleRows(entries)] : [];
    return el('div', { className: 'episode-subtitles' }, ...why, ...rows);
}

function episodeItem(show, season, e) {
    return { kind: 'episode', id: e.id, show_id: show.id,
             label: `${show.name} S${String(season.season).padStart(2, '0')}E${String(e.number).padStart(2, '0')}` };
}

// 8. Running jobs ──────────────────────────────────────────────
async function runSelected() {
    const items = [...state.selection.values()].map(({ kind, id, show_id }) => ({ kind, id, show_id }));
    const body = { server: state.server, op: state.op, lang: state.lang, items };
    if (state.op === 'translate' || state.op === 'clean') {
        const [backend, model] = $('model').value.split(/\|(.*)/s);
        Object.assign(body, { backend, model, overwrite: state.op === 'translate' && $('overwrite').checked });
    } else {
        body.priority = $('priority').value;
    }
    $('run').disabled = true;
    try {
        const result = await api('/jobs', { method: 'POST', body: JSON.stringify(body) });
        const parts = [`Queued ${result.created} job${result.created === 1 ? '' : 's'}`];
        if (result.already_queued) parts.push(`${result.already_queued} already queued`);
        if (result.unavailable.length) parts.push(`${result.unavailable.length} without a file`);
        if (result.unmapped.length) parts.push(`${result.unmapped.length} outside ${state.server.toUpperCase()}_PATH_MAP`);
        toast(parts.join(' · '));
        clearSelection();
        refreshJobs();
        loadLibrary();
    } catch (e) {
        toast(`Could not queue: ${e.message}`);
        updateRunButton();
    }
}

// 9. Jobs panel ────────────────────────────────────────────────
let jobsTimer = null;

async function refreshJobs() {
    clearTimeout(jobsTimer);
    let list = [];
    try {
        list = (await api('/jobs')).jobs;
    } catch { /* keep polling */ }
    const active = list.filter(j => j.status === 'queued' || j.status === 'running').length;
    if (state.activeJobs && active < state.activeJobs) {     // a job finished
        if (state.op === 'benchmark') {
            loadRuns();                                      // ... with paragraphs to read
        } else {
            reloadLibraryAndPanel();                // ... so badges changed, and an open panel says the same
        }
    }
    state.activeJobs = active;
    renderJobs(list, active);
    jobsTimer = setTimeout(refreshJobs, active ? 2000 : 10000);
}

function renderJobs(list, active) {
    const badge = $('jobs-badge');
    badge.textContent = active;
    badge.classList.toggle('hidden', !active);
    const ol = $('jobs-list');
    ol.innerHTML = '';
    if (!list.length) {
        ol.append(el('li', { className: 'muted job', textContent: 'No jobs yet. Select posters and press the button above. Work Bazarr sends to this service shows up here too.' }));
        return;
    }
    for (const j of list) ol.append(jobRow(j));
}

function jobRow(j) {
    // A known op adds its own line. An op this version does not know - a shift
    // job the user finished before Shift timing went - shows as plain
    // "<op> <lang>" text, so the old row still reads.
    const known = OPS[j.op];
    const meta = known ? `  ${known.label} ${known.meta(j)}` : `  ${j.op} ${j.target_lang}`;
    const where = ORIGINS[j.origin];
    const head = el('div', {}, el('span', { className: 'job-title', textContent: j.title || j.video_path }),
        el('span', { className: 'job-meta', textContent: meta }));
    // Only a queued job carries a place in the queue, and it is the queue's intention rather than a
    // promise: the runner passes over a job whose backend is waiting out Gemini's daily limit.
    if (j.queue_position) head.append(el('span', { className: 'job-meta job-position',
                                                   textContent: `  ${ordinal(j.queue_position)} in the queue` }));
    const li = el('li', { className: 'job' }, head,
        el('div', { className: `job-status ${j.status}`, textContent: j.status === 'running' ? `${Math.round(j.progress)}%` : j.status }));
    if (where) li.append(el('span', { className: 'job-origin', textContent: where.label, title: where.title }));
    if (j.status === 'running') {
        const bar = el('div', { className: 'bar' }, el('div'));
        bar.firstChild.style.width = `${j.progress}%`;
        li.append(bar);
    }
    if (j.message) li.append(el('div', { className: 'job-msg', textContent: j.message }));
    const action = jobAction(j);
    if (action) li.append(el('div', { className: 'job-actions' }, action));
    return li;
}

function jobAction(j) {
    // One button per row, because a job is only ever in one of these two places: it is on its way
    // and can be stopped, or it is over and can be run again. A running job that has already been
    // asked to stop says so and cannot be asked twice - the stop takes effect between chunks, so
    // there is a wait between the press and the row changing.
    if (j.status === 'queued') {
        return el('button', { className: 'link job-stop', textContent: 'Remove',
                              title: 'Take this job out of the queue', onclick: () => stopJob(j) });
    }
    if (j.status === 'running') {
        if (j.op !== 'translate') return null;        // only a translate job can be stopped partway
        return el('button', { className: 'link job-stop', disabled: !!j.cancel_requested,
                              textContent: j.cancel_requested ? 'Stopping…' : 'Stop',
                              title: 'Stop after the chunks already sent; nothing is saved',
                              onclick: () => stopJob(j) });
    }
    if (RERUNNABLE_OPS.includes(j.op)) {
        return el('button', { className: 'link job-rerun', textContent: 'Rerun',
                              title: 'Queue the same work again, overwriting what it wrote',
                              onclick: () => rerunJob(j) });
    }
    return null;
}

async function stopJob(j) {
    try {
        const body = await api(`/jobs/${j.id}`, { method: 'DELETE' });
        toast(body.status === 'removed' ? 'Taken out of the queue'
                                        : 'Stopping after the chunks already sent — nothing will be saved');
    } catch (e) {
        toast(`Could not stop: ${e.message}`);
    }
    refreshJobs();
}

async function rerunJob(j) {
    try {
        const body = await api(`/jobs/${j.id}/rerun`, { method: 'POST' });
        toast(body.created ? `Queued again as job ${body.job.id}` : `Already queued as job ${body.job.id}`);
    } catch (e) {
        toast(`Could not rerun: ${e.message}`);
    }
    refreshJobs();
    // A rerun overwrites, so the title it is about is no longer done until the job says so.
    reloadLibraryAndPanel();
}

// 10. Utilities ────────────────────────────────────────────────
function el(tag, props = {}, ...children) {
    const node = Object.assign(document.createElement(tag), props);
    node.append(...children);
    return node;
}

let toastTimer = null;
function toast(text) {
    const t = $('toast');
    t.textContent = text;
    t.classList.remove('hidden');
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => t.classList.add('hidden'), 4000);
}

// 11. Init ─────────────────────────────────────────────────────
async function init() {
    try {
        state.config = await api('/config');
    } catch (e) {
        $('library-state').textContent = `Backend unreachable: ${e.message}`;
        return;
    }
    const names = state.config.servers.map(s => s.name);
    const savedServer = prefs.get('server', '');
    state.server = names.includes(savedServer) ? savedServer : names[0] || null;
    state.lang = state.config.default_lang;
    const codes = state.config.languages.map(l => l.code);
    const savedSource = prefs.get('source_lang', '');
    state.sourceLang = codes.includes(savedSource) ? savedSource : SOURCE_LANG;

    renderServerTabs();
    renderLanguages();
    for (const b of document.querySelectorAll('#op-tabs .op')) b.onclick = () => setOp(b.dataset.op);
    for (const b of document.querySelectorAll('#kind-filter .chip')) {
        b.onclick = () => {
            state.kind = b.dataset.kind;
            for (const c of document.querySelectorAll('#kind-filter .chip')) c.classList.toggle('active', c === b);
            renderGrid();
        };
    }
    for (const b of document.querySelectorAll('#status-filter .chip')) {
        b.onclick = () => {
            state.status = b.dataset.status;
            for (const c of document.querySelectorAll('#status-filter .chip')) c.classList.toggle('active', c === b);
            renderGrid();
        };
    }
    // Redrawn once typing pauses, not on every key: a large library is thousands of cards.
    let searchTimer = null;
    $('search').oninput = e => {
        state.query = e.target.value;
        clearTimeout(searchTimer);
        searchTimer = setTimeout(renderGrid, 120);
    };
    $('select-shown').onclick = selectShown;
    $('run').onclick = runSelected;
    $('clear-selection').onclick = clearSelection;
    $('reload').onclick = () => loadLibrary(true);
    $('settings-open').onclick = openSettings;
    $('settings-save').onclick = saveSettings;
    $('checker').onchange = showCheckerFields;
    $('panel-apply').onclick = () => $('panel-dialog').close();
    $('check-references').onclick = checkReferences;
    $('run-benchmark').onclick = runBenchmark;
    $('run-done').onclick = () => $('run-dialog').close();
    $('jobs-toggle').onclick = () => $('jobs-panel').classList.toggle('collapsed');
    // Clearing the finished jobs drops the queue record an awaiting scan mark read from (#83), so
    // the panel re-reads it the way it does when a job finishes.
    $('jobs-clear').onclick = async () => { await api('/jobs/finished', { method: 'DELETE' }); refreshJobs(); reloadLibraryAndPanel(); };
    setOp('translate');

    loadModels();
    loadSettings();
    loadLibrary();
    refreshJobs();
}

init();
