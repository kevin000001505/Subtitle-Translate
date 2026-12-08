/* What one click on one card leaves standing in the title panel.

This is the harness behind tests/test_panel_copy.py. It runs the real frontend/app.js in a small
stand-in for the browser, makes the gesture #85 is about - clicking a card whose title this app
cannot reach - and prints what the panel is left holding: the words in it, in the order it shows
them, and the state of every checkbox and control in it.

It asserts nothing. Each scenario prints a transcript and tests/test_panel_copy.py names the words
and states the criteria ask for, one behaviour per test, in the language the rest of the tests are
written in.

The title entries below are written out by hand, the way tests/test_subtitle_panel.py writes out the
entries it expects: they are what `GET /library/{server}` and `GET /library/{server}/shows/{show_id}`
answer for the shared fixture's items (#80, #81, #84), not something this file reads off the code.
tests/test_unreachable_title_panel.py pins that those two pages really answer them - a title listed with
no file at all, a show whose every episode has none, and an episode no rule reaches that still reports a
track inside its video - and conftest.py names the shared fixture's tracks (ARRIVAL_EMBEDDED_TRACK,
SEVERANCE_EMBEDDED_TRACK).

Run one scenario:  node tests/frontend/panel_check.js unmapped-movie
*/

const fs = require('fs');
const path = require('path');
const vm = require('vm');

const APP_JS = path.join(__dirname, '..', '..', 'frontend', 'app.js');

// ---- the stand-in for the browser ------------------------------------------
// Enough DOM for app.js to build and redraw its panels: elements with the properties app.js sets on
// them, class and dataset lookups, and a subtree walk. Nothing else: a gesture that needs a real
// browser - layout, CSS, a pointer - is out of scope here, as #85's Seams say.
class Node {
    constructor(tag) {
        this.tag = tag;
        this.children = [];
        this.dataset = {};
        this.attrs = {};
        this.classes = new Set();
        this.ownText = '';
        this.classList = {
            add: (c) => this.classes.add(c),
            remove: (c) => this.classes.delete(c),
            toggle: (c, force) => {
                const on = force === undefined ? !this.classes.has(c) : !!force;
                if (on) this.classes.add(c); else this.classes.delete(c);
                return on;
            },
            contains: (c) => this.classes.has(c),
        };
    }

    get textContent() {
        const own = [this.ownText, ...this.children.filter(c => typeof c === 'string')].join(' ');
        return [own, ...this.children.filter(c => c instanceof Node).map(c => c.textContent)]
            .join(' ').replace(/\s+/g, ' ').trim();
    }

    set textContent(value) {
        this.children = [];
        this.ownText = String(value);
    }

    set innerHTML(value) {
        this.children = [];
        this.ownText = value ? String(value) : '';
    }

    get innerHTML() { return this.textContent; }

    append(...kids) { this.children.push(...kids); }

    // A real element keeps className and classList the same list. app.js sets one and reads the other,
    // so the stand-in has to as well, or a control app.js marked with a class goes missing here.
    get className() { return [...this.classes].join(' '); }

    set className(value) { this.classes = new Set(String(value).split(/\s+/).filter(Boolean)); }

    setAttribute(name, value) { this.attrs[name] = String(value); }

    getAttribute(name) { return this.attrs[name]; }

    showModal() { this.open = true; }

    get options() { return this.subtree().filter(n => n.tag === 'option'); }   // a <select>'s own list

    close() { this.open = false; }

    matches(sel) {
        if (sel.startsWith('.')) return this.classes.has(sel.slice(1));
        if (sel.startsWith('#')) return this.id === sel.slice(1);
        const attribute = /^\[([^\]]+)\]$/.exec(sel);
        if (attribute) return attribute[1].replace(/^data-/, '').replace(/-(\w)/g, (_, c) => c.toUpperCase())
            in this.dataset;
        return this.tag === sel;
    }

    subtree() {
        const out = [this];
        for (const kid of this.children) if (kid instanceof Node) out.push(...kid.subtree());
        return out;
    }

    querySelector(sel) { return this.querySelectorAll(sel)[0] || null; }

    querySelectorAll(sel) { return this.subtree().filter(n => n !== this && n.matches(sel)); }
}

const byId = new Map();
const created = [];
let activeElement = null;

// The tag each id in the real page carries. app.js reaches the whole-show checkbox, the panel body and
// the toast by id, and here they have to be the same kind of element they are in frontend/index.html,
// or a checkbox is transcribed as a div and a test cannot see it.
const ID_TAGS = new Map();
const PAGE = fs.readFileSync(path.join(__dirname, '..', '..', 'frontend', 'index.html'), 'utf8');
for (const match of PAGE.matchAll(/<(\w+)[^>]*\bid="([^"]+)"/g)) ID_TAGS.set(match[2], match[1]);

const document = {
    activeElement: null,
    createElement(tag) {
        const node = new Node(tag);
        created.push(node);
        return node;
    },
    getElementById(id) {
        if (!byId.has(id)) {
            const node = new Node(ID_TAGS.get(id) || 'div');
            node.id = id;
            created.push(node);
            byId.set(id, node);
        }
        return byId.get(id);
    },
    querySelectorAll(sel) { return created.filter(n => n.matches(sel)); },
    querySelector(sel) { return document.querySelectorAll(sel)[0] || null; },
};

const STORAGE = new Map();
const localStorage = {
    getItem: (key) => (STORAGE.has(key) ? STORAGE.get(key) : null),
    setItem: (key, value) => STORAGE.set(key, String(value)),
};

let answers = {};         // path -> the body this scenario's media server answers with

async function fetch(url) {
    const route = url.replace(/^\/api/, '') || '/';
    const mark = route.indexOf('?');
    const key = mark === -1 ? route : route.slice(0, mark);   // a route answers any query of its own
    const body = answers[key];
    if (body === undefined) return { ok: false, status: 404, json: async () => ({ detail: `no route ${route}` }) };
    return { ok: true, status: 200, json: async () => body };
}

// ---- the transcript ---------------------------------------------------------
// One line per thing the panel shows, in the order it shows it:
//   text <words>              a run of words an operator can select
//   input disabled=<state> checked=<state>   a checkbox: disabled is the app refusing to select
//   button <words> disabled=<state> aria-expanded=<state> aria-label=<words>
//   hidden <true|false>       the panel or a box the app left hidden
function transcript(node) {
    const lines = [];
    const visit = (n) => {
        const words = [n.ownText, ...n.children.filter(c => typeof c === 'string')].join(' ');
        if (words.trim()) for (const line of words.split('\n')) if (line.trim()) lines.push(`text ${line.trim()}`);
        if (n.tag === 'input') lines.push(`input disabled=${!!n.disabled} checked=${!!n.checked}`);
        if (n.tag === 'button') {
            const label = n.getAttribute('aria-label');
            const expanded = n.getAttribute('aria-expanded');
            lines.push(`button ${n.textContent} disabled=${!!n.disabled}`
                       + (expanded === undefined ? '' : ` aria-expanded=${expanded}`)
                       + (label ? ` aria-label=${label}` : ''));
        }
        if (n.hidden === true) lines.push('hidden true');
        for (const kid of n.children) if (kid instanceof Node) visit(kid);
    };
    visit(node);
    return lines;
}

// ---- loading the real frontend ----------------------------------------------
function loadApp() {
    const sandbox = { document, localStorage, fetch, setTimeout, clearTimeout, console,
                      Map, Set, URLSearchParams, JSON, Promise, Object, Array, String, Number };
    const finished = vm.runInNewContext(fs.readFileSync(APP_JS, 'utf8')
        + '\n;({ state, card, openPanel, renderSeasons, refreshOpenPanel, toastShown: () => byId.get("toast") })', sandbox);
    return finished;
}

async function settle() {
    for (let i = 0; i < 8; i++) await new Promise(resolve => setImmediate(resolve));
}

// ---- the entries the two pages answer --------------------------------------
// The shared fixture's Arrival: Jellyfin lists one `.en.srt` beside the video and reports one Subtitle
// stream inside it, tagged `chi` - Chinese, and no script. (tests/test_subtitle_panel.py, ARRIVAL_STREAMS)
const ARRIVAL = {
    id: 'm1', kind: 'movie', name: 'Arrival', year: 2016, poster: '/poster/jellyfin/m1',
    status: 'missing', convert_source: null,
    subtitles: [
        { embedded: false, filename: 'Arrival.en.srt', path: '/media/Movies/Arrival (2016)/Arrival.en.srt',
          naming: '.en.srt', naming_status: 'matched', langs: ['en'], marker: null, ai: false },
        { embedded: true, label: 'Stream #2 (subrip)', path: null, naming: 'chi', naming_status: 'ambiguous',
          langs: ['zh-TW', 'zh-CN'], image: false, title: null },
    ],
};

// The shared fixture's Elsewhere, with the one Subtitle stream inside its video that
// tests/test_embedded_tracks.py gives it: tagged `eng`, and a picture codec, so the server's own
// reading marks it as an image subtitle (GLOSSARY). The shared library lists this title with no
// stream of either kind; that test is what puts this one in it.
const ELSEWHERE = {
    id: 'm2', kind: 'movie', name: 'Elsewhere', year: 2020, poster: '/poster/jellyfin/m2',
    status: 'unmapped', convert_source: null, server_path: '/data/JellyBridge/Elsewhere.mkv',
    subtitles: [
        { embedded: true, label: 'Stream #1 (hdmv_pgs_subtitle)', path: null, naming: 'eng',
          naming_status: 'matched', langs: ['en'], image: true, title: null },
    ],
};

// A movie Jellyfin lists with no file behind it at all, the way it lists an item whose download has
// not started: no path, so nothing to map and nothing to open. (tests/test_unreachable_title_panel.py)
const NO_FILE_MOVIE = {
    id: 'm3', kind: 'movie', name: 'Not Yet Downloaded', year: null, poster: '/poster/jellyfin/m3',
    status: 'unavailable', convert_source: null, subtitles: [],
};

// After a job finished for Arrival, the grid reloads and the same card now lists a second file: the
// `zh-TW.srt` that job wrote. Jellyfin answers its listing with that sidecar after the English one, and
// the track inside the video still comes last.
const ARRIVAL_AFTER_A_JOB = {
    ...ARRIVAL, status: 'done',
    subtitles: [
        ARRIVAL.subtitles[0],
        { embedded: false, filename: 'Arrival.zh-TW.srt', path: '/media/Movies/Arrival (2016)/Arrival.zh-TW.srt',
          naming: '.zh-TW.srt', naming_status: 'matched', langs: ['zh-TW'], marker: null, ai: false },
        ARRIVAL.subtitles[1],
    ],
};

// The same title in a library that Bazarr filled, and that this app's own translate jobs wrote into
// (#82): a sidecar whose name carries a word Bazarr put beside the language, and a sidecar this app
// wrote itself. Both are named the way every tool names one, so the name cannot tell them apart;
// `ai` comes from the app's own `translations` table (ADR 0007) and is what marks the second row.
// (tests/test_subtitle_readings.py)
const ARRIVAL_WITH_MARKED_NAMES = {
    ...ARRIVAL,
    subtitles: [
        { embedded: false, filename: 'Arrival.forced.zh-TW.srt',
          path: '/media/Movies/Arrival (2016)/Arrival.forced.zh-TW.srt',
          naming: '.forced.zh-TW.srt', naming_status: 'matched', langs: ['zh-TW'],
          marker: 'forced', ai: false },
        { embedded: false, filename: 'Arrival.zh-TW.srt',
          path: '/media/Movies/Arrival (2016)/Arrival.zh-TW.srt',
          naming: '.zh-TW.srt', naming_status: 'matched', langs: ['zh-TW'], marker: null, ai: true },
        ARRIVAL.subtitles[1],
    ],
};

// The Expanse's only episode, in the Discover library: no rule reaches its file, and Jellyfin reports
// one Subtitle stream inside it. (tests/test_library.py, DISCOVER_EPISODES)
const EXpanse_EPISODE = {
    id: 'e4', number: 1, name: 'Dolor', status: 'unmapped', convert_source: null,
    server_path: '/data/JellyBridge/Discover/The Expanse (2015)/S01E01.mkv',
    subtitles: [
        { embedded: true, label: 'Stream #2 (subrip)', path: null, naming: 'eng', naming_status: 'matched',
          langs: ['en'], image: false, title: null },
    ],
};

const EXpanse_CARD = {
    id: 's2', kind: 'show', name: 'The Expanse', year: 2015, poster: '/poster/jellyfin/s2',
    status: 'unmapped', server_path: EXpanse_EPISODE.server_path, done: 0, total: 0, convertible: 0,
};

const EXpanse_PAGE = { seasons: [{ season: 1, episodes: [EXpanse_EPISODE] }] };

// Severance with every episode's file removed from the media folder and from Jellyfin's item: the
// show page lists the episodes and none of them has a file. (tests/test_unreachable_title_panel.py)
const NO_FILE_EPISODES = [
    { id: 'e1', number: 1, name: 'Good News', status: 'unavailable', convert_source: null, subtitles: [] },
    { id: 'e2', number: 2, name: 'Half Loop', status: 'unavailable', convert_source: null, subtitles: [] },
];

const NO_FILE_SHOW_CARD = {
    id: 's1', kind: 'show', name: 'Severance', year: 2022, poster: '/poster/jellyfin/s1',
    status: 'unavailable', done: 0, total: 0, convertible: 0,
};

const NO_FILE_SHOW_PAGE = {
    seasons: [{ season: 1, episodes: NO_FILE_EPISODES }, { season: 2, episodes: [
        { id: 'e3', number: 1, name: 'Unaired', status: 'unavailable', convert_source: null, subtitles: [] }] }],
};

// ---- the scenarios ----------------------------------------------------------
const SCENARIOS = {
    'reachable-movie': async () => wordsIn(openCard(ARRIVAL)),
    'unmapped-movie': async () => wordsIn(openCard(ELSEWHERE)),
    'movie-with-no-file': async () => wordsIn(openCard(NO_FILE_MOVIE)),
    'unmapped-card-tick-box': () => {
        const app = loadScenario(ELSEWHERE);
        const tick = app.cardNode.querySelector('.select-box');
        return { panel: [], controls: [`tick disabled=${!!tick.disabled}`], toast: app.toastText() };
    },
    'show-with-no-reachable-episode': async () => {
        const app = openCard(NO_FILE_SHOW_CARD, '/library/jellyfin/shows/s1', NO_FILE_SHOW_PAGE);
        return wordsIn(app);
    },
    'show-with-an-unreachable-episode-explained': async () => {
        const app = openCard(EXpanse_CARD, '/library/jellyfin/shows/s2', EXpanse_PAGE);
        await settle();
        const before = [...app.controlText(), ...app.panelText()];
        app.expandFirstEpisode();
        const opened = await wordsIn(app);
        return { panel: opened.panel, controls: opened.controls, toast: opened.toast, before: before };
    },
    'panel-redrawn-after-a-job': async () => {
        const app = openCard(ARRIVAL);
        await settle();
        app.afterAJob(ARRIVAL_AFTER_A_JOB);      // the panel stayed open while the job ran
        return await wordsIn(app);
    },
    'names-bazarr-and-this-app-wrote': async () => wordsIn(openCard(ARRIVAL_WITH_MARKED_NAMES)),
};

async function wordsIn(app) {
    await settle();
    return { panel: app.panelText(), controls: app.controlText(), toast: app.toastText() };
}

function loadScenario(entry, pagePath = null, pageBody = null) {
    byId.clear();
    created.length = 0;
    answers = { '/config': { servers: [{ name: 'jellyfin', label: 'Jellyfin' }],
                             languages: [{ code: 'zh-TW' }], default_lang: 'zh-TW' },
                '/models': { local: [], local_error: null, gemini: null },
                '/jobs': { jobs: [] },
                '/library/jellyfin': { server: 'jellyfin', lang: 'zh-TW', titles: [entry] } };
    if (pagePath) answers[pagePath] = pageBody;
    const app = loadApp();
    app.state.server = 'jellyfin';
    app.state.lang = 'zh-TW';
    app.state.titles = [entry];
    const cardNode = app.card(entry);
    return {
        app, cardNode,
        panelText: () => [...transcript(document.getElementById('panel-summary')),
                          ...transcript(document.getElementById('panel-all')),   // the whole-show box sits outside the body
                          ...transcript(document.getElementById('panel-body'))],
        controlText: () => transcript(cardNode),
        toastText: () => document.getElementById('toast').textContent,
        expandFirstEpisode: () => {
            const control = document.getElementById('panel-body').querySelector('.ep-expand');
            if (!control) throw new Error('the episode row offers no control to open its subtitles');
            control.onclick();
        },
        // The grid reloaded after a job finished, and this title's card now says something new. The panel
        // that is still open has to answer the same thing the card does.
        afterAJob: (fresh) => {
            app.state.titles = [fresh];
            app.refreshOpenPanel();
        },
    };
}

function openCard(entry, pagePath = null, pageBody = null) {
    const scenario = loadScenario(entry, pagePath, pageBody);
    scenario.cardNode.onclick();          // the gesture #85 is about: clicking the card itself
    return scenario;
}

async function main() {
    const name = process.argv[2];
    if (!SCENARIOS[name]) {
        console.error(`no scenario ${name}. Known: ${Object.keys(SCENARIOS).join(', ')}`);
        process.exit(2);
    }
    const result = await SCENARIOS[name]();
    await settle();
    console.log(`# card ${name}`);
    for (const line of result.controls) console.log(line);
    console.log('# panel');
    for (const line of result.panel) console.log(line);
    console.log(`# toast ${result.toast || '(empty)'}`);
    if (result.before) {
        console.log('# panel before');
        for (const line of result.before) console.log(line);
    }
}

main().then(() => process.exit(0), (e) => { console.error(`harness failed: ${e.stack || e}`); process.exit(1); });
