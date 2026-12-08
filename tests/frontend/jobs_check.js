/* What the jobs view shows for the jobs the backend answers with, and what one press of its
   buttons sends back.

This is the harness behind tests/test_jobs_view.py. It runs the real frontend/app.js in a small
stand-in for the browser, hands it one `GET /jobs` answer, and prints what the jobs panel is left
holding: the words in it, in the order it shows them, every button and whether it is disabled, and
then the requests a press of one of those buttons made.

It asserts nothing. Each scenario prints a transcript and tests/test_jobs_view.py names the words,
the buttons and the requests the criteria ask for, one behaviour per test.

The stand-in below is the same shape as the one in tests/frontend/panel_check.js, and deliberately
its own: that harness is about one click on one card and carries the machinery for a title panel,
where this one needs a list, a button and the request it sends. Neither file imports the other, so
a change to the panel harness cannot quietly change what the jobs view is tested against.

The job rows are written out by hand, as `GET /jobs` answers them (`jobs.recent`): the fields are
pinned on the backend side by tests/test_jobs_view.py's own API tests, which assert the same names
this file uses.

Run one scenario:  node tests/frontend/jobs_check.js mixed-queue
*/

const fs = require('fs');
const path = require('path');
const vm = require('vm');

const APP_JS = path.join(__dirname, '..', '..', 'frontend', 'app.js');

// ---- the stand-in for the browser ------------------------------------------
class Node {
    constructor(tag) {
        this.tag = tag;
        this.children = [];
        this.dataset = {};
        this.attrs = {};
        this.classes = new Set();
        this.ownText = '';
        this.style = {};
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

    set className(value) {
        this.classes = new Set(String(value).split(/\s+/).filter(Boolean));
    }

    set innerHTML(value) {
        this.children = [];
        this.ownText = value ? String(value) : '';
    }

    get innerHTML() { return this.textContent; }

    get firstChild() { return this.children[0] || null; }

    get options() { return this.subtree().filter(n => n.tag === 'option'); }   // a <select>'s own list

    append(...nodes) { this.children.push(...nodes.filter(n => n !== null && n !== undefined)); }

    setAttribute(name, value) { this.attrs[name] = String(value); }

    getAttribute(name) { return this.attrs[name]; }

    matches(sel) {
        if (sel.startsWith('.')) return this.classes.has(sel.slice(1));
        if (sel.startsWith('#')) return this.id === sel.slice(1);
        return this.tag === sel;
    }

    subtree() {
        const out = [];
        for (const kid of this.children) if (kid instanceof Node) out.push(kid, ...kid.subtree());
        return out;
    }

    querySelector(sel) { return this.querySelectorAll(sel)[0] || null; }

    querySelectorAll(sel) { return this.subtree().filter(n => n.matches(sel)); }
}

const byId = new Map();
const created = [];

// The tag each id in the real page carries, so a button is transcribed as a button.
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

let answers = {};         // route -> the body the backend answers with
const sent = [];          // every request the page made, in order

async function fetch(url, options = {}) {
    const route = url.replace(/^\/api/, '') || '/';
    const key = route.includes('?') ? route.slice(0, route.indexOf('?')) : route;
    sent.push(`${options.method || 'GET'} ${key}`);
    const body = answers[`${options.method || 'GET'} ${key}`] ?? answers[key];
    if (body === undefined) return { ok: false, status: 404, json: async () => ({ detail: `no route ${key}` }) };
    return { ok: true, status: 200, json: async () => body };
}

// ---- the transcript ---------------------------------------------------------
//   text <words>                              a run of words an operator reads
//   button <words> disabled=<state> title=<words>   a control the row offers
function transcript(node) {
    const lines = [];
    const visit = (n) => {
        const words = [n.ownText, ...n.children.filter(c => typeof c === 'string')].join(' ');
        if (words.trim() && n.tag !== 'button') {
            for (const line of words.split('\n')) if (line.trim()) lines.push(`text ${line.trim()}`);
        }
        if (n.tag === 'button') {
            lines.push(`button ${n.textContent} disabled=${!!n.disabled}`
                       + (n.title ? ` title=${n.title}` : ''));
        }
        for (const kid of n.children) if (kid instanceof Node) visit(kid);
    };
    visit(node);
    return lines;
}

function loadApp() {
    const sandbox = { document, localStorage, fetch, setTimeout, clearTimeout, console,
                      Map, Set, URLSearchParams, JSON, Promise, Object, Array, String, Number, Math };
    return vm.runInNewContext(fs.readFileSync(APP_JS, 'utf8')
        + '\n;({ state, refreshJobs })', sandbox);
}

async function settle() {
    for (let i = 0; i < 8; i++) await new Promise(resolve => setImmediate(resolve));
}

// ---- the jobs the backend answers with --------------------------------------
// One of each thing the view has to tell apart: work this page queued and work that arrived
// through /translate, a job on its way and a job that is over, and a job that was stopped.
const RUNNING_LIBRARY_JOB = {
    id: 7, op: 'translate', title: 'Arrival', video_path: '/media/Movies/Arrival (2016)/Arrival.mkv',
    target_lang: 'zh-TW', source_lang: 'en', origin: 'library', backend: 'llama-swap',
    model: 'translatemgemma', overwrite: false, params: {}, status: 'running', progress: 42,
    message: '', cancel_requested: false, queue_position: null,
};
const QUEUED_BAZARR_JOB = {
    id: 8, op: 'translate', title: 'S01E09.mkv', video_path: '/media/TV/Frieren/S01E09.mkv',
    target_lang: 'zh-TW', source_lang: null, origin: 'api', backend: 'llama-swap',
    model: 'translatemgemma', overwrite: false, params: { source_path: '/media/TV/Frieren/S01E09.ja.srt' },
    status: 'queued', progress: 0, message: '', cancel_requested: false, queue_position: 1,
};
const FAILED_JOB = {
    id: 6, op: 'translate', title: 'Severance S01E02', video_path: '/media/TV/Severance/S01E02.mkv',
    target_lang: 'zh-TW', source_lang: 'ja', origin: 'api', backend: 'llama-swap',
    model: 'translatemgemma', overwrite: false, params: {}, status: 'failed', progress: 30,
    message: 'translatemgemma did not answer 3 of 40 chunks; nothing was saved, so it can be retried',
    cancel_requested: false, queue_position: null,
};
const CANCELLED_JOB = {
    id: 5, op: 'translate', title: 'Dune', video_path: '/media/Movies/Dune/Dune.mkv',
    target_lang: 'zh-TW', source_lang: 'en', origin: 'library', backend: 'llama-swap',
    model: 'translatemgemma', overwrite: false, params: {}, status: 'cancelled', progress: 12,
    message: 'Stopped after 5 of 40 chunks; nothing was saved',
    cancel_requested: true, queue_position: null,
};
const STOPPING_JOB = { ...RUNNING_LIBRARY_JOB, cancel_requested: true,
                       message: 'Stopping after the chunks already sent' };
const RUNNING_SYNC_JOB = {
    id: 9, op: 'sync', title: 'Arrival', video_path: '/media/Movies/Arrival (2016)/Arrival.mkv',
    target_lang: 'zh-TW', source_lang: null, origin: 'library', backend: null, model: null,
    overwrite: false, params: { priority: 'auto' }, status: 'running', progress: 0, message: '',
    cancel_requested: false, queue_position: null,
};

async function loadScenario(jobs, extra = {}) {
    byId.clear();
    created.length = 0;
    sent.length = 0;
    answers = { '/config': { servers: [{ name: 'jellyfin', label: 'Jellyfin' }],
                             languages: [{ code: 'zh-TW' }], default_lang: 'zh-TW' },
                '/models': { local: [], local_error: null, gemini: null },
                '/settings': { local_parallel_requests: 4 },
                '/library/jellyfin': { server: 'jellyfin', lang: 'zh-TW', titles: [] },
                '/jobs': { jobs },
                ...extra };
    const app = loadApp();
    await settle();
    await app.refreshJobs();
    await settle();
    return app;
}

function jobsList() {
    return transcript(document.getElementById('jobs-list'));
}

function press(label) {
    const button = document.getElementById('jobs-list').querySelectorAll('button')
        .find(b => b.textContent === label && !b.disabled);
    if (!button) throw new Error(`no ${label} button to press in the jobs list`);
    return button.onclick();
}

const SCENARIOS = {
    'mixed-queue': async () => {
        await loadScenario([RUNNING_LIBRARY_JOB, QUEUED_BAZARR_JOB, FAILED_JOB, CANCELLED_JOB]);
        return { list: jobsList() };
    },
    'nothing-queued': async () => {
        await loadScenario([]);
        return { list: jobsList() };
    },
    'a-running-sync-job': async () => {
        await loadScenario([RUNNING_SYNC_JOB]);
        return { list: jobsList() };
    },
    'a-job-already-stopping': async () => {
        await loadScenario([STOPPING_JOB]);
        return { list: jobsList() };
    },
    'stop-a-running-job': async () => {
        await loadScenario([RUNNING_LIBRARY_JOB], { 'DELETE /jobs/7': { status: 'stopping' } });
        sent.length = 0;
        await press('Stop');
        await settle();
        return { list: jobsList() };
    },
    'remove-a-queued-job': async () => {
        await loadScenario([QUEUED_BAZARR_JOB], { 'DELETE /jobs/8': { status: 'removed' } });
        sent.length = 0;
        await press('Remove');
        await settle();
        return { list: jobsList() };
    },
    'rerun-a-finished-job': async () => {
        await loadScenario([FAILED_JOB],
                           { 'POST /jobs/6/rerun': { created: true, job: { ...FAILED_JOB, id: 11, status: 'queued' } } });
        sent.length = 0;
        await press('Rerun');
        await settle();
        return { list: jobsList() };
    },
};

async function main() {
    const name = process.argv[2];
    if (!SCENARIOS[name]) {
        console.error(`no scenario ${name}. Known: ${Object.keys(SCENARIOS).join(', ')}`);
        process.exit(2);
    }
    const result = await SCENARIOS[name]();
    await settle();
    console.log(`# jobs ${name}`);
    for (const line of result.list) console.log(line);
    console.log('# sent');
    for (const line of sent) console.log(line);
    console.log(`# toast ${document.getElementById('toast').textContent || '(empty)'}`);
}

main().then(() => process.exit(0), (e) => { console.error(`harness failed: ${e.stack || e}`); process.exit(1); });
