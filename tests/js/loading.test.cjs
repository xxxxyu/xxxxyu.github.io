const { test } = require('node:test');
const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const flush = () => new Promise(setImmediate);
function deferred() {
  let resolve;
  const promise = new Promise(done => { resolve = done; });
  return { promise, resolve };
}
function events(properties = {}) {
  const listeners = new Map();
  return Object.assign(properties, {
    addEventListener(name, listener) {
      if (!listeners.has(name)) listeners.set(name, []);
      listeners.get(name).push(listener);
    },
    emit(name, event) { (listeners.get(name) || []).forEach(listener => listener(event)); },
  });
}
function run(name, context) {
  vm.runInNewContext(readFileSync(path.join(__dirname, '../../static/js', name), 'utf8'), context);
}

function videoPage() {
  const fonts = deferred();
  const pauses = [];
  const video = events({
    paused: true,
    play() { this.paused = false; this.emit('play'); return Promise.resolve(); },
    pause() {
      if (this.paused) return;
      this.paused = true;
      pauses.push(() => this.emit('pause'));
    },
  });
  const motion = events({ matches: false });
  const connection = events({ saveData: false });
  const document = events({
    readyState: 'loading', hidden: false, fonts: { ready: fonts.promise },
    querySelectorAll: () => [video],
  });
  let intersect;
  class IntersectionObserver {
    constructor(callback) { intersect = callback; }
    observe() {}
  }
  const window = events({ IntersectionObserver, matchMedia: () => motion });
  run('blog-video.js', { document, window, navigator: { connection }, IntersectionObserver });
  return {
    video, document, motion, connection,
    show(ratio) { intersect([{ target: video, isIntersecting: ratio > 0, intersectionRatio: ratio }]); },
    deliverPauses() { pauses.splice(0).forEach(deliver => deliver()); },
    async ready() { window.emit('load'); fonts.resolve(); await flush(); },
  };
}

test('video waits for assets and sufficient visibility', async () => {
  const page = videoPage();
  page.show(1);
  assert(page.video.paused);
  await page.ready();
  assert(!page.video.paused);
  page.show(0.05);
  assert(page.video.paused);
});

test('queued automatic pauses do not become reader pauses', async () => {
  const page = videoPage();
  await page.ready();
  page.show(1);
  page.show(0);
  page.show(1);
  page.deliverPauses();
  page.document.hidden = true;
  page.document.emit('visibilitychange');
  page.deliverPauses();
  page.document.hidden = false;
  page.document.emit('visibilitychange');
  assert(!page.video.paused);
  page.video.pause(); // An explicit reader pause survives subsequent visibility changes.
  page.deliverPauses();
  page.show(0);
  page.show(1);
  assert(page.video.paused);
});

test('motion and data-saving preferences react to changes', async () => {
  const page = videoPage();
  page.motion.matches = true;
  await page.ready();
  page.show(1);
  assert(page.video.paused);
  page.motion.matches = false;
  page.motion.emit('change');
  assert(!page.video.paused);
  page.connection.saveData = true;
  page.connection.emit('change');
  page.deliverPauses();
  assert(page.video.paused);
  page.connection.saveData = false;
  page.connection.emit('change');
  assert(!page.video.paused);
});

function searchPage(blockStorage = false) {
  function element() {
    return events({
      children: [], dataset: {}, classList: { add() {}, remove() {} },
      appendChild(child) { this.children.push(child); },
      setAttribute(name, value) { this[name] = value; },
      removeAttribute(name) { delete this[name]; },
      scrollIntoView() {},
      focus() { document.activeElement = this; },
      showModal() { this.open = true; },
      close() { this.open = false; },
    });
  }
  const ids = Object.fromEntries(['search-button', 'search-modal', 'search-input', 'search-close',
    'search-results', 'search-status', 'search-retry'].map(id => [id, element()]));
  ids['search-input'].value = 'needle';
  const copy = { search_empty: 'Empty', search_loading: 'Loading', search_error: 'Failed' };
  const requests = [];
  let language = 'en';
  const document = events({
    documentElement: { lang: 'en', dataset: {} }, body: element(), activeElement: element(),
    getElementById: id => ids[id], createElement: element, createDocumentFragment: element,
  });
  run('search.js', {
    document, window: { location: {}, siteI18n: { en: copy, zh: copy } }, navigator: { platform: 'Linux' },
    localStorage: { getItem() { if (blockStorage) throw new Error('Blocked'); return language; } },
    fetch(url) { const request = deferred(); requests.push({ url, ...request }); return request.promise; },
    requestAnimationFrame: callback => callback(), setTimeout, clearTimeout,
    console: { error() {} },
  });
  return {
    requests, ids, document,
    open(lang = 'en') { language = lang; ids['search-button'].emit('click'); },
    results() { return ids['search-results'].children.at(-1)?.children || []; },
    result() { return this.results()[0]; },
    async reply(index, payload, ok = true) {
      requests[index].resolve({ ok, status: ok ? 200 : 503, json: async () => payload });
      await flush();
    },
  };
}

test('search shows a post indexed under both Blog and its series only once', async () => {
  const page = searchPage();
  const post = { url: '/blog/post/', title: 'Needle' };
  page.open();
  await page.reply(0, [post, { ...post }, { url: '/blog/other/', title: 'Needle' }]);
  assert.deepEqual(page.results().map(item => item.href), ['/blog/post/', '/blog/other/']);
});

test('search retries temporary errors when local storage is blocked', async () => {
  const page = searchPage(true);
  page.open();
  await page.reply(0, null, false);
  page.open();
  await page.reply(1, [{ url: '/paper/', title: 'Needle paper' }]);
  assert.equal(page.requests.length, 2);
  assert.equal(page.result().href, '/paper/');
});

test('search uses the active interface language and reuses a completed prefetch', async () => {
  const page = searchPage(true);
  page.document.documentElement.dataset.siteLanguage = 'zh';
  page.ids['search-button'].emit('mouseenter');
  assert.equal(page.requests[0].url, '/search_index.zh.json');
  await page.reply(0, { documents: [{ id: '/zh/post/', title: 'Needle' }] });
  assert.equal(page.result(), undefined);
  page.open();
  assert.equal(page.requests.length, 1);
  assert.equal(page.result().href, '/zh/post/');
});

test('search distinguishes a failed index from no matches and retries in place', async () => {
  const page = searchPage();
  const status = page.ids['search-status'];
  const retry = page.ids['search-retry'];
  page.open();
  assert.equal(status.textContent, 'Loading');
  await page.reply(0, null, false);
  assert.equal(status.textContent, 'Failed');
  assert.equal(retry.hidden, false);
  retry.emit('click');
  assert.equal(retry.hidden, true);
  assert.equal(page.document.activeElement, page.ids['search-input']);
  await page.reply(1, []);
  assert.equal(status.textContent, 'Empty');
});

test('search removes stale selection, wraps focus and ignores late results after close', async () => {
  const page = searchPage();
  const input = page.ids['search-input'];
  const modal = page.ids['search-modal'];
  page.open();
  await page.reply(0, [{ url: '/post/', title: 'Needle' }]);
  assert.equal(input['aria-activedescendant'], 'search-result-0');
  input.value = '';
  input.emit('input');
  assert.equal(input['aria-activedescendant'], undefined);
  assert.equal(input['aria-expanded'], 'false');
  modal.emit('keydown', { key: 'Tab', shiftKey: true, preventDefault() {} });
  assert.equal(page.document.activeElement, page.ids['search-close']);
  modal.emit('keydown', { key: 'Tab', preventDefault() {} });
  assert.equal(page.document.activeElement, input);
  page.open('zh');
  page.ids['search-close'].emit('click');
  await page.reply(1, null, false);
  assert.equal(page.ids['search-status'].textContent, '');
  assert.equal(page.ids['search-retry'].hidden, true);
});

test('older same-language requests cannot replace or invalidate current results', async () => {
  const page = searchPage();
  page.open('en');
  page.open('zh');
  page.open('en');
  await page.reply(2, [{ url: '/fresh/', title: 'Needle fresh' }]);
  await page.reply(0, null, false);
  await page.reply(1, { documents: [{ id: '/zh/old/', title: 'Needle old' }] });
  page.open('en');
  await flush();
  assert.equal(page.requests.length, 3);
  assert.equal(page.result().href, '/fresh/');
});
