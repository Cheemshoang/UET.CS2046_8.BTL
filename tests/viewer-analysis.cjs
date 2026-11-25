// Check a sweep report offline: node tests/viewer-analysis.cjs <report.html>
const assert = require('node:assert/strict');
const path = require('node:path');
const fs = require('node:fs');
const { pathToFileURL } = require('node:url');
const { chromium } = require('playwright');

(async () => {
  assert(process.argv[2], 'Pass a sweep report.html');
  const report = path.resolve(process.argv[2]);
  const browser = await chromium.launch({ channel: 'chrome', headless: true });
  try {
    const context = await browser.newContext({ offline: true, acceptDownloads: true });
    const page = await context.newPage();
    const errors = [], network = [];
    page.on('pageerror', error => errors.push(error.message));
    page.on('request', request => { if (!request.url().startsWith('file:')) network.push(request.url()); });
    await page.goto(pathToFileURL(report).href);
    const data = await page.locator('#report-data').textContent().then(JSON.parse);
    assert(data.metadata.configurations > 0);
    assert.equal(await page.locator('.analysis-report tbody tr').count(), 2 * data.metadata.configurations);
    assert(await page.locator('.analysis-figures svg').count() > 0);
    const game = data.matches[0].game.name;
    assert.equal(Number(await page.locator('#summary strong').first().textContent()), data.metadata.game_totals[game].games);
    assert.match(await page.locator('#match-select option').first().textContent(), /config 0/);
    if (data.metadata.replay_sampled) {
      assert(await page.locator('#preview-notice').isVisible());
      assert.match(await page.locator('#preview-notice').innerText(), /first two games/);
      assert.equal(data.matches.length, 2 * data.metadata.configurations);
    }
    for (const width of [1440, 768, 390, 320]) {
      await page.setViewportSize({ width, height: 1000 });
      const layout = await page.evaluate(() => ({
        width: document.documentElement.clientWidth,
        scroll: document.documentElement.scrollWidth,
        figures: [...document.querySelectorAll('.analysis-figures svg')].map(el => el.getBoundingClientRect().width),
      }));
      assert(layout.scroll <= layout.width + 1, `${width}px: no horizontal overflow`);
      assert(layout.figures.every(w => w > 0 && w <= width), `${width}px: readable figures`);
    }
    // Deliberately separate think and elapsed, then remove think to exercise old log fallback.
    const source = fs.readFileSync(report, 'utf8');
    const timingFile = path.join(path.dirname(report), 'timing-check.html');
    function saveTimingFixture() {
      const json = JSON.stringify(data).replaceAll('<', '\\u003c');
      fs.writeFileSync(timingFile, source.replace(/(<script id="report-data" type="application\/json">).*?(<\/script>)/s, (_, open, close) => open + json + close));
    }
    data.matches[0].moves[0].think_ms = 12;
    data.matches[0].moves[0].elapsed_ms = 987;
    saveTimingFixture();
    await page.goto(pathToFileURL(timingFile).href);
    await page.locator('#next').click();
    assert.match(await page.locator('#metrics-black').innerText(), /0\.01s/);
    delete data.matches[0].moves[0].think_ms;
    saveTimingFixture();
    await page.reload();
    await page.locator('#next').click();
    assert.match(await page.locator('#metrics-black').innerText(), /0\.99s/);
    const downloadPromise = page.waitForEvent('download');
    await page.locator('#export').click();
    const download = await downloadPromise;
    const exported = path.join(path.dirname(report), 'analysis-offline-export.html');
    await download.saveAs(exported);
    await page.goto(pathToFileURL(exported).href);
    assert(await page.locator('.analysis-figures svg').count() > 0);
    await page.locator('#last').click();
    assert(await page.locator('#next').isDisabled());
    assert.deepEqual(network, []);
    assert.deepEqual(errors, []);
    await page.screenshot({ path: path.join(path.dirname(report), 'analysis-mobile.png'), fullPage: true });
    console.log('Sweep charts, responsive layout, totals, timing fallback and exported replay passed offline.');
  } finally {
    await browser.close();
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
