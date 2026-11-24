// Check a default --game all --opponent mcts report: node tests/viewer-layout.cjs <report.html>
const assert = require('node:assert/strict');
const path = require('node:path');
const { pathToFileURL } = require('node:url');
const { chromium } = require('playwright');

(async () => {
  assert(process.argv[2], 'Pass the default --game all --opponent mcts report.html');
  const report = path.resolve(process.argv[2]);
  const browser = await chromium.launch({ channel: 'chrome', headless: true });
  try {
    const context = await browser.newContext({ offline: true });
    const page = await context.newPage();
    const errors = [], network = [];
    page.on('pageerror', error => errors.push(error.message));
    page.on('request', request => { if (!request.url().startsWith('file:')) network.push(request.url()); });
    await page.goto(pathToFileURL(report).href);
    for (const width of [1440, 900, 768, 390, 320]) {
      await page.setViewportSize({ width, height: 900 });
      for (const game of ['tic_tac_toe', 'gomoku']) {
        await page.locator('#game-select').selectOption(game);
        assert.equal(await page.locator('#status').innerText(), 'Black to move');
        for (const final of [false, true]) {
          if (final) await page.locator('#last').click();
          const layout = await page.evaluate(() => {
            const rect = element => { const r = element.getBoundingClientRect(); return { width: r.width, height: r.height }; };
            return {
              board: rect(document.getElementById('board')),
              cells: [...document.querySelectorAll('.board-cell')].map(rect),
              stones: [...document.querySelectorAll('.board-stone')].map(element => ({ ...rect(element), radius: getComputedStyle(element).borderRadius })),
              width: document.documentElement.clientWidth,
              scrollWidth: document.documentElement.scrollWidth,
              boardText: document.getElementById('board').textContent,
            };
          });
          const size = game === 'gomoku' ? 15 : 3;
          const label = `${width}px ${game} ${final ? 'final' : 'initial'}`;
          assert.equal(layout.cells.length, size * size, label);
          assert(Math.abs(layout.board.width - layout.board.height) < 1, `${label}: board must be square`);
          for (const cell of layout.cells) {
            assert(cell.width > 0 && Math.abs(cell.width - cell.height) < 1, `${label}: every cell must be square`);
            assert(Math.abs(cell.width - layout.cells[0].width) < 1, `${label}: cells must be equal`);
          }
          for (const stone of layout.stones) {
            assert(Math.abs(stone.width - stone.height) < 1, `${label}: stones must be circles`);
            assert.equal(stone.radius, '50%');
          }
          assert.equal(layout.boardText, '', `${label}: no X/O text in cells`);
          assert(layout.scrollWidth <= layout.width + 1, `${label}: no horizontal overflow`);
          if (final) {
            assert(layout.stones.length > 1);
            assert(await page.locator('.board-stone.black').count() > 0);
            assert(await page.locator('.board-stone.white').count() > 0);
          }
        }
        if ([1440, 390].includes(width)) {
          await page.screenshot({ path: path.join(path.dirname(report), `layout-${game}-${width}.png`), fullPage: true });
        }
      }
    }
    await page.locator('#game-select').selectOption('gomoku');
    await page.locator('#next').click();
    assert.equal(await page.locator('#status').innerText(), 'White to move');
    assert.equal(await page.locator('.board-stone.black').count(), 1);
    await page.locator('#previous').click();
    assert.equal(await page.locator('.board-stone').count(), 0);
    await page.locator('#history .history-row').nth(1).click();
    assert.match(await page.locator('#search-detail').innerText(), /300 iterations/);
    assert.match(await page.locator('.candidate-header').innerText(), /W\/N/);
    assert(await page.locator('.candidate-row').count() > 0);
    await page.locator('#match-select').selectOption({ index: 1 });
    assert.equal(await page.locator('#player-black').innerText(), 'MCTS + UCT');
    assert.equal(await page.locator('#status').innerText(), 'Black to move');
    await page.locator('#speed').selectOption('4');
    await page.locator('#play').click();
    await page.waitForFunction(() => Number(document.getElementById('timeline').value) >= 2);
    await page.locator('#play').click();
    assert.equal(await page.locator('#play').innerText(), 'Play');
    await page.locator('#stop').click();
    assert.equal(await page.locator('#timeline').inputValue(), '0');
    await page.locator('#step').click();
    assert.equal(await page.locator('#timeline').inputValue(), '1');
    await page.locator('#resume').click();
    await page.waitForFunction(() => Number(document.getElementById('timeline').value) >= 2);
    await page.locator('#pause').click();
    const paused = await page.locator('#timeline').inputValue();
    await page.waitForTimeout(250);
    assert.equal(await page.locator('#timeline').inputValue(), paused);
    await page.locator('#jump').click();
    assert.equal(await page.locator('#next').isDisabled(), true);

    assert.equal(await page.locator('#game-select option').count(), 3);
    await page.locator('#game-select').selectOption('xiangqi');
    for (const width of [1440, 900, 768, 390, 320]) {
      await page.setViewportSize({ width, height: 1000 });
      assert.equal(await page.locator('.x-piece').count(), 32);
      assert.equal(await page.locator('.x-piece.red').count(), 16);
      assert.equal(await page.locator('#resume').isDisabled(), true);
      assert.equal(await page.locator('#timeline').isDisabled(), true);
      assert.match(await page.locator('#preview-notice').innerText(), /engine coming later/);
      const layout = await page.evaluate(() => ({
        overflow: document.documentElement.scrollWidth > document.documentElement.clientWidth + 1,
        piece: document.querySelector('.x-piece').getBoundingClientRect().toJSON(),
        text: [...document.querySelectorAll('body *:not(script):not(style):not(.x-piece)')]
          .flatMap(el => [...el.childNodes].filter(n => n.nodeType === Node.TEXT_NODE).map(n => n.textContent)).join(''),
      }));
      assert.equal(layout.overflow, false, `Xiangqi ${width}: no horizontal overflow`);
      assert(Math.abs(layout.piece.width - layout.piece.height) < 1);
      assert(!/[\u3400-\u9fff]/u.test(layout.text), 'English labels outside Xiangqi pieces');
      if ([1440, 390].includes(width)) {
        await page.screenshot({ path: path.join(path.dirname(report), `layout-xiangqi-${width}.png`), fullPage: true });
      }
    }
    const downloadPromise = page.waitForEvent('download');
    await page.locator('#export').click();
    const download = await downloadPromise;
    const exported = path.join(path.dirname(report), 'export-check.html');
    await download.saveAs(exported);
    await page.goto(pathToFileURL(exported).href);
    await page.locator('#game-select').selectOption('xiangqi');
    assert.equal(await page.locator('#game-select option').count(), 3);
    assert.equal(await page.locator('.x-piece').count(), 32);
    // A report with no games still exposes the three board outlines safely.
    const fs = require('node:fs');
    const empty = path.join(path.dirname(report), 'empty-check.html');
    const html = fs.readFileSync(report, 'utf8').replace(
      /(<script id="report-data" type="application\/json">)[\s\S]*?(<\/script>)/,
      '$1{"matches":[],"metadata":{}}$2');
    fs.writeFileSync(empty, html);
    await page.goto(pathToFileURL(empty).href);
    assert.equal(await page.locator('.board-cell').count(), 9);
    assert.equal(await page.locator('#resume').isDisabled(), true);
    await page.locator('#game-select').selectOption('gomoku');
    assert.equal(await page.locator('.board-cell').count(), 225);
    assert.deepEqual(errors, []);
    assert.deepEqual(network, []);
    console.log('Passed three board layouts at five widths, offline replay, playback, metrics, empty reports and HTML export');
  } finally {
    await browser.close();
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
