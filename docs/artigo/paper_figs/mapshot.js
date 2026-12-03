// High-resolution export of the Forja knowledge map (first plan snapshot).
const { chromium } = require('playwright');
(async () => {
  const b = await chromium.launch();
  const p = await b.newPage({ viewport: { width: 1200, height: 1000 }, deviceScaleFactor: 4, colorScheme: 'light' });
  const html = require('fs').readFileSync(__dirname + '/../viz/forja_base.html', 'utf8');
  await p.setContent('<!doctype html><html><head><meta charset="utf-8"></head><body>' + html + '</body></html>');
  await p.waitForTimeout(800);
  await (await p.$('#kmap')).screenshot({ path: process.argv[2] });
  await b.close();
})();
