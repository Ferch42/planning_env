// Renders forja_fig.html to a 7in x 2.5in PDF and a 600 dpi PNG.
const { chromium } = require('playwright');
(async () => {
  const b = await chromium.launch();
  const p = await b.newPage({ viewport: { width: 672, height: 240 }, deviceScaleFactor: 6.25 });
  const errs = []; p.on('pageerror', e => errs.push(String(e)));
  await p.goto('file://' + __dirname + '/forja_fig.html');
  await p.waitForFunction(() => document.body.dataset.ready === '1');
  await p.waitForTimeout(800);
  await p.pdf({ path: __dirname + '/fig_forja.pdf', width: '7in', height: '2.5in', printBackground: true });
  await p.screenshot({ path: __dirname + '/fig_forja.png' });
  console.log('errors', errs);
  await b.close();
})();
