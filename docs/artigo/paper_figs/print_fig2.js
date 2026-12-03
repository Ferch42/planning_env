// Renders print_fig2.html to a 7in x 2.46in PDF and a 600 dpi PNG.
const { chromium } = require('playwright');
(async () => {
  const b = await chromium.launch();
  const p = await b.newPage({ viewport: { width: 672, height: 237 }, deviceScaleFactor: 6.25 });
  const errs = []; p.on('pageerror', e => errs.push(String(e)));
  await p.goto('file://' + __dirname + '/print_fig2.html');
  await p.waitForTimeout(1500);
  await p.pdf({ path: __dirname + '/fig_forja_overview.pdf', width: '7in', height: '2.46in', printBackground: true });
  await p.screenshot({ path: __dirname + '/fig_forja_overview.png' });
  console.log('errors', errs);
  await b.close();
})();
