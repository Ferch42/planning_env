// Renders print_fig.html to a 7in-wide PDF (vector diagram) and a 600 dpi PNG.
const { chromium } = require('playwright');
(async () => {
  const b = await chromium.launch();
  const p = await b.newPage({ viewport: { width: 672, height: 283 }, deviceScaleFactor: 6.25 });
  await p.goto('file://' + __dirname + '/print_fig.html');
  await p.waitForTimeout(1200);
  await p.pdf({ path: __dirname + '/fig_forja_two_levels.pdf', width: '7in', height: '2.95in', printBackground: true });
  await p.screenshot({ path: __dirname + '/fig_forja_two_levels.png', fullPage: false });
  await b.close();
})();
