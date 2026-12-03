// Renders dbn_pure.html to a single-column PDF (vector) and a 600 dpi PNG.
const { chromium } = require('playwright');
(async () => {
  const b = await chromium.launch();
  const p = await b.newPage({ viewport: { width: 317, height: 212 }, deviceScaleFactor: 6.25 });
  await p.goto('file://' + __dirname + '/dbn_pure.html');
  await p.waitForTimeout(1200);
  const h = await p.evaluate(() => document.querySelector('svg').getBoundingClientRect().height);
  await p.pdf({ path: __dirname + '/fig_two_level_dbn.pdf', width: '3.3in', height: (h / 96).toFixed(3) + 'in', printBackground: true });
  await (await p.$('svg')).screenshot({ path: __dirname + '/fig_two_level_dbn.png' });
  console.log('height in', (h / 96).toFixed(3));
  await b.close();
})();
