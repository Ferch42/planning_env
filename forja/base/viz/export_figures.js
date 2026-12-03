// Export paper figures at 2x: Fig. A (several snapshots), Fig. B, and a player frame.
const { chromium } = require('playwright');
const out = process.argv[2];
(async () => {
  const b = await chromium.launch();
  const p = await b.newPage({ viewport: { width: 1200, height: 1000 }, deviceScaleFactor: 2 });
  const html = require('fs').readFileSync('forja_base.html', 'utf8');
  await p.setContent('<!doctype html><html><head><meta charset="utf-8"></head><body>' + html + '</body></html>');
  await p.waitForTimeout(800);
  const btns = await p.$$('#kjump button');
  const names = ['step1', 'first_plan', 'goal3', 'goal5', 'last'];
  for (let i = 0; i < btns.length; i++) { await btns[i].click(); await p.waitForTimeout(150); await (await p.$('#kmap')).screenshot({ path: `${out}/figA_map_${names[i]}.png` }); }
  await (await p.$('#bp')).screenshot({ path: `${out}/figB_build_paths.png` });
  await (await p.$('#bpcards')).screenshot({ path: `${out}/figB_build_path_cards.png` });
  await (await p.$('.stage')).screenshot({ path: `${out}/player.png` });
  await b.close();
})();
