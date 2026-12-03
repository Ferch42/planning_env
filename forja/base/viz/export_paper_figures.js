// Export each paper figure (svg/canvas element) as a 2x PNG.
const { chromium } = require('playwright');
const out = process.argv[2];
(async () => {
  const b = await chromium.launch();
  const p = await b.newPage({ viewport: { width: 1200, height: 1000 }, deviceScaleFactor: 2 });
  const html = require('fs').readFileSync('forja_base.html', 'utf8');
  await p.setContent('<!doctype html><html><head><meta charset="utf-8"></head><body>' + html + '</body></html>');
  await p.waitForTimeout(800);
  const shots = [['fig1a_map', '#kmap'], ['fig1b_build_paths', '#bp'], ['fig2_agent_loop', '#loopfig'], ['fig3_e1_nodes', '#e1'],
    ['fig4_e2_effort', '#e2c'], ['fig5_e2_steps_per_goal', '#e2b'], ['fig6a_e3_solved', '#e3a'], ['fig6b_e3_nodes', '#e3c'],
    ['fig7_steps_vs_effort', '#tradeoff'], ['fig5b_e2_first_vs_later', '#e2'], ['fig7b_e3_steps', '#e3b']];
  for (const [n, sel] of shots) { await (await p.$(sel)).screenshot({ path: `${out}/${n}.png` }); }
  await b.close();
})();
