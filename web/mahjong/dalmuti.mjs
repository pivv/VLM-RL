// Deterministic hand controls using the browser test dependency shared with Mahjong.
import { chromium } from "playwright-core";
import assert from "node:assert/strict";
const url = process.env.DALMUTI_URL || "http://127.0.0.1:8770";
const browser = await chromium.launch({
  executablePath: process.env.CHROME_PATH,
});
try {
  for (const width of [1366, 390]) {
    const p = await browser.newPage({ viewport: { width, height: 820 } });
    p.setDefaultTimeout(4000);
    const errors = [];
    p.on("pageerror", (e) => errors.push(e.message));
    const plays = (sets) => sets.map((cards) => ({ kind: "play", cards }));
    const hand = [2, 5, 5, 5, 6, 7, 7, 9, 10, 11, 11, 12, 13];
    const view = {
      code: "DEMO",
      token: "dummy",
      mode: "solo",
      phase: "play",
      seat: 0,
      turn: 0,
      order: [0, 1, 2, 3, 4, 5],
      names: ["나", null, null, null, null, null],
      ai: "PPO",
      scores: [0, 0, 0, 0, 0, 0],
      number: 1,
      total: 3,
      counts: [13, 12, 13, 12, 11, 10],
      hands: [hand, null, null, null, null, null],
      received: [],
      given: [],
      offline: [],
      history: [],
      finished: [],
      table: [],
      choices: plays([
        [2],
        [2, 13],
        [5],
        [5, 5],
        [5, 5, 5],
        [5, 13],
        [5, 5, 13],
        [5, 5, 5, 13],
        [7],
        [7, 7],
        [7, 13],
        [7, 7, 13],
        [13],
      ]),
      version: 0,
    };
    const moves = [];
    await p.route("**/api", (route) => {
      const data = route.request().postDataJSON();
      if (data.cmd === "play") {
        moves.push(view.choices[data.index].cards);
        view.version++;
        view.last = 5;
        view.table = [8, 8];
        view.choices = [
          { kind: "pass", cards: [] },
          ...plays([
            [2, 13],
            [5, 5],
            [5, 13],
            [7, 7],
            [7, 13],
          ]),
        ];
      }
      return route.fulfill({ json: view });
    });
    await p.goto(url);
    const card = (i) => p.locator('[data-card="' + i + '"]');
    await card(2).click();
    assert.equal(await p.locator(".picked").count(), 3);
    await p.click('[data-count="2"]');
    assert.equal(await p.locator(".picked").count(), 2);
    await p.click("#wild");
    assert.equal(await card(12).getAttribute("aria-pressed"), "true");
    await p.click("#cancel");
    assert.equal(await p.locator(".picked").count(), 0);
    await card(1).click();
    if (process.env.DAL_SCREENSHOTS)
      await p.screenshot({ path: "/tmp/lead" + width + ".png" });
    await p.click('[data-count="2"]');
    await card(1).click();
    await p.waitForSelector(".pile .card");
    assert.deepEqual(moves, [[5, 5]]);
    await card(0).click();
    assert.equal(await p.locator("[data-count]").count(), 0);
    assert.equal(await p.locator(".picked").count(), 2);
    assert.equal(await card(12).getAttribute("aria-pressed"), "true");
    await card(1).click();
    assert.equal(await card(12).getAttribute("aria-pressed"), "false");
    await p.keyboard.press("Escape");
    await card(6).dblclick();
    await p.waitForSelector(".picker", { state: "hidden" });
    assert.deepEqual(moves, [
      [5, 5],
      [7, 7],
    ]);
    assert.deepEqual(errors, []);
    console.log(width, "lead, count, wild, response and double click passed");
  }
} finally {
  await browser.close();
}
