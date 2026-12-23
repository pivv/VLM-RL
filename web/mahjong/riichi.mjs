// Launched by tests/mahjong/test_riichi_kan.py against a private test server.
import { chromium } from "playwright-core";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

const tokens = JSON.parse(readFileSync(0, "utf8"));
const browser = await chromium.launch({ executablePath: process.env.CHROME_PATH });
const errors = [];
async function enter(code) {
  const page = await browser.newPage({
    viewport: ["ROB", "TRIPLE", "HCHI", "HREADY", "TOUCH", "STICKS"].includes(code) ? { width: 390, height: 844 } : { width: 1366, height: 800 },
    hasTouch: code === "TOUCH",
  });
  page.setDefaultTimeout(5000);
  page.on("pageerror", (err) => errors.push(err.message));
  const plays = [];
  page.on("request", (req) => {
    if (req.method() !== "POST") return;
    const data = req.postDataJSON();
    if (data.cmd === "play") plays.push(data.index);
  });
  const origin = "http://127.0.0.1:" + process.argv[2];
  // Seed this tab only once. Reload must recover its own seat.
  await page.goto(origin + "/api/status");
  await page.evaluate(
    (seat) => sessionStorage.setItem("mj", JSON.stringify(seat)),
    { code, token: tokens[code] },
  );
  await page.goto(origin);
  await page.waitForSelector(".tray");
  return { page, plays };
}
try {
  {
    const { page } = await enter("STICKS");
    assert.match(await page.innerText(".counters"), /공탁 3/);
    assert.equal(await page.locator(".riichi-stick").count(), 3);
    for (const pos of [1, 2, 3]) {
      const river = page.locator(".river.pos" + pos);
      const stick = river.locator(".riichi-stick");
      assert.equal(await stick.getAttribute("aria-label"), "동남서"[pos-1] + " 리치봉");
      const rect = await stick.boundingBox();
      assert.equal(rect.width > rect.height, pos === 2);
      assert.equal(await river.locator(".side").count(), 1);
    }
    if (process.env.MJ_RESULT_DIR)
      await page.screenshot({ path: process.env.MJ_RESULT_DIR + "/STICKS.png" });
    // A failed poll must not clear the seat unless the server says it expired.
    let message = "일시적인 요청 오류";
    await page.route("**/api", (route) => route.fulfill({
      status: 400, json: { error: message },
    }));
    const alert = page.getByRole("alert");
    await alert.filter({ hasText: message }).waitFor();
    assert.ok(await page.evaluate(() => sessionStorage.getItem("mj")));
    message = "입장 정보가 만료되었습니다.";
    await page.waitForSelector('.toast:has-text("좌석 정보가 만료")');
    assert.equal(await page.evaluate(() => sessionStorage.getItem("mj")), null);
    assert.equal(await page.getByPlaceholder("6자리 코드").inputValue(), "STICKS");
    await page.unroute("**/api");
    await page.evaluate(() => {
      sessionStorage.setItem("mj", JSON.stringify({ code: "ABSENT", token: "old" }));
    });
    await page.reload();
    await page.waitForSelector('.toast:has-text("대국실을 찾을 수 없어요")');
    await page.close();
  }
  {
    const { page } = await enter("REPEAT");
    await page.locator(".river.pos0 .riichi-stick").waitFor();
    assert.match(await page.innerText(".hub"), /연짱 · 2본장/);
    if (process.env.MJ_RESULT_DIR)
      await page.screenshot({ path: process.env.MJ_RESULT_DIR + "/REPEAT.png" });
    await page.getByText("쯔모", { exact: true }).click();
    await page.locator(".next-round").waitFor();
    assert.match(await page.innerText(".next-round"), /동 1국 3본장.*연짱/s);
    await page.getByText("다음 국", { exact: true }).click();
    await page.waitForSelector('.hub .honba:text("3본장")');
    assert.equal(await page.locator(".riichi-stick").count(), 0);
    assert.match(await page.innerText(".counters"), /공탁 0/);
    await page.close();
  }
  for (const code of ["MATCH", "TOUCH"]) {
    const { page, plays } = await enter(code);
    const press = (el) => code === "TOUCH" ? el.tap() : el.click();
    const hand = page.locator(".hand button");
    const red = hand.nth(3), normal = hand.nth(4);
    const count = (selector = "") => page.locator(selector + " .tile.matching").count();
    if (code === "MATCH") {
      await red.hover();
      assert.equal(await count(".river"), 2);
      assert.equal(await page.locator(".picked").count(), 0);
      await page.mouse.move(0, 0);
      assert.equal(await count(), 0);
    }
    await press(red);
    assert.equal(await count(".hand"), 2);
    assert.equal(await count(".river"), 2);
    assert.equal(await count(), 4);
    assert.equal(await red.getAttribute("aria-pressed"), "true");
    if (process.env.MJ_RESULT_DIR)
      await page.screenshot({ path: process.env.MJ_RESULT_DIR + "/" + code + ".png" });
    if (code === "MATCH") {
      await hand.first().hover();
      assert.equal(await count(".meld"), 1);
      await hand.nth(12).hover();
      assert.equal(await count(".dora"), 1);
      await page.mouse.move(0, 0);
      assert.equal(await count(".river"), 2);
      await page.keyboard.press("Escape");
      assert.equal(await count(), 0);
      await press(red);
    }
    // No discard on refresh or on switching to the other physical five.
    const faces = () => hand.locator("img").evaluateAll(nodes => nodes.map(n => n.alt));
    const before = await faces();
    await page.reload();
    await page.waitForSelector(".hand button:enabled");
    assert.deepEqual(await faces(), before);
    assert.equal(await page.locator(".picked").count(), 0);
    await press(red);
    await press(normal);
    assert.equal(await normal.getAttribute("aria-pressed"), "true");
    assert.deepEqual(plays, []);
    await press(normal);
    await page.waitForSelector(".river.pos0 .hand-mark");
    assert.deepEqual(plays, [4]);
    assert.equal(await count(), 0);
    await page.close();
  }
  for (const [code, label] of Object.entries({
    HCHI: "치", HPON: "퐁", HOPEN: "대명깡", HCLOSED: "안깡", HADD: "가깡",
    HPASS: "패스", HWIN: "쯔모", HRON: "론", HREADY: "리치", HNINE: "구종구패",
  })) {
    const { page, plays } = await enter(code);
    const hint = page.locator(".hint");
    await hint.click();
    const recommended = page.locator(".control .recommended");
    await recommended.waitFor();
    assert.equal((await recommended.innerText()).trim(), label);
    assert.ok((await hint.innerText()).includes("추천 · " + label));
    if (code === "HCHI") {
      assert.equal(await recommended.getAttribute("aria-label"), "치 2만 3만 4만");
      assert.equal(await page.locator(".control .gold").count(), 3);
    }
    if (code === "HPON") assert.equal(await page.locator(".control .gold").count(), 1);
    assert.equal(await page.locator(".hand .tip").count(), code === "HREADY" ? 1 : 0);
    if (process.env.MJ_RESULT_DIR && ["HCHI", "HREADY"].includes(code))
      await page.screenshot({ path: process.env.MJ_RESULT_DIR + "/" + code + ".png" });
    await hint.click();
    assert.equal(await hint.getAttribute("aria-pressed"), "false");
    assert.equal(await page.locator(".recommended, .tip").count(), 0);
    assert.deepEqual(plays, []);
    await page.close();
  }
  for (const code of ["DRAW", "PASS", "DECLINE", "KAN", "RON", "ROB"]) {
    const { page, plays } = await enter(code);
    const option = page.locator(".control .gold");
    if (code !== "DRAW") {
      const expected = {
        PASS: "안깡", DECLINE: "쯔모", KAN: "안깡", RON: "론", ROB: "론 · 창깡",
      };
      assert.equal((await option.innerText()).trim(), expected[code]);
      await page.waitForTimeout(850);
      assert.deepEqual(plays, []);
      if (code === "PASS" || code === "DECLINE") {
        await page.click(".control .muted");
      } else {
        await option.click();
        if (code === "KAN") {
          await page.waitForSelector('.control .gold:text("쯔모")');
          await page.waitForTimeout(850);
          assert.deepEqual(plays, [1]);
          await option.click();
        }
        await page.waitForSelector(".result");
        const card = await page.innerText(".win-card");
        if (code === "ROB") {
          assert.match(card, /론 · 창깡/);
          assert.match(card, /1판 40부/);
          assert.match(card, /1,300점/);
        }
        if (code === "KAN") {
          assert.match(card, /영상개화/);
          assert.match(card, /공탁 1개/);
        }
        assert.equal(await page.locator(".win-card").evaluate(
          (el) => el.scrollWidth <= el.clientWidth + 1,
        ), true);
        if (process.env.MJ_RESULT_DIR)
          await page.screenshot({ path: process.env.MJ_RESULT_DIR + "/" + code + ".png" });
        assert.deepEqual(plays, code === "KAN" ? [1, 1] : [1]);
      }
    }
    if (["DRAW", "PASS", "DECLINE"].includes(code)) {
      await page.locator(".river.pos0 .drawn-mark").nth(1).waitFor();
      assert.deepEqual(plays, code === "DRAW" ? [0] : [0, 0]);
    }
    await page.close();
  }
  for (const [code, count] of [["DOUBLE", 2], ["TRIPLE", 3], ["ABORT", 0]]) {
    const { page, plays } = await enter(code);
    await page.waitForSelector(".result");
    const cards = page.locator(".win-card");
    assert.equal(await cards.count(), count);
    if (count) {
      const summary = await page.innerText(".multi-ron");
      assert.match(summary, count === 3 ? /트리플론.*32,600점/s : /더블론.*20,600점/s);
      assert.equal(await page.locator(".bonuses").count(), 1);
      assert.match(await cards.first().innerText(), /공탁 3개/);
      for (let i = 0; i < count; i++) {
        assert.equal(await cards.nth(i).locator(".winning-tile img").count(), 1);
        assert.match(await cards.nth(i).innerText(), /론 .*방총/s);
      }
      assert.equal(await page.locator(".modal").evaluate(
        (el) => el.scrollWidth <= el.clientWidth + 1,
      ), true);
    } else {
      assert.match(await page.innerText(".result"), /삼가화 · 유국/);
    }
    if (process.env.MJ_RESULT_DIR)
      await page.screenshot({ path: process.env.MJ_RESULT_DIR + "/" + code + ".png" });
    await page.locator(".standing").last().scrollIntoViewIfNeeded();
    assert.deepEqual(plays, []);
    await page.close();
  }
  assert.deepEqual(errors, []);
} finally {
  await browser.close();
}
