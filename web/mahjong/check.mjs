import { chromium } from "playwright-core";
import assert from "node:assert/strict";
const url = process.env.TABLE_URL || "http://127.0.0.1:8765";
const browser = await chromium.launch({
  executablePath: process.env.CHROME_PATH,
});
const errors = [];
async function page() {
  const p = await browser.newPage({ viewport: { width: 1366, height: 800 } });
  p.setDefaultTimeout(15000);
  p.on("pageerror", (e) => errors.push(e.message));
  p.on("response", (r) => {
    if (r.status() >= 400) errors.push(r.status() + " " + r.url());
  });
  return p;
}
const click = (p, name) => p.getByRole("button", { name, exact: true }).click();
async function state(p) {
  return p.evaluate(async () => {
    const payload = JSON.parse(sessionStorage.getItem("mj"));
    return (
      await fetch("./api", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ...payload, cmd: "view" }),
      })
    ).json();
  });
}
try {
  const a = await page();
  await a.goto(url);
  assert.equal(await a.getByText("천봉룰", { exact: true }).getAttribute("aria-pressed"), "true");
  await click(a, "작혼룰");
  await a.locator(".choice").filter({ hasText: "혼자 두기" }).click();
  await a.waitForSelector(".tray");
  assert.equal((await state(a)).rules, "majsoul");
  assert.equal(await a.innerText("header .type b"), "작혼룰");
  const soloSeat = (await state(a)).seat;
  assert.equal(await a.innerText(".self .wind"), "東南西北"[soloSeat]);
  await a.setViewportSize({ width: 390, height: 844 });
  assert.ok(await a.locator("header .type b").isVisible());
  await a.setViewportSize({ width: 1366, height: 800 });
  assert.equal(await a.locator(".dora img").count(), 1);
  let hints = 0;
  a.on("request", (req) => {
    if (req.method() === "POST" && req.postDataJSON().cmd === "hint") hints++;
  });
  await a.locator(".hint").click();
  await a.waitForSelector('.hint:text("추천")');
  assert.equal(await a.locator(".hint").getAttribute("aria-pressed"), "true");
  await a.locator(".hint").click();
  await a.waitForSelector('.hint[aria-pressed="false"]:text("AI 힌트")');
  assert.equal(await a.locator(".tip, .recommended").count(), 0);
  assert.equal(hints, 1);
  await a.locator(".hint").click();
  await a.waitForSelector('.hint:text("추천")');
  assert.equal(hints, 2);
  assert.equal((await state(a)).players.filter((p) => p.hand).length, 1);
  async function discard(p) {
    await p.waitForSelector(".control .muted, .hand button:enabled");
    while (await p.locator(".control .muted").count()) {
      await p.locator(".control .muted").click();
      await p.waitForSelector(".control .muted, .hand button:enabled");
    }
    const card = p.locator(".hand button:enabled").first();
    await card.click();
    await p.locator(".hand .picked").click();
  }
  await discard(a);
  await a.waitForSelector(".river.pos0 .hand-mark");
  await a.locator(".river.pos0 .tile").first().click();
  await a.waitForSelector('.toast:text("테다시")');
  await a.locator(".legend").click();
  assert.equal(await a.locator(".river .mark").count(), 0);
  await a.locator(".legend").click();
  await a.waitForSelector(".river.pos0 .hand-mark");
  await a.waitForFunction(
    () =>
      document.querySelectorAll(".river .tile").length > 1 ||
      document.querySelector(".muted"),
  );
  console.log("solo move and model response OK");
  await click(a, "친구와 대국");
  await click(a, "천봉룰");
  await click(a, "반장전");
  await click(a, "초대 방 만들기");
  await a.waitForSelector(".invite");
  const code = await a.locator(".invite button").innerText();
  const guests = await Promise.all([page(), page(), page()]);
  for (const [n, p] of guests.entries()) {
    await p.goto(new URL("?room=" + code, url).href);
    await p
      .locator("input")
      .first()
      .fill("게스트" + (n + 1));
    await click(p, "코드로 입장");
    await p.waitForSelector(".invite");
    assert.equal(await p.innerText(".table-label"), "천봉룰 · 반장전");
  }
  const guest = guests[0];
  await click(guest, "프로필 변경");
  await click(guest, "핑크 토끼");
  await click(guest, "변경하기");
  await guest.waitForSelector(".invite");
  const pink = '.portrait circle[fill="#b85787"]';
  await a.waitForSelector(".person " + pink);
  await guest.reload();
  await guest.waitForSelector(".person " + pink);
  await click(a, "대국 시작");
  const clients = [a, ...guests];
  await Promise.all(clients.map((p) => p.waitForSelector(".tray")));
  await guest.waitForSelector(".self " + pink);
  assert.equal(await guest.locator(".self strong").innerText(), "나 · 게스트1");
  await guest.click(".self .badge");
  await guest.locator(".modal input").fill("분홍");
  await click(guest, "변경하기");
  await a.waitForSelector('.badge strong:text("분홍")');
  for (const [i, p] of clients.entries()) {
    const s = await state(p);
    assert.equal(s.seat, i);
    assert.equal(s.rules, "tenhou");
    assert.equal(await p.innerText("header .type b"), "천봉룰");
    assert.equal(s.long, true);
    assert.deepEqual(
      s.players.map((p) => !!p.hand),
      clients.map((_, j) => i === j),
    );
    assert.equal(s.names.filter(Boolean).length, 4);
  }
  while (await a.locator(".control .muted").count())
    await a.locator(".control .muted").click();
  await a.locator(".hand .drawn").click();
  await a.locator(".hand .picked").click();
  await Promise.all(
    clients.map((p) => p.waitForSelector(".river .drawn-mark")),
  );
  for (const p of clients) assert.equal((await state(p)).log[0].seat, 0);
  console.log("4 independent seats, privacy and synchronization OK");
  await click(a, "새 대국");
  await click(a, "작혼룰");
  await a.locator(".choice").filter({ hasText: "AI 관전" }).click();
  await click(a, "일시정지");
  assert.equal((await state(a)).rules, "majsoul");
  await a.waitForSelector('.watch button:text("재생")');
  const prev = await state(a);
  assert.equal(prev.players.filter((p) => p.hand).length, 4);
  await click(a, "한 수");
  await a.waitForTimeout(700);
  const next = await state(a);
  assert.equal(next.version, prev.version + 1);
  assert.ok(next.paused);
  if (next.phase === "round") await click(a, "다음 국");
  await click(a, "재생");
  await a.waitForFunction(
    () =>
      document.querySelectorAll(".river .tile").length >= 8 ||
      document.querySelector(".result"),
  );
  if (process.env.TABLE_SCREENSHOT)
    await a.screenshot({ path: process.env.TABLE_SCREENSHOT });
  console.log("AI spectator, pause, single step and resume OK");
  assert.deepEqual(errors, []);
} finally {
  await browser.close();
}
