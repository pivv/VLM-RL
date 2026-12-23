// Integration test against both running local tables, using real browser storage and time.
import { chromium } from "playwright-core";
import assert from "node:assert/strict";
const browser = await chromium.launch({
  executablePath: process.env.CHROME_PATH,
});
const errors = [];
async function check(url, key) {
  const mj = key === "mj";
  const [home, away] = await Promise.all([
    browser.newContext(),
    browser.newContext(),
  ]);
  const page = async (ctx, link) => {
    const p = await ctx.newPage();
    p.setDefaultTimeout(10000);
    p.on("pageerror", (e) => errors.push(e.message));
    await p.goto(link);
    return p;
  };
  const state = (p) =>
    p.evaluate(async (key) => {
      const saved = JSON.parse(sessionStorage.getItem(key));
      return (
        await fetch("./api", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ ...saved, cmd: "view" }),
        })
      ).json();
    }, key);
  // Capture the actual UI invitation without racing the two system clipboards.
  await home.addInitScript(() => {
    navigator.clipboard.writeText = async (text) => { window.copiedLink = text; };
  });
  const host = await page(home, url);
  const board = mj ? ".tray" : ".hand";
  if (mj) await host.locator(".choice").filter({ hasText: "혼자 두기" }).click();
  await host.waitForSelector(board);
  await host.getByRole("button", { name: "친구와 대국", exact: true }).click();
  await host
    .getByText(mj ? "초대 방 만들기" : "친구 방 만들기", { exact: true })
    .click();
  await host.waitForSelector(".invite");
  const initial = await state(host);
  await host.getByText("초대 링크 복사", { exact: true }).click();
  const link = await host.evaluate(() => window.copiedLink);
  assert.equal(link, new URL("?room=" + initial.code, url).href);
  // A browser may deny site data entirely. The invitation must still work,
  // and the guest must be warned that this tab cannot save a seat.
  const restricted = await browser.newContext();
  await restricted.addInitScript(() => {
    for (const key of ["localStorage", "sessionStorage"])
      Object.defineProperty(window, key, {
        get() { throw new DOMException("Site data disabled", "SecurityError"); },
      });
  });
  const guest = await page(restricted, link);
  await guest.getByText(/사이트 저장이 제한/).waitFor();
  await guest.getByText("코드로 입장", { exact: true }).click();
  await guest.waitForSelector(".invite");
  assert.equal((await state(host)).names[1], "플레이어 2");
  const left = guest.waitForResponse((r) =>
    r.request().method() === "POST" && r.request().postDataJSON().cmd === "leave"
  );
  await guest.getByText("방 나가기", { exact: true }).click();
  assert.ok((await left).ok());
  await restricted.close();
  // A malformed session must not block another guest's join form.
  await away.addInitScript((key) => sessionStorage.setItem(key, "{"), key);
  const peer = await page(away, link);
  await peer.getByText("코드로 입장", { exact: true }).click();
  await peer.waitForSelector(".invite");
  await host
    .getByText(/플레이어 2/)
    .first()
    .waitFor();
  assert.deepEqual((await state(peer)).names.slice(0, 2), [
    "플레이어 1",
    "플레이어 2",
  ]);
  await host.click(mj ? ".editProfile" : "#edit-name");
  await host.locator(mj ? ".modal input" : "#nickname").fill("복귀");
  if (mj) await host.getByText("핑크 토끼").click();
  await host.getByText("변경하기").click();
  await host.getByText("대국 시작").click();
  await peer.waitForSelector(board);
  const before = await state(host);
  assert.equal(before.names[0], "복귀");
  await host.close();
  console.log(key, "closed tab, waiting for substitution");
  await peer.waitForTimeout(47500);
  const delegated = await state(peer);
  assert.deepEqual(delegated.offline, [0]);
  assert(delegated.host);
  if (mj) assert(delegated.log.some((e) => e.seat === 0));
  const back = await page(home, mj ? url : link);
  await back.waitForSelector(board);
  const restored = await state(back);
  assert.equal(restored.token, before.token);
  assert.equal(restored.seat, 0);
  assert.equal(restored.names[0], "복귀");
  assert.deepEqual((await state(peer)).offline, []);
  if (mj) assert.equal(restored.avatars[0], 4);
  await back.getByRole("button", { name: /새 대국/ }).click();
  assert.equal(
    await back.locator(mj ? ".modal input" : "#nickname").inputValue(),
    "복귀",
  );
  if (mj)
    assert.equal(
      await back.getByText("핑크 토끼").getAttribute("aria-pressed"),
      "true",
    );
  console.log(key, "returned to original seat, name and profile retained");
}
try {
  await Promise.all([
    check(process.env.TABLE_URL || "http://127.0.0.1:8765", "mj"),
    check(process.env.DALMUTI_URL || "http://127.0.0.1:8770", "dal"),
  ]);
  assert.deepEqual(errors, []);
} finally {
  await browser.close();
}
