import { inviteUrl, preferences, roomSession, storageWarning } from "./roomSession.js";
const $ = (id) => document.getElementById(id);
const esc = (s) =>
  String(s)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
const titles = [
  "",
  "달무티",
  "대주교",
  "시종장",
  "남작부인",
  "수녀원장",
  "기사",
  "재봉사",
  "석공",
  "요리사",
  "양치기",
  "돌장이",
  "농노",
  "광대",
];
const colors = [
  "",
  "#a82e44",
  "#523280",
  "#295678",
  "#af414d",
  "#794686",
  "#225777",
  "#b34b48",
  "#38625c",
  "#994572",
  "#28605c",
  "#704639",
  "#5e601f",
  "#9d3379",
];
const paths = [
  "",
  "M5 11l8 7 7-12 7 12 8-7-4 17H9zM10 33h20M20 16l3 5-3 4-3-4z",
  "M10 30Q3 18 20 4q17 14 10 26zM10 34h20M20 11v16M15 17h10",
  "M20 4Q24 9 34 9v12q-1 7-14 15Q7 28 6 21V9Q16 9 20 4zM20 10v19M11 17h18",
  "M4 15l7-8h18l7 8-16 19zM4 15h32M11 7l9 27 9-27M14 15l6-8 6 8",
  "M4 8q8-2 16 4 8-6 16-4v23q-8-2-16 4-8-6-16-4zM20 12v23M9 15l6 1m-6 5 6 1m10-6 6-1m-6 7 6-1",
  "M12 24L30 5l5-1-1 6-19 18M7 21l12 12M12 28l-6 6m-2-2 4 4M21 14L12 5 5 4l1 6 9 9m7 4 4 4 7-7m-6 7 7 7",
  "M10 9h20v22H10zM6 6h28M6 34h28M10 15l20-3M10 21l20-3M10 27l20-3",
  "M5 6h6v6h6V6h6v6h6V6h6v12H5zM9 18v15h22V18M17 33v-7a3 3 0 016 0v7M6 34h28",
  "M10 26v-5C-2 20 2 5 12 9Q20-3 28 9c10-4 14 11 2 12v5zM10 30h20v4H10zM17 25l-2-9m8 9 2-9",
  "M11 20c-10 2-10-10-3-11Q9 2 17 7q4-6 10 0 11-2 10 8-1 5-7 5M10 16q10 5 20 0 0 18-10 18T10 16zM15 23v1m10-1v1m-7 4h4",
  "M8 6h20l8 7-5 5-5-5H8zM15 13v22h8V13M4 5h4v10H4z",
  "M20 35V17M20 17q-8-6 0-14 8 8 0 14zM20 24Q9 24 8 13q12 2 12 11zm0 8Q8 33 6 22q11 2 14 10zm0-8q11 0 12-11-12 2-12 11zm0 8q12 1 14-10-11 2-14 10z",
  "M10 27Q9 14 3 14q7-6 12 2Q17 5 25 4l-2 12q9-8 14-2-6 2-7 13zM10 32h20M2 17h2m32 0h2M25 5l3 1M17 21h6",
];
function mark(rank) {
  return (
    '<svg viewBox="0 0 40 40" aria-hidden="true"><path d="' +
    paths[rank] +
    '" stroke="currentColor" stroke-width="2.4" stroke-linejoin="round" stroke-linecap="round" fill="none"/></svg>'
  );
}
$("brand").innerHTML = mark(1);
function card(rank) {
  let value = rank === 13 ? "J" : rank;
  return (
    '<span class="card" style="--ink:' +
    colors[rank] +
    '" title="' +
    titles[rank] +
    '"><b>' +
    value +
    "</b>" +
    mark(rank) +
    "<small>" +
    titles[rank] +
    "</small><b>" +
    value +
    "</b></span>"
  );
}
const bots = ["아델", "레오", "루나", "로이", "리나", "노아", "마리", "테오"];
let g = null,
  selected = [],
  sending = false,
  modal = "",
  timer,
  revision = 0,
  refreshing = false;
const invite = new URLSearchParams(location.search).get("room") || "";
const seatSession = roomSession("dal");
const saved = seatSession.load(invite);
const name = (i) =>
  esc(g.names[i] || bots[i]) + (g.offline.includes(i) ? " · AI 대행" : "");
const rank = (i) =>
  i === 0
    ? "대달무티"
    : i === 1
      ? "소달무티"
      : i === g.names.length - 1
        ? "대빈민"
        : i === g.names.length - 2
          ? "소빈민"
          : "상인";
const notice = (msg) => {
  clearTimeout(timer);
  ($("dialog").open ? $("dialog") : document.body).append($("toast"));
  $("toast").textContent = msg;
  $("toast").hidden = false;
  timer = setTimeout(() => ($("toast").hidden = true), 3200);
};
async function request(data) {
  let r;
  try {
    r = await fetch("./api", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(data),
    });
  } catch {
    throw Error("달무티 서버와 연결이 끊겼습니다.");
  }
  const body = await r.json();
  if (!r.ok) throw Error(body.error || "연결에 실패했습니다.");
  return body;
}
function setGame(state) {
  const changed = !g || state.code !== g.code || state.version !== g.version;
  if (changed) selected = [];
  const redraw =
    changed ||
    state.host !== g.host ||
    JSON.stringify(g.names) !== JSON.stringify(state.names) ||
    String(state.offline) !== String(g.offline);
  g = state;
  if (redraw) {
    if (changed) seatSession.remember(g);
    render();
  }
}
async function send(cmd, payload = {}) {
  if (sending) return;
  sending = true;
  revision++;
  const old = g;
  try {
    const r = await request({
      cmd,
      code: old?.code,
      token: cmd === "join" ? seatSession.tokenFor(payload.code) : old?.token,
      version: old?.version,
      ...payload,
    });
    if (cmd === "new" || cmd === "join") {
      if (old && old.code !== r.code) {
        seatSession.forget(old);
        request({ cmd: "leave", code: old.code, token: old.token }).catch(
          () => {},
        );
      }
      history.replaceState({}, "", location.pathname);
      closeModal();
    }
    if (["profile", "new", "join"].includes(cmd) && payload.name != null)
      preferences.setItem("dal-name", payload.name.trim());
    if (cmd === "profile") {
      closeModal();
      setGame(r);
      render();
    } else setGame(r);
  } catch (e) {
    notice(e.message);
    if (!g && !modal) openMenu("new");
  } finally {
    sending = false;
  }
}
async function poll() {
  const n = revision;
  if (g && !sending && !refreshing && g.phase !== "end") {
    refreshing = true;
    try {
      const r = await request({ cmd: "view", token: g.token, code: g.code });
      if (n === revision) setGame(r);
    } catch (e) {
      if (n === revision) {
        notice(e.message);
        if (e.message.includes("입장 정보") || e.message.includes("찾을 수")) {
          seatSession.forget(g);
          g = null;
          openMenu("new");
        }
      }
    } finally {
      refreshing = false;
    }
  }
  setTimeout(
    poll,
    g?.phase === "play" && !g.choices.length && !g.paused ? 200 : 900,
  );
}
const labels = {
  pass: "패스",
  play: "내기",
  revolution: "혁명",
  decline: "혁명 포기",
  tax: "교환",
};
const faces = (xs) => xs.map((v) => (v === 13 ? "J" : v)).join(" · ");
function render() {
  $("info").textContent =
    g.names.length +
    "인전  ·  " +
    (g.number || g.result?.number || 1) +
    " / " +
    g.total +
    "판  ·  AI " +
    g.ai;
  $("friends").textContent =
    g.mode === "friends" ? "방 " + g.code : "친구와 대국";
  if (g.phase === "lobby" || g.result) {
    $("players").innerHTML = $("field").innerHTML = $("tray").innerHTML = "";
    if (!modal || modal === "result" || modal === "lobby")
      openMenu(g.result ? "result" : "lobby");
    return;
  }
  if (modal === "lobby" || modal === "result") closeModal();
  if (modal === "people") openMenu("people");
  const pos = g.order.indexOf(g.seat);
  const opponents =
    pos < 0 ? g.order : g.order.slice(pos + 1).concat(g.order.slice(0, pos));
  $("players").style.setProperty("--num", opponents.length);
  $("players").innerHTML = opponents
    .map((s) => {
      const k = g.order.indexOf(s),
        place = g.finished.indexOf(s) + 1;
      const recent = g.history.findLast((a) => a.seat === s);
      return (
        '<div class="player ' +
        (s === g.turn ? "active" : "") +
        '"><div class="seal s' +
        s +
        '">' +
        mark([1, 2, 4, 5, 6, 3, 12, 8][s]) +
        '</div><div class="profile"><strong>' +
        name(s) +
        "</strong><small>" +
        rank(k) +
        " · " +
        g.counts[s] +
        '장</small></div><div class="backs">' +
        Array.from(
          { length: Math.min(7, g.counts[s]) },
          (_, j) =>
            '<i style="--a:' +
            (j - (Math.min(7, g.counts[s]) - 1) / 2) +
            '"></i>',
        ).join("") +
        '</div><div class="last">' +
        (place
          ? place + "위 완료"
          : s === g.turn
            ? "● 생각 중"
            : recent
              ? recent.kind === "play"
                ? faces(recent.cards)
                : labels[recent.kind]
              : g.scores[s] + "점") +
        "</div></div>"
      );
    })
    .join("");
  const last = g.history.at(-1);
  const message = g.setup
    ? "세금과 혁명"
    : g.table.length
      ? name(g.last) + "의 카드"
      : g.turn === g.seat
        ? "선공입니다"
        : name(g.turn) + "의 선공";
  const desc = g.setup
    ? "카드를 준비하고 있어요"
    : g.table.length
      ? g.table[0] + "보다 낮은 숫자로 " + g.table.length + "장"
      : "같은 숫자로 원하는 만큼 내세요";
  $("field").innerHTML =
    '<div class="eyebrow">' +
    message +
    '</div><div class="pile">' +
    (g.table.length
      ? g.table.map(card).join("")
      : '<div class="crest">' + mark(1) + "</div>") +
    '</div><div class="rule">' +
    desc +
    '</div><div class="event">' +
    (last
      ? name(last.seat) +
        " · " +
        (last.kind === "play" ? faces(last.cards) + " 제출" : labels[last.kind])
      : "") +
    "</div>";
  drawHand();
}
// Build every preview from server-approved moves. Prefer natural cards for a
// given length. Keeping the tapped copy first makes repeated taps predictable.
function variants(rank, length) {
  return g.choices
    .filter(
      (a) =>
        a.kind === "play" &&
        a.cards[0] === rank &&
        (!length || a.cards.length === length),
    )
    .sort((a, b) => b.cards.length - a.cards.length || wilds(a) - wilds(b));
}
function wilds(a) {
  return a.cards.filter((x) => x === 13).length;
}
function preview(action, anchor = selected[0]) {
  const hand = g.hands[g.seat].slice();
  selected = action.cards.map((rank, j) => {
    const i = j === 0 && hand[anchor] === rank ? anchor : hand.indexOf(rank);
    hand[i] = null;
    return i;
  });
  drawHand();
}
function picking(action) {
  const rank = action.cards[0],
    count = action.cards.length;
  const counts = [...new Set(variants(rank).map((a) => a.cards.length))].sort(
    (a, b) => a - b,
  );
  const choices = variants(rank, count);
  let ui = "";
  if (!g.table.length && counts.length > 1) {
    if (counts.length <= 4) {
      ui = counts
        .map(
          (n) =>
            '<button data-count="' +
            n +
            '" aria-pressed="' +
            (n === count) +
            '">' +
            n +
            "장</button>",
        )
        .join("");
    } else {
      ui =
        '<select id="count" aria-label="낼 장수">' +
        counts
          .map(
            (n) =>
              '<option value="' +
              n +
              '" ' +
              (n === count ? "selected" : "") +
              ">" +
              n +
              "장</option>",
          )
          .join("") +
        "</select>";
    }
  } else ui = "<span>같은 숫자를 다시 누르면 제출</span>";
  if (rank !== 13 && (choices.length > 1 || wilds(action))) {
    if (choices.length > 1)
      ui +=
        '<button id="wild" title="광대 사용 장수 바꾸기" aria-label="광대 사용 장수 바꾸기">J ' +
        wilds(action) +
        " ↻</button>";
    else ui += "<b>J " + wilds(action) + "장 포함</b>";
  }
  return (
    '<div class="picker">' +
    ui +
    '<button id="cancel" aria-label="선택 취소">×</button></div>'
  );
}

function drawHand() {
  const tray = $("tray");
  if (g.mode === "watch") {
    tray.innerHTML =
      '<div class="watch">' +
      '<button data-cmd="pause">' +
      (g.paused ? "재생" : "일시정지") +
      "</button>" +
      (g.paused ? '<button data-cmd="step">한 수</button>' : "") +
      [1.5, 0.6, 0.12]
        .map(
          (d, i) =>
            '<button data-delay="' +
            d +
            '" class="' +
            (g.delay === d ? "gold" : "") +
            '">' +
            ["느리게", "보통", "빠르게"][i] +
            "</button>",
        )
        .join("") +
      "</div>" +
      '<div class="allhands">' +
      g.order
        .map(
          (s) =>
            '<div class="' +
            (s === g.turn ? "hot" : "") +
            '"><strong>' +
            name(s) +
            "</strong>" +
            g.hands[s]
              .map(
                (x) =>
                  '<span style="color:' +
                  colors[x] +
                  '">' +
                  (x === 13 ? "J" : x) +
                  "</span>",
              )
              .join("") +
            "</div>",
        )
        .join("") +
      "</div>";
    return;
  }
  const seat = g.seat,
    hand = g.hands[seat],
    c = g.choices;
  const chosen = selected.map((i) => hand[i]).sort((a, b) => a - b);
  const match = c.findIndex(
    (a) => a.cards.length && String(a.cards) === String(chosen),
  );
  const tax = c[0]?.kind === "tax",
    rev = c[0]?.kind === "decline";
  let text = g.finished.includes(seat)
    ? g.finished.indexOf(seat) + 1 + "위로 마쳤어요"
    : g.turn == null
      ? "준비 중"
      : name(g.turn) + "의 차례";
  if (c.length)
    text = rev
      ? "광대 두 장 · 혁명을 선언할 수 있어요"
      : tax
        ? "교환할 카드 " + c[0].cards.length + "장을 고르세요"
        : c.length === 1 && c[0].kind === "pass"
          ? "낼 수 있는 카드가 없어요"
          : chosen.length
            ? picking(c[match])
            : g.table.length
              ? "숫자를 고르면 " + g.table.length + "장 자동 선택"
              : "선공 · 같은 숫자 두 번 눌러 내기";
  let buttons = "";
  if (rev)
    buttons =
      '<button data-index="0">선언 안 함</button><button class="gold" data-index="1">' +
      (seat === g.order.at(-1) ? "대혁명" : "혁명") +
      " 선언</button>";
  else
    buttons =
      '<button data-index="0" ' +
      (c[0]?.kind === "pass" ? "" : "disabled") +
      '>패스</button><button class="gold" data-index="' +
      match +
      '" ' +
      (match < 0 ? "disabled" : "") +
      ">" +
      (tax
        ? "교환하기"
        : chosen.length
          ? chosen.length + "장 내기"
          : "카드 내기") +
      "</button>";
  const cards = hand
    .map((x, i) => {
      const on = selected.includes(i);
      const can =
        on ||
        (tax
          ? c.some((a) => {
              const left = a.cards.slice();
              return [...chosen, x].every((v) => {
                const k = left.indexOf(v);
                if (k < 0) return false;
                left.splice(k, 1);
                return true;
              });
            })
          : variants(x).length > 0);
      return (
        '<button data-card="' +
        i +
        '" aria-pressed="' +
        on +
        '" aria-label="' +
        (x === 13 ? "광대" : x) +
        " " +
        (i + 1) +
        '번째 카드" ' +
        (!can ? "disabled" : "") +
        ' class="' +
        (on ? "picked" : "") +
        (c.length && !can && !rev ? " unplayable" : "") +
        '">' +
        card(x) +
        "</button>"
      );
    })
    .join("");
  const swap = g.received.length
    ? '<small class="swap">준 패 ' +
      faces(g.given) +
      "　받은 패 " +
      faces(g.received) +
      "</small>"
    : "";
  tray.innerHTML =
    '<div class="toolbar"><div class="me"><button id="me" title="내 이름 변경">나 · ' +
    name(seat) +
    "</button> " +
    rank(g.order.indexOf(seat)) +
    " · " +
    hand.length +
    "장 · " +
    g.scores[seat] +
    "점" +
    swap +
    '</div><div class="turn ' +
    (c.length ? "hot" : "") +
    '">' +
    text +
    '</div><div class="buttons">' +
    buttons +
    '</div></div><div class="hand" style="--cols:' +
    Math.max(1, Math.ceil(hand.length / 2)) +
    ";--n:" +
    Math.max(1, hand.length) +
    '">' +
    cards +
    "</div>";
}
$("tray").onclick = (e) => {
  const b = e.target.closest("button");
  if (!b || b.disabled) return;
  if (b.id === "me") {
    openMenu("profile");
    return;
  }
  if (sending) return;
  const d = b.dataset;
  const hand = g.hands[g.seat],
    rank = hand?.[selected[0]];
  if (b.id === "cancel") {
    selected = [];
    drawHand();
  } else if (d.count != null) preview(variants(rank, Number(d.count))[0]);
  else if (b.id === "wild") {
    const list = variants(rank, selected.length);
    const current = list.indexOf(
      g.choices[Number(document.querySelector(".buttons .gold").dataset.index)],
    );
    preview(list[(current + 1) % list.length]);
  } else if (d.card != null) {
    const i = Number(d.card);
    if (g.choices[0]?.kind === "tax") {
      selected = selected.includes(i)
        ? selected.filter((x) => x !== i)
        : [...selected, i];
      drawHand();
    } else if (hand[i] === rank) {
      document.querySelector(".buttons .gold:enabled")?.click();
    } else {
      const options = variants(hand[i]);
      if (options.length)
        preview(options.find((a) => !wilds(a)) || options[0], i);
    }
  } else if (d.index != null) send("play", { index: Number(d.index) });
  else if (d.delay) send("speed", { delay: Number(d.delay) });
  else if (d.cmd) send(d.cmd);
};
$("tray").onchange = (e) => {
  if (e.target.id === "count")
    preview(variants(g.hands[g.seat][selected[0]], Number(e.target.value))[0]);
};
document.addEventListener("keydown", (e) => {
  if (modal || !selected.length || sending || e.repeat) return;
  if (e.key === "Escape") {
    selected = [];
    drawHand();
  }
  if (e.key === "Enter" && e.target === document.body)
    document.querySelector(".buttons .gold:enabled")?.click();
});
function closeModal() {
  document.body.append($("toast"));
  modal = "";
  $("dialog").close();
}
function openMenu(which) {
  document.body.append($("toast"));
  modal = which;
  const closeable = which !== "lobby" && which !== "result";
  const dlg = $("dialog");
  function button(id, text, gold = false) {
    return (
      '<button id="' +
      id +
      '" class="wide ' +
      (gold ? "gold" : "") +
      '">' +
      text +
      "</button>"
    );
  }
  const nameInput =
    '<label>이름<input id="nickname" maxlength="10" value="' +
    esc(preferences.getItem("dal-name") || "") +
    '" placeholder="비우면 플레이어 + 좌석 번호"></label>' +
    (preferences.temporary ? "<p>" + storageWarning + "</p>" : "");
  const rules =
    '<div class="options"><label>인원<select id="capacity">' +
    [4, 5, 6, 7, 8]
      .map(
        (n) =>
          "<option " +
          (n === 6 ? "selected" : "") +
          ' value="' +
          n +
          '">' +
          n +
          "명</option>",
      )
      .join("") +
    '</select></label><label>판 수<select id="rounds">' +
    [1, 3, 5, 10, 20]
      .map(
        (n) =>
          "<option " +
          (n === 3 ? "selected" : "") +
          ' value="' +
          n +
          '">' +
          n +
          "판</option>",
      )
      .join("") +
    "</select></label></div>";
  let title = "",
    body = "";
  if (which === "profile") {
    title = "내 이름 변경";
    body =
      nameInput +
      (preferences.temporary ? "" : "<p>이 브라우저에 이름을 저장합니다. 이름을 비우면 좌석 번호로 구분합니다.</p>") +
      button("apply-name", "변경하기", true);
  } else if (which === "lobby" || which === "people") {
    title = "친구와 대국";
    body =
      '<div class="invite">초대 코드 <b>' +
      g.code +
      "</b></div>" +
      g.names
        .map(
          (n, i) =>
            '<div class="line">' +
            (i + 1) +
            "　" +
            (n ? esc(n) : "AI · " + g.ai) +
            (g.seat === i
              ? ' (나)<button id="edit-name">이름 변경</button>'
              : "") +
            (g.offline.includes(i) && g.phase !== "lobby" ? " · AI 대행" : "") +
            (g.phase === "lobby" && g.host && g.offline.includes(i)
              ? '<button data-ai="' + i + '">빈자리로 변경</button>'
              : "") +
            "</div>",
        )
        .join("") +
      (["localhost", "127.0.0.1", "[::1]"].includes(location.hostname)
        ? "<p>이 링크는 이 컴퓨터에서만 열려요. 친구는 접속 가능한 서버 주소에서 초대 코드를 입력하세요.</p>"
        : "") +
      "<p>대국 중 연결이 45초 끊기면 AI가 대신 둡니다. " +
      (preferences.temporary ? storageWarning : "같은 브라우저로 돌아오면 이어서 둘 수 있습니다.") + "</p>" +
      button("copy", "초대 링크 복사") +
      (g.host && which === "lobby" ? button("start", "대국 시작", true) : "") +
      button("leave", "방 나가기");
  } else if (which === "result") {
    title = g.phase === "end" ? "최종 결과" : g.result.number + "판 결과";
    const order = g.result.order.slice();
    if (g.phase === "end") order.sort((a, b) => g.scores[b] - g.scores[a]);
    body =
      order
        .map(
          (s, i) =>
            '<div class="line">' +
            (g.phase === "end"
              ? 1 + g.scores.filter((x) => x > g.scores[s]).length
              : i + 1) +
            "위　" +
            name(s) +
            (s === g.seat ? " (나)" : "") +
            "<b>" +
            g.scores[s] +
            "점　+" +
            g.result.delta[s] +
            "</b></div>",
        )
        .join("") +
      (g.phase === "end"
        ? button("again", "새 대국", true)
        : g.host
          ? button("next", "다음 판", true)
          : "<p>방장의 진행을 기다리고 있어요.</p>");
  } else if (which === "new" || which === "friends") {
    title = which === "new" ? "새 대국" : "친구와 대국";
    body =
      nameInput +
      rules +
      (which === "new"
        ? button("solo", "혼자 두기", true) + button("watch", "AI 관전")
        : "") +
      button("create", "친구 방 만들기", which === "friends") +
      '<label>초대 코드<input id="code" maxlength="6" placeholder="6자리" value="' +
      esc(invite) +
      '"></label>' +
      button("join", "코드로 입장");
  } else if (which === "help") {
    title = "게임 방법";
    body =
      "<p>카드를 먼저 다 내면 다음 판의 대달무티가 됩니다. 숫자를 한 번 눌러 미리 보고, 같은 숫자를 다시 누르거나 내기 버튼으로 제출하세요. 다른 숫자를 누르면 바뀌고 ×로 취소합니다.</p><h3>내기와 패스</h3><p>선공은 같은 숫자를 모두 선택합니다. 장수 버튼으로 줄이거나 광대를 추가할 수 있습니다. 후공은 필요한 만큼 자동으로 고릅니다. J 옆 ↻를 누르면 광대 사용량이 바뀝니다. 다음 사람은 같은 장수로 더 낮은 숫자를 내거나 패스합니다. 다시 차례가 오면 참여할 수 있습니다.</p><h3>광대와 혁명</h3><p>J는 다른 숫자와 함께 내면 그 숫자가 됩니다. 광대만 내면 13입니다. 두 장을 받으면 세금 면제를 선언할 수 있고 대빈민이 선언하면 순서도 뒤집힙니다.</p><h3>세금과 점수</h3><p>대빈민과 소빈민은 좋은 패 두 장과 한 장을 각각 대달무티와 소달무티에게 줍니다. 상위 두 명은 같은 수의 패를 골라 교환합니다. 먼저 나간 사람부터 남은 사람 수만큼 점수를 받습니다.</p>";
  } else {
    title = "이번 판 기록";
    body =
      (g?.history || [])
        .slice()
        .reverse()
        .map(
          (a) =>
            '<div class="line">' +
            name(a.seat) +
            "<b>" +
            labels[a.kind] +
            " " +
            faces(a.cards) +
            "</b></div>",
        )
        .join("") || "<p>아직 공개된 행동이 없습니다.</p>";
  }
  dlg.innerHTML =
    "<h2>" +
    title +
    (closeable
      ? '<button class="icon" id="close" aria-label="닫기">×</button>'
      : "") +
    "</h2>" +
    body;
  if (!dlg.open) dlg.showModal();
}
function dismiss() {
  if (["lobby", "result"].includes(modal)) return;
  closeModal();
  if (!g) send("new", { mode: "solo" });
  else render();
}
$("dialog").oncancel = (e) => {
  e.preventDefault();
  dismiss();
};
$("dialog").onclick = async (e) => {
  const b = e.target.closest("button");
  if (!b) return;
  const id = b.id;
  if (id === "edit-name") openMenu("profile");
  if (id === "apply-name") send("profile", { name: $("nickname").value });
  if (id === "close") dismiss();
  if (id === "again") openMenu("new");
  if (id === "leave") send("new", { mode: "solo" });
  if (id === "next" || id === "start") send(id);
  if (b.dataset.ai) send("ai", { index: Number(b.dataset.ai) });
  if (id === "copy") {
    const url = inviteUrl(g.code);
    try {
      await navigator.clipboard.writeText(url);
      notice("복사했어요");
    } catch {
      prompt("초대 링크", url);
    }
  }
  if (["solo", "create", "join", "watch"].includes(id)) {
    const name = $("nickname").value;

    if (id === "join")
      send("join", { name, code: $("code").value.trim().toUpperCase() });
    else
      send("new", {
        mode: id === "create" ? "friends" : id,
        name,
        players: Number($("capacity").value),
        hands: Number($("rounds").value),
      });
  }
};
$("new").onclick = () => openMenu("new");
$("friends").onclick = () =>
  openMenu(g?.mode === "friends" ? "people" : "friends");
$("help").onclick = () => openMenu("help");
$("log").onclick = () => openMenu("log");
async function reconnect() {
  if (g || sending) return;
  try {
    const state = await request({ ...saved, cmd: "view" });
    if (!g && !sending) setGame(state);
  } catch (e) {
    if (g || sending) return;
    if (e.message.includes("입장 정보") || e.message.includes("찾을 수")) {
      seatSession.forget(saved);
      if (invite) openMenu("friends");
      else send("new", { mode: "solo" });
    } else {
      notice("달무티 서버에 다시 연결하고 있습니다…");
      setTimeout(reconnect, 1500);
    }
  }
}
if (invite && saved?.code !== invite) openMenu("friends");
else if (saved) reconnect();
else send("new", { mode: "solo" });
poll();
