import React, { useEffect, useEffectEvent, useState, useRef } from "react";
import { createRoot } from "react-dom/client";
import {
  Volume2,
  VolumeX,
  Maximize,
  Minimize,
  NotebookText,
  CircleHelp,
  Plus,
  X,
  Users,
  Eye,
  Bot,
  Copy,
  Play,
  Pause,
  StepForward,
  Lightbulb,
  ChevronRight,
  LogOut,
} from "lucide-react";
import { Moon, Landscape, Portrait } from "./art";
import "./app.css";
import { inviteUrl, preferences, roomSession, storageWarning, tab } from "../../roomSession";

const winds = ["東", "南", "西", "北"],
  dirs = ["동", "남", "서", "북"],
  bots = ["루나", "아카네", "유키", "타누"];
const suits = ["Man", "Pin", "Sou"],
  honors = ["ton", "nan", "shaa", "pei", "haku", "hatsu", "chun"];
const ruleNames = { tenhou: "천봉룰", majsoul: "작혼룰" };
function tableLabel(g) {
  return ruleNames[g.rules] + " · " + (g.long ? "반장전" : "동풍전");
}
const actions = {
  pass: "패스",
  discard: "버림",
  riichi: "리치",
  ron: "론",
  tsumo: "쯔모",
  pon: "퐁",
  chi: "치",
  daiminkan: "대명깡",
  ankan: "안깡",
  chakan: "가깡",
  yao9: "구종구패",
};
function actionName(action, log) {
  if (action.kind === "ron") {
    // A second winner can follow the first ron on the same added tile.
    const source = log.findLast((x) => x.kind !== "ron");
    if (["chakan", "ankan"].includes(source?.kind) && source.tiles.includes(action.tiles[0]))
      return "론 · 창깡";
  }
  return actions[action.kind];
}
function forcedTsumogiri(g) {
  if (g?.phase !== "play" || g.seat == null || g.turn !== g.seat)
    return false;
  const p = g.players[g.seat];
  // The server offers wins and kan separately, before the discard decision.
  return (
    p.reached &&
    p.drawn &&
    g.choices.length === 1 &&
    g.choices[0].kind === "discard" &&
    g.choices[0].tiles[0] === p.hand.at(-1)
  );
}
const fmt = (n) => n.toLocaleString("en-US");
const red = (id) => [16, 52, 88].includes(id);
function tileName(id) {
  const t = Math.floor(id / 4);
  return t >= 27
    ? ["동", "남", "서", "북", "백", "발", "중"][t - 27]
    : (red(id) ? "적 " : "") +
        ((t % 9) + 1) +
        ["만", "통", "삭"][Math.floor(t / 9)];
}
const sourceName = (drawn) => (drawn ? "쯔모기리" : "테다시");
// Only the preview groups physical copies, including red and normal fives.
// Selecting and discarding always use the exact tile ID.
const MatchingFace = React.createContext(null);
function Tile({ id, side = false, glow = false, drawn, notify }) {
  const match = React.useContext(MatchingFace);
  const source = drawn == null ? "" : sourceName(drawn);
  const title = tileName(id) + (source ? " · " + source : "");
  if (id == null)
    return (
      <span className="tile back">
        <i />
      </span>
    );
  const t = Math.floor(id / 4);
  const file =
    t >= 27
      ? "Jihai_" + honors[t - 27]
      : suits[Math.floor(t / 9)] +
        "_" +
        ((t % 9) + 1) +
        (red(id) ? "_aka" : "");
  return (
    <span
      className={"tile" + (side ? " side" : "") + (glow ? " glow" : "") + (t === match ? " matching" : "")}
      title={title}
      onClick={notify ? () => notify(title) : undefined}
    >
      <img
        src={globalThis.mahjongReplay?.tiles[file] ?? "./tiles/" + file + ".png"}
        alt={tileName(id)}
        draggable="false"
      />
      {source && (
        <i
          aria-label={source}
          className={drawn ? "mark drawn-mark" : "mark hand-mark"}
        />
      )}
    </span>
  );
}
function Modal({ title, close, children }) {
  return (
    <div
      className="overlay"
      onMouseDown={(e) => {
        if (e.target === e.currentTarget) close?.();
      }}
    >
      <section
        className="modal"
        role="dialog"
        aria-modal="true"
        aria-label={title}
      >
        <div className="modalHead">
          <h2>{title}</h2>
          {close && (
            <button className="icon" aria-label="닫기" onClick={close}>
              <X />
            </button>
          )}
        </div>
        {children}
      </section>
    </div>
  );
}
function nameOf(g, i) {
  return g.names[i] || bots[i];
}
const portraits = ["검은 고양이", "여우", "달토끼", "너구리", "핑크 토끼"];
function Player({ g, i, edit }) {
  const p = g.players[i],
    self = i === g.seat,
    ai = !g.names[i],
    substitute = g.offline.includes(i),
    wind = (4 + i - g.dealer) % 4;
  const Badge = self ? "button" : "div";
  return (
    <Badge
      title={self ? "내 프로필 변경" : undefined}
      onClick={self ? edit : undefined}
      className={"badge " + (g.turn === i ? "active" : "")}
    >
      <Portrait id={g.avatars?.[i] ?? i} />
      <div className="identity">
        <div>
          <strong title={nameOf(g, i)}>
            {self && "나 · "}
            {nameOf(g, i)}
          </strong>
          {ai && <small>AI</small>}
          {substitute && <small>AI 대행</small>}
          {p.reached && <small className="reach">리치</small>}
        </div>
        <b>{fmt(g.scores[i])}</b>
      </div>
      <span className={"wind " + (wind === 0 ? "east" : "")}>
        {winds[wind]}
      </span>
    </Badge>
  );
}
function Melds({ p, seat }) {
  const melds = p.melds.filter(
    ([type, , , cards]) =>
      !(
        type === "pon" &&
        p.melds.some(([t, , , xs]) => t === "chakan" && xs.includes(cards[0]))
      ),
  );
  return melds.map(([k, src, c, tiles], j) => {
    if (k === "ankan")
      return (
        <div key={j} className="meld">
          <Tile />
          <Tile id={tiles[1]} />
          <Tile id={tiles[2]} />
          <Tile />
        </div>
      );
    const cards = tiles.slice(0, k === "chakan" ? 3 : 4);
    const [called] = cards.splice(c, 1);
    // The sideways tile identifies who discarded, independent of its numeric ID.
    const offset = (seat - src + 4) % 4;
    const pos = offset === 1 ? 0 : offset === 2 ? 1 : cards.length;
    cards.splice(pos, 0, called);
    return (
      <div key={j} className="meld">
        {cards.map((id, m) =>
          k === "chakan" && m === pos ? (
            <span className="stack" key={id}>
              <Tile id={id} side />
              <Tile id={tiles[3]} side />
            </span>
          ) : (
            <Tile key={id} id={id} side={m === pos} />
          ),
        )}
      </div>
    );
  });
}
function Opponent({ g, i, pos }) {
  const p = g.players[i];
  return (
    <div className={"opp pos" + pos}>
      <Player g={g} i={i} />
      <div className="wall">
        {Array.from({ length: p.count }, (_, idx) => (
          <Tile id={p.hand?.[idx]} key={idx} />
        ))}
        <Melds p={p} seat={i} />
      </div>
    </div>
  );
}
function River({ g, i, pos, notify, marks }) {
  const p = g.players[i],
    last = g.log.at(-1);
  const sources = new Map(
    g.log
      .filter((x) => x.seat === i && x.tsumogiri != null)
      .map((x) => [x.tiles[0], x.tsumogiri]),
  );
  const visible = [];
  let sideways = false;
  p.discards.forEach((id, j) => {
    sideways ||= p.reach_discards[j];
    if (!p.called[j]) {
      visible.push({ id, sideways });
      sideways = false;
    }
  });
  const rows = [visible.slice(0, 6), visible.slice(6, 12), visible.slice(12)];
  return (
    <div className={"river pos" + pos + (visible.length > 12 ? " dense" : "")}>
      {g.phase === "play" && p.reached && (
        <span
          className="riichi-stick"
          role="img"
          aria-label={nameOf(g, i) + " 리치봉"}
          title={nameOf(g, i) + " 리치"}
        />
      )}
      {rows.map(
        (row, n) =>
          row.length > 0 && (
            <div className="row" key={n}>
              {row.map(({ id, sideways }) => (
                <Tile
                  key={id}
                  id={id}
                  side={sideways}
                  glow={last?.tiles?.[0] === id}
                  drawn={marks ? sources.get(id) : undefined}
                  notify={marks ? notify : undefined}
                />
              ))}
            </div>
          ),
      )}
    </div>
  );
}
function Compass({ g, base }) {
  return (
    <div className="compass">
      <div className="tickring" />
      {[0, 1, 2, 3].map((pos) => (
        <span
          className={
            "dir pos" + pos + (g.turn === (base + pos) % 4 ? " lit" : "")
          }
          key={pos}
        >
          {winds[(base + pos + 4 - g.dealer) % 4]}
        </span>
      ))}
      <div className="hub">
        <div>
          {dirs[Math.floor(g.round / 4)]} {(g.round % 4) + 1}국
        </div>
        {g.honba > 0 && (
          <div className="honba">{g.renchan && "연짱 · "}{g.honba}본장</div>
        )}
        <div className="remain">
          남은 패 <b>{g.remaining}</b>
        </div>
      </div>
    </div>
  );
}
function Hand({ g, send, busy, tip, open, setMatch }) {
  const p = g.players[g.seat ?? 0],
    c = g.choices;
  const [reach, setReach] = useState(false),
    [pick, setPick] = useState(null),
    [hover, setHover] = useState(null);
  // Hand is keyed by decision. A new turn clears the board highlight before paint.
  const preview = hover ?? pick;
  React.useLayoutEffect(() => {
    setMatch(preview == null ? null : Math.floor(preview / 4));
  }, [preview, setMatch]);
  const discard = c.some((x) => x.kind === "discard"),
    watch = g.mode === "watch";
  const automatic = forcedTsumogiri(g);
  const enabled = discard && !busy && !automatic;
  const choice = (id) =>
    c.findIndex(
      (x) => x.kind === (reach ? "riichi" : "discard") && x.tiles[0] === id,
    );
  const riichi = c.some((x) => x.kind === "riichi");
  const suggested = c[tip];
  const hintLabel = suggested && (
    suggested.kind === "discard" ? tileName(suggested.tiles[0])
    : suggested.kind === "riichi" ? "리치 · " + tileName(suggested.tiles[0])
    : actionName(suggested, g.log)
  );
  // In the UI only, coalesce identical choices while retaining red fives.
  const optionKey = (x) => x.kind + x.tiles.map(tileName).sort().join(",");
  const distinct = new Map();
  if (!discard)
    c.forEach((x, index) => {
      const key = optionKey(x);
      if (!distinct.has(key)) distinct.set(key, index);
    });
  const recommended = suggested && distinct.get(optionKey(suggested));
  const controls = useRef(null);
  useEffect(() => {
    const row = controls.current;
    if (!row || recommended == null || row.scrollWidth <= row.clientWidth) return;
    row.querySelector(".recommended")?.scrollIntoView({ block: "nearest", inline: "nearest" });
  }, [recommended]);
  function select(id) {
    if (pick === id) send("play", { index: choice(id) });
    else setPick(id);
  }
  useEffect(() => {
    function key(e) {
      if (document.querySelector(".modal")) return;
      if (e.key === "Escape") {
        setHover(null);
        setPick(null);
        setReach(false);
      }
      if (
        e.key === "Enter" &&
        pick != null &&
        enabled &&
        e.target.tagName !== "BUTTON"
      )
        select(pick);
    }
    window.addEventListener("keydown", key);
    return () => window.removeEventListener("keydown", key);
  });
  return (
    <>
      <div className="self">
        <Player g={g} i={g.seat ?? 0} edit={() => open("profile")} />
      </div>
      <div className="tray">
        <div className="hand">
          {p.hand.map((id, j) => (
            <button
              key={id}
              className={[
                pick === id ? "picked" : "",
                p.drawn && j === p.hand.length - 1 ? "drawn" : "",
                discard && suggested?.tiles[0] === id ? "tip" : "",
                discard && choice(id) < 0 ? "blocked" : "",
              ].join(" ")}
              disabled={!enabled || choice(id) < 0}
              aria-pressed={pick === id}
              aria-label={tileName(id) + (pick === id ? " 버리기" : " 선택")}
              onPointerEnter={(e) => {
                if (e.pointerType === "mouse" && !e.currentTarget.disabled) setHover(id);
              }}
              onPointerLeave={() => setHover(null)}
              onPointerCancel={() => setHover(null)}
              onClick={() => select(id)}
            >
              <Tile id={id} />
            </button>
          ))}
          <Melds p={p} seat={g.seat ?? 0} />
        </div>
      </div>
      {watch ? (
        <div className="watch control">
          <button
            title={g.paused ? "재생" : "일시정지"}
            onClick={() => send("pause")}
          >
            {g.paused ? <Play /> : <Pause />}
            {g.paused ? "재생" : "일시정지"}
          </button>
          {g.paused && (
            <button onClick={() => send("step")}>
              <StepForward />한 수
            </button>
          )}
          {[1.5, 0.6, 0.12].map((delay, i) => (
            <button
              className={g.delay === delay ? "on" : ""}
              key={delay}
              onClick={() => send("speed", { delay })}
            >
              {["0.5×", "1×", "3×"][i]}
            </button>
          ))}
        </div>
      ) : (
        <div ref={controls} className={"control" + (distinct.size > 3 ? " many" : "")}>
          {discard && (
            <div className="prompt">
              <i />
              {automatic
                ? "리치 · " + tileName(c[0].tiles[0]) + " 자동 쯔모기리"
                : reach
                  ? "리치할 패를 선택하세요"
                  : pick == null
                    ? "버릴 패를 선택하세요"
                    : tileName(pick) + " 선택 · 한 번 더 누르면 버립니다"}
            </div>
          )}
          {!discard &&
            [...distinct.values()].map((j) => {
              const x = c[j];
              return (
                <button
                  className={(j === 0 ? "muted" : "gold") + (j === recommended ? " recommended" : "")}
                  key={j}
                  aria-label={[actionName(x, g.log), ...x.tiles.map(tileName)].join(" ")}
                  disabled={busy}
                  onClick={() => send("play", { index: j })}
                >
                  {actionName(x, g.log)}{" "}
                  {x.tiles.map((id) => (
                    <Tile key={id} id={id} />
                  ))}
                </button>
              );
            })}
          {riichi && (
            <button
              className={!reach && suggested?.kind === "riichi" ? "gold recommended" : "gold"}
              onClick={() => {
                setReach(!reach);
                setHover(null);
                setPick(null);
              }}
            >
              {reach ? "취소" : "리치"}
            </button>
          )}
          {g.phase === "play" && !c.length && (
            <div className="prompt">
              <i className="wait" />
              {g.turn == null ? "응답 대기 중" : nameOf(g, g.turn) + "의 차례"}
            </div>
          )}
          {pick != null && discard && (
            <button
              className="gold compact"
              disabled={busy}
              onClick={() => select(pick)}
            >
              {reach ? "리치" : "버리기"}
            </button>
          )}
        </div>
      )}
      {g.mode === "solo" && c.length > 0 && !automatic && (
        <button
          className="hint"
          disabled={busy}
          aria-pressed={!!suggested}
          title={suggested ? "힌트 끄기" : "AI 힌트 보기"}
          onClick={() => send("hint")}
        >
          <Lightbulb size={18} />
          {suggested ? "추천 · " + hintLabel : "AI 힌트"}
        </button>
      )}
    </>
  );
}

export function Board({ g, send, busy, tip, open, notify }) {
  const [marks, setMarks] = useState(preferences.getItem("marks") !== "off");
  const [match, setMatch] = useState(null);
  const base = g.seat ?? 0;
  return (
    <MatchingFace.Provider value={match}>
      <main className={"board " + (g.mode === "watch" ? "spectate" : "")}>
        <Landscape />
        <div className="inset" />
        {[0, 1, 2, 3].map((i) => (
          <i key={i} className={"corner c" + i} />
        ))}
        <div className="dora">
          <span>도라 표시패</span>
          <div>
            {Array.from({ length: 5 }, (_, j) => (
              <Tile key={j} id={g.dora[j]} />
            ))}
          </div>
          <button
            className="legend"
            aria-pressed={marks}
            aria-label="버림패 구분 표시"
            onClick={() => {
              setMarks(!marks);
              preferences.setItem("marks", marks ? "off" : "on");
              notify(marks ? "버림패 구분 끔" : "버림패 구분 켬");
            }}
          >
            <i className="mark hand-mark" />
            테다시
            <i className="mark drawn-mark" />
            쯔모기리
          </button>
        </div>
        <div className="counters">
          <div title={"공탁 " + fmt(g.sticks * 1000) + "점"}>
            <b className="stick red" /> 공탁 {g.sticks}
          </div>
          <div title={"본장 가산점 " + fmt(g.honba * 300) + "점"}>
            <b className="stick" /> {g.honba}본장
          </div>
        </div>
        {[1, 2, 3].map((pos) => (
          <Opponent key={pos} g={g} i={(base + pos) % 4} pos={pos} />
        ))}
        <Compass g={g} base={base} />
        {[0, 1, 2, 3].map((pos) => (
          <River
            key={pos}
            marks={marks}
            notify={notify}
            g={g}
            i={(base + pos) % 4}
            pos={pos}
          />
        ))}
        <Hand
          open={open}
          setMatch={setMatch}
          key={g.code + g.version}
          g={g}
          send={send}
          tip={tip}
          busy={busy}
        />
        {g.mode === "friends" && (
          <button className="friends" onClick={() => open("people")}>
            <Users />
            {g.code}
          </button>
        )}
      </main>
    </MatchingFace.Provider>
  );
}

const drawLabels = {
  exhaustive: "유국",
  nm: "유국만관",
  yao9: "구종구패",
  kaze4: "사풍연타",
  reach4: "사가리치",
  kan4: "사깡산료",
  ron3: "삼가화 · 유국",
};

// Ordered by the engine's YAKUS list. Wind pairs can earn both entries.
const yakuNames = [
  "멘젠쯔모", "리치", "일발", "창깡", "영상개화", "해저로월", "하저로어",
  "핑후", "탕야오", "이페코",
  "자풍 동", "자풍 남", "자풍 서", "자풍 북",
  "장풍 동", "장풍 남", "장풍 서", "장풍 북", "백", "발", "중",
  "더블 리치", "치또이쯔", "찬타", "일기통관", "삼색동순", "삼색동각",
  "산깡쯔", "또이또이", "산안커", "소삼원", "혼노두", "량페코", "준찬타",
  "혼일색", "청일색", "인화", "천화", "지화", "대삼원", "스안커", "스안커 단기",
  "자일색", "녹일색", "청노두", "구련보등", "순정구련보등", "국사무쌍",
  "국사무쌍 13면", "대사희", "소사희", "스깡쯔", "도라", "우라도라", "적도라",
];
const limits = ["", "만관", "하네만", "배만", "삼배만", "헤아림 역만"];
const roundLabel = (round) =>
  dirs[Math.floor(round / 4)] + " " + ((round % 4) + 1) + "국";

function WinDetails({ g, win }) {
  const title = (
    <b>
      {nameOf(g, win.seat)} · {actionName(win, g.log)}
      {win.from != null ? " (" + nameOf(g, win.from) + " 방총)" : ""}
    </b>
  );
  if (!win.yaku) return title;
  const bonus = win.honba_points + win.pot;
  const label = win.yakuman
    ? (win.yakuman > 1 ? win.yakuman + "배 " : "") + "역만"
    : win.han + "판 " + win.fu + "부" +
      (win.limit ? " · " + limits[win.limit] : "");
  return (
    <section className="win-card">
      <div className="win-header">{title}<strong>{fmt(win.hand_points)}점</strong></div>
      <div className="hand-value">{label}</div>
      <div className="revealed" aria-label="화료 손패">
        {win.concealed.map((id) => <Tile key={id} id={id} />)}
        <span className="winning-tile"><Tile id={win.tiles[0]} glow /></span>
        <Melds p={g.players[win.seat]} seat={win.seat} />
      </div>
      <div className="yaku-list">
        {win.yaku.map(([id, han]) => (
          <span className={id >= 52 ? "dora-value" : ""} key={id}>
            {yakuNames[id]} <b>{win.yakuman ? (han === 26 ? "더블 역만" : "역만") : han + "판"}</b>
          </span>
        ))}
      </div>
      <div className="payers">
        {win.honba_points ? "지불액(본장 포함)" : "지불액"}
        {win.payments.map((cost, i) => cost > 0 && (
          <span key={i}>{nameOf(g, i)} {fmt(cost)}점</span>
        ))}
      </div>
      {bonus > 0 && (
        <div className="bonuses">
          {win.honba_points > 0 && <span>{g.honba}본장 +{fmt(win.honba_points)}</span>}
          {win.pot > 0 && <span>공탁 {win.pot / 1000}개 +{fmt(win.pot)}</span>}
          <b>수령 합계 {fmt(win.received)}점</b>
        </div>
      )}
    </section>
  );
}

export function Results({ g, send, start, close }) {
  const over = g.phase === "end",
    result = g.result;
  const showdown = ["exhaustive", "nm"].includes(result.draw);
  const sort = [0, 1, 2, 3].sort((a, b) =>
    over ? result.points[b] - result.points[a] : g.scores[b] - g.scores[a],
  );
  return (
    <Modal
      close={close}
      title={
        roundLabel(g.round) + " " + g.honba + "본장" +
        (over ? " · 대국 종료" : " 결과")
      }
    >
      {result.wins.length > 1 && (
        <div className="multi-ron">
          <b>{result.wins.length === 3 ? "트리플론" : "더블론"}</b>
          <span>{nameOf(g, result.wins[0].from)} 방총 · 총 {fmt(result.wins.reduce((sum, w) => sum + w.payments[w.from], 0))}점 지불</span>
        </div>
      )}
      <div className={showdown ? "result draw-sheet" : "result"}>
        {result.wins.length
          ? result.wins.map((x) => <WinDetails key={x.seat} g={g} win={x} />)
          : drawLabels[result.draw] || "유국"}
        {showdown && <span>텐파이 {result.tenpai.length}명</span>}
      </div>
      {result.wins.length > 0 && (
        <div className="ura">
          도라 표시패
          {g.dora.map((id) => <Tile key={id} id={id} />)}
          {result.ura.length > 0 && <span>우라도라 표시패</span>}
          {result.ura.map((id) => (
            <Tile id={id} key={id} />
          ))}
        </div>
      )}
      {over && <h3>{tableLabel(g)} · 최종 정산</h3>}
      {sort.map((i, j) => {
        const delta = result.delta[i];
        const ready = showdown && result.tenpai.includes(i);
        const p = g.players[i];
        return (
          <div className="standing" key={i}>
            <div className="person">
              <b>{j + 1}</b>
              <Portrait id={g.avatars?.[i] ?? i} />
              <div className="result-name">
                <div>
                  {nameOf(g, i)}
                  {g.seat === i ? " (나)" : ""}
                </div>
                {over && <small>{result.points[i] > 0 ? "+" : ""}{result.points[i].toFixed(1)} pt </small>}
                {showdown && (
                  <small className={ready ? "ready" : ""}>
                    {result.nagashi.includes(i) && <b>유국만관 · </b>}
                    {ready ? "텐파이" : "노텐"}
                  </small>
                )}
              </div>
              <strong>{fmt(g.scores[i])}</strong>
              <b className={delta < 0 ? "negative" : "positive"}>
                {delta > 0 ? "+" : ""}
                {fmt(delta)}
              </b>
            </div>
            {ready && (
              <div
                className="revealed"
                aria-label={nameOf(g, i) + " 텐파이 손패"}
              >
                {p.hand.map((id) => (
                  <Tile key={id} id={id} />
                ))}
                <Melds p={p} seat={i} />
              </div>
            )}
          </div>
        );
      })}
      {result.next_round != null && (
        <div className="next-round">
          {result.next_round >= (g.long ? 8 : 4) && <b>연장전</b>}
          다음 · {roundLabel(result.next_round)} {result.next_honba}본장
          <b>{result.next_round === g.round ? "연짱 · 친 유지" : "친 교대"}</b>
          {g.sticks > 0 && " · 공탁 " + g.sticks + "개 이월"}
        </div>
      )}
      {over ? (
        <button className="gold wide" onClick={start}>
          {close ? "처음부터 보기" : "새 대국"}
        </button>
      ) : g.host ? (
        <button className="gold wide" onClick={() => send("next")}>
          다음 국 <ChevronRight />
        </button>
      ) : (
        <p>방장이 다음 국을 시작할 때까지 기다려 주세요.</p>
      )}
    </Modal>
  );
}

let audio;
function clickSound() {
  try {
    audio ??= new AudioContext();
    audio.resume();
    const t = audio.currentTime;
    for (const [f, d] of [
      [760, 0],
      [1320, 0.027],
    ]) {
      let o = audio.createOscillator(),
        v = audio.createGain();
      o.frequency.value = f;
      v.gain.setValueAtTime(0.09, t + d);
      v.gain.exponentialRampToValueAtTime(0.0001, t + d + 0.065);
      o.connect(v);
      v.connect(audio.destination);
      o.start(t + d);
      o.stop(t + d + 0.07);
    }
  } catch {}
}

async function request(payload) {
  let r;
  try {
    r = await fetch("./api", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
  } catch {
    throw Error("마작 서버와 연결이 끊겼습니다. 연결 상태를 확인해 주세요.");
  }
  const result = await r.json();
  // The live API returns localized messages. Only these two failures
  // invalidate the saved seat. Other request errors can be temporary.
  if (r.status === 400 && payload.cmd === "view" &&
      ["대국실을 찾을 수 없습니다.", "입장 정보가 만료되었습니다."].includes(result.error))
    return { unavailable: result.error };
  if (!r.ok) throw Error(result.error || "서버에 연결할 수 없습니다.");
  return result;
}
const parameters = new URLSearchParams(location.search),
  invite = parameters.get("room") || "";
const seatSession = roomSession("mj");
const root = document.getElementById("root");
const saved = root && seatSession.load(invite);
function App() {
  const [g, setG] = useState(null),
    [modal, open] = useState(invite && saved?.code !== invite ? "join" : saved ? null : "new");
  const [name, setName] = useState(preferences.getItem("name") || ""),
    [avatar, setAvatar] = useState(
      Number(preferences.getItem("mj-avatar") || 0),
    ),
    [code, setCode] = useState(invite),
    [ruleset, setRuleset] = useState(preferences.getItem("mj-rules") === "majsoul" ? "majsoul" : "tenhou"),
    [long, setLong] = useState(false);
  const [tip, setTip] = useState(null),
    [busy, setBusy] = useState(false),
    [error, setError] = useState(""),
    [toast, tell] = useState("");
  const [sound, setSound] = useState(preferences.getItem("sound") !== "off"),
    [full, setFull] = useState(false);
  const active = useRef(null),
    lock = useRef(false),
    poll = useRef(false),
    soundOn = useRef(sound);
  soundOn.current = sound;
  function update(r) {
    let a = active.current;
    if (r.code !== a?.code || r.version !== a?.version) {
      if (a && soundOn.current && r.log?.length > a.log?.length) clickSound();
      setTip(null);
      // A draw can increase honba even when the dealer changes. Remember
      // confirmed continuations across a refresh in this tab.
      if (r.phase === "round" && r.result.next_round === r.round) {
        tab.setItem("mj-renchan", [r.code, r.round, r.result.next_honba].join("/"));
      } else if (r.phase === "play" && a?.code === r.code &&
                 a.round === r.round && a.honba < r.honba) {
        tab.setItem("mj-renchan", [r.code, r.round, r.honba].join("/"));
      }
    }
    r.renchan = r.honba > 0 && (r.round === 0 ||
      tab.getItem("mj-renchan") === [r.code, r.round, r.honba].join("/"));
    if (r.hint != null) setTip(r.hint);
    active.current = r;
    setG(r);
    setError("");
    if (a?.token !== r.token) seatSession.remember(r);
  }
  function applyView(r, seat) {
    if (!r.unavailable) {
      update(r);
      return;
    }
    active.current = null;
    seatSession.forget(seat);
    setG(null);
    const expired = r.unavailable === "입장 정보가 만료되었습니다.";
    if (expired) setCode(seat.code);
    open(expired || invite ? "join" : "new");
    setError(expired
      ? "이 탭의 좌석 정보가 만료됐어요. 대국 시작 전이라면 다시 입장할 수 있어요."
      : "대국실을 찾을 수 없어요. 최신 초대 링크나 방 코드를 확인해 주세요.");
  }
  async function refresh() {
    let a = active.current;
    if (!a || poll.current || lock.current) return;
    poll.current = true;
    try {
      let r = await request({ cmd: "view", token: a.token, code: a.code });
      if (active.current === a && !lock.current) applyView(r, a);
    } catch (e) {
      if (active.current === a) setError(e.message);
    } finally {
      poll.current = false;
    }
  }
  async function send(cmd, data = {}) {
    if (lock.current) return;
    if (cmd === "hint" && tip != null) {
      setTip(null);
      return;
    }
    const a = active.current;
    lock.current = true;
    setBusy(true);
    try {
      let r = await request({
        cmd,
        token: cmd === "join" ? seatSession.tokenFor(data.code) : a?.token,
        code: a?.code,
        version: a?.version,
        ...data,
      });
      if (cmd === "leave") {
        seatSession.forget(a);
        active.current = null;
        setG(null);
        open("new");
        return;
      }
      if (cmd === "new") preferences.setItem("mj-rules", r.rules);
      if (cmd === "new" || cmd === "join") {
        if (a && a.code !== r.code) {
          seatSession.forget(a);
          request({ cmd: "leave", code: a.code, token: a.token }).catch(
            () => {},
          );
        }
        history.replaceState({}, "", location.pathname);
      }
      if (["new", "join", "profile"].includes(cmd)) {
        preferences.setItem("name", name.trim());
        preferences.setItem("mj-avatar", String(avatar));
        open(null);
      }
      update(r);
    } catch (e) {
      setError(e.message);
      if (!a && !modal) open("new");
    } finally {
      lock.current = false;
      setBusy(false);
    }
  }
  const create = (mode) => send("new", { name, mode, long, avatar, rules: ruleset });
  const submitDraw = useEffectEvent((snapshot) => {
    if (active.current === snapshot) send("play", { index: 0 });
  });
  useEffect(() => {
    if (!forcedTsumogiri(g)) return;
    // Keep the draw visible briefly. A failed POST waits for a fresh view.
    const timer = setTimeout(() => submitDraw(g), 350);
    return () => clearTimeout(timer);
  }, [g]);
  useEffect(() => {
    let id,
      retry,
      alive = true;
    async function reconnect() {
      if (!alive || active.current || lock.current) return;
      try {
        const r = await request({ cmd: "view", ...saved });
        if (!alive || active.current || lock.current) return;
        applyView(r, saved);
      } catch (e) {
        if (!alive || active.current || lock.current) return;
        setError(e.message + " 다시 연결하고 있습니다…");
        retry = setTimeout(reconnect, 1500);
      }
    }
    if (!modal && saved) reconnect();
    async function loop() {
      const a = active.current;
      await refresh();
      if (alive)
        id = setTimeout(
          loop,
          !a || a.phase === "lobby" || a.choices?.length || a.paused
            ? 1100
            : 185,
        );
    }
    id = setTimeout(loop, 300);
    function size() {
      setFull(!!document.fullscreenElement);
    }
    document.addEventListener("fullscreenchange", size);
    function key(e) {
      if (e.key === "Escape" && active.current) open(null);
    }
    window.addEventListener("keydown", key);
    return () => {
      alive = false;
      clearTimeout(id);
      clearTimeout(retry);
      document.removeEventListener("fullscreenchange", size);
      window.removeEventListener("keydown", key);
    };
  }, []);
  function note(text) {
    tell(text);
    setTimeout(() => tell(""), 2300);
  }
  async function copy(text) {
    try {
      await navigator.clipboard.writeText(text);
      note("복사했습니다");
    } catch {
      window.prompt("복사할 내용", text);
    }
  }
  const close = () => {
    open(g ? null : "new");
    setError("");
  };
  function openPanel(which) {
    if (which === "profile") {
      setName(preferences.getItem("name") || "");
      setAvatar(g.avatars?.[g.seat] ?? g.seat);
    }
    open(which);
  }
  const personName = (
    <>
      {preferences.temporary && <p>{storageWarning}</p>}
      <label>
        이름
        <input
          maxLength={10}
          placeholder={
            modal === "profile"
              ? g?.names[g.seat]
              : "비우면 플레이어 + 좌석 번호"
          }
          value={name}
          onChange={(e) => setName(e.target.value)}
        />
      </label>
      <div className="avatars" role="group" aria-label="캐릭터 선택">
        {portraits.map((label, id) => (
          <button
            key={id}
            aria-pressed={id === avatar}
            onClick={() => setAvatar(id)}
          >
            <Portrait id={id} />
            {label}
          </button>
        ))}
      </div>
    </>
  );
  const rules = (
    <div className="settings">
    <div className="tabs" role="group" aria-label="대국 규칙">
      {Object.entries(ruleNames).map(([id, label]) => (
        <button key={id} aria-pressed={ruleset === id}
          className={ruleset === id ? "selected" : ""}
          onClick={() => setRuleset(id)}>{label}</button>
      ))}
    </div>
    <p>{ruleset === "majsoul" ? "트리플론 인정 · 국사무쌍 안깡 창깡 허용 · 더블 역만" : "삼가화 유국 · 안깡 창깡 불가 · 특수 대기 1배 역만"}</p>
    <div className="tabs" role="group" aria-label="대국 길이">
      <button
        aria-pressed={!long}
        className={!long ? "selected" : ""}
        onClick={() => setLong(false)}
      >
        동풍전
      </button>
      <button aria-pressed={long} className={long ? "selected" : ""} onClick={() => setLong(true)}>
        반장전
      </button>
    </div>
    </div>
  );
  const people = g?.names.map((n, i) => (
    <div className="person" key={i}>
      <Portrait id={g.avatars?.[i] ?? i} />
      <span>
        {n || "AI · " + bots[i]}
        {g.seat === i ? " (나)" : ""}
      </span>
      {g.seat === i && (
        <button
          className="outline editProfile"
          onClick={() => openPanel("profile")}
        >
          프로필 변경
        </button>
      )}
      <strong>{winds[i]}</strong>
      {g.offline.includes(i) && g.phase !== "lobby" && <small>AI 대행</small>}
      {g.offline.includes(i) && g.host && g.phase === "lobby" && (
        <button onClick={() => send("ai", { index: i })}>빈자리로 변경</button>
      )}
    </div>
  ));
  return (
    <div className="app">
      <header>
        <div className="brand">
          <Moon />
          월하마작
        </div>
        {g && (
          <span className="type" aria-label="현재 대국 규칙">
            <b>{ruleNames[g.rules]}</b>
            <span>{g.long ? "반장전" : "동풍전"}</span>
          </span>
        )}
        <nav>
          <button
            className="icon"
            title={sound ? "소리 끄기" : "소리 켜기"}
            onClick={() => {
              if (!sound) clickSound();
              preferences.setItem("sound", sound ? "off" : "on");
              setSound(!sound);
            }}
          >
            {sound ? <Volume2 /> : <VolumeX />}
          </button>
          <button
            className="icon"
            title="대국 기록"
            onClick={() => open("record")}
          >
            <NotebookText />
          </button>
          <button className="icon" title="도움말" onClick={() => open("help")}>
            <CircleHelp />
          </button>
          {document.fullscreenEnabled && (
            <button
              className="icon expand"
              title="전체 화면"
              onClick={() =>
                document.fullscreenElement
                  ? document.exitFullscreen()
                  : document.documentElement.requestFullscreen()
              }
            >
              {full ? <Minimize /> : <Maximize />}
            </button>
          )}
          <div className="sep" />
          <button
            className="outline"
            onClick={() => open("friends")}
            title="친구와 대국"
          >
            <Users />
            <span>친구와 대국</span>
          </button>
          <button className="gold" onClick={() => open("new")}>
            <Plus />새 대국
          </button>
        </nav>
      </header>
      {g && g.phase !== "lobby" ? (
        <Board
          notify={note}
          g={g}
          open={openPanel}
          busy={busy}
          send={send}
          tip={tip}
        />
      ) : (
        <main className="board pending">
          <Landscape />
          {!g && !modal && "패를 섞고 있습니다…"}
        </main>
      )}
      {g?.phase === "lobby" && !modal && (
        <Modal title="친구와 대국">
          <p className="table-label">{tableLabel(g)}</p>
          <div className="invite">
            초대 코드
            <button onClick={() => copy(g.code)}>
              {g.code} <Copy />
            </button>
          </div>
          {people}
          <p>시작할 때 빈자리는 AI가 맡습니다. 대국 중 연결이 45초 끊기면 AI가 대신 둡니다.{" "}
            {preferences.temporary ? storageWarning : "같은 브라우저로 돌아오면 이어서 둘 수 있습니다."}
          </p>
          {["localhost", "127.0.0.1", "[::1]"].includes(location.hostname) && (
            <p className="localNotice">
              이 링크는 이 컴퓨터에서만 열려요. 친구는 접속 가능한 서버 주소에서
              초대 코드를 입력하세요.
            </p>
          )}
          <button
            className="outline wide"
            onClick={() => copy(inviteUrl(g.code))}
          >
            초대 링크 복사
          </button>
          {g.host ? (
            <button
              className="gold wide"
              onClick={() => send("start")}
              disabled={busy}
            >
              대국 시작
            </button>
          ) : (
            <p>방장의 시작을 기다리고 있습니다.</p>
          )}
          <button className="plain wide" onClick={() => send("leave")}>
            <LogOut />방 나가기
          </button>
        </Modal>
      )}
      {g?.result && !modal && (
        <Results g={g} send={send} start={() => open("new")} />
      )}
      {modal === "profile" && (
        <Modal title="내 프로필" close={close}>
          {personName}
          {!preferences.temporary && <p>
            이 브라우저에 이름과 캐릭터를 저장합니다. 이름을 비우면 좌석 번호로
            구분합니다.
          </p>}
          <button
            className="gold wide"
            disabled={busy}
            onClick={() => send("profile", { name, avatar })}
          >
            변경하기
          </button>
        </Modal>
      )}
      {modal === "new" && (
        <Modal title="새 대국" close={g ? close : undefined}>
          {personName}
          {rules}
          <button className="choice" onClick={() => create("solo")}>
            <Bot />
            혼자 두기 <small>나 + AI 3인</small>
            <ChevronRight />
          </button>
          <button className="choice" onClick={() => open("friends")}>
            <Users />
            친구와 대국 <small>최대 4인</small>
            <ChevronRight />
          </button>
          <button className="choice" onClick={() => create("watch")}>
            <Eye />
            AI 관전 <small>AI 4인</small>
            <ChevronRight />
          </button>
          {g && <p>새로 시작하면 현재 대국에서 나갑니다.</p>}
        </Modal>
      )}
      {(modal === "friends" || modal === "join") && (
        <Modal
          title={modal === "join" ? "대국실 입장" : "친구와 대국"}
          close={close}
        >
          {personName}
          {modal === "friends" && (
            <>
              {rules}
              <button className="gold wide" onClick={() => create("friends")}>
                초대 방 만들기
              </button>
            </>
          )}
          <label>
            초대 코드
            <input
              placeholder="6자리 코드"
              maxLength={6}
              value={code}
              onChange={(e) => setCode(e.target.value.toUpperCase())}
            />
          </label>
          <button
            className="outline wide"
            disabled={code.length !== 6 || busy}
            onClick={() => send("join", { name, code, avatar })}
          >
            코드로 입장
          </button>
        </Modal>
      )}
      {modal === "people" && g && (
        <Modal title="대국 참여자" close={close}>
          <p className="table-label">{tableLabel(g)}</p>
          {people}
          <p className="localNotice">
            방을 나가면 자리를 반납해 이 대국에 다시 들어올 수 없어요.
            {preferences.temporary ? storageWarning : " 잠시 자리를 비울 때는 탭만 닫으세요."}
          </p>
          <button className="outline wide" onClick={() => send("leave")}>
            방 나가기
          </button>
        </Modal>
      )}
      {modal === "record" && (
        <Modal title="이번 국 기록" close={close}>
          {!g?.log?.length ? (
            <p>아직 공개된 행동이 없습니다.</p>
          ) : (
            g.log
              .slice()
              .reverse()
              .map((a, i) => (
                <div key={i} className="record">
                  <span>{nameOf(g, a.seat)}</span>
                  {a.kind === "discard" ? "" : actionName(a, g.log)}{" "}
                  {a.tsumogiri != null
                    ? sourceName(a.tsumogiri)
                    : a.kind === "discard"
                      ? "버림"
                      : ""}
                  <div>
                    {a.tiles.map((id) => (
                      <Tile key={id} id={id} />
                    ))}
                  </div>
                </div>
              ))
          )}
        </Modal>
      )}
      {modal === "help" && (
        <Modal title="대국 도움말" close={close}>
          <h3>패 버리기</h3>
          <p>
            버릴 패를 선택한 뒤 같은 패를 다시 누르거나 버리기 버튼을 누르세요.
            손패에 마우스를 올리거나 한 번 누르면 같은 패가 청록색으로 표시됩니다.
            적5와 일반 5는 같은 종류로 표시됩니다.
            혼자 두기에서 AI 힌트를 누르면 추천하는 패나 행동이 강조됩니다.
            힌트를 한 번 더 누르면 꺼집니다.
          </p>
          <h3>버림패 읽기</h3>
          <p>
            금색 점은 손에서 고른 테다시, 파란 선은 방금 뽑은 패를 그대로 버린
            쯔모기리입니다. 왼쪽 위 범례로 표시를 켜고 끌 수 있습니다. 버림패를
            누르면 구분을 확인할 수 있습니다.
          </p>
          <h3>울기와 화료</h3>
          <p>
            치, 퐁, 깡, 론, 쯔모가 가능하면 선택지가 표시됩니다. 선택지는
            순서대로 뜹니다. 퐁을 패스하면 대명깡이나 치가 이어질 수 있습니다.
            상대가 가깡한 패로 화료할 수 있으면 론 · 창깡이 표시됩니다.
          </p>
          <h3>리치 후 자동 쯔모기리</h3>
          <p>
            리치 버튼을 누르고 선언패를 직접 고르세요. 이후에는 방금 뽑은 패를
            자동으로 버립니다. 쯔모, 론 또는 대기가 바뀌지 않는 안깡이 가능하면
            선택할 때까지 기다립니다.
          </p>
          <h3>{g ? tableLabel(g) : "대국 규칙"}</h3>
          <p>
            4인 리치마작 · 25,000점 시작 · 적도라 3장 · 쿠이탕 허용. 동풍전과
            반장전을 지원합니다. 천봉룰은 세 명이 동시에 론하면 유국입니다.
            작혼룰은 세 명 모두 화료하며 국사무쌍의 안깡 창깡을 허용합니다.
          </p>
          <h3>친구와 대국 · AI 관전</h3>
          <p>
            같은 서버에 접속한 친구에게 방 코드를 공유하세요. 새 대국에서 AI
            관전을 선택하면 모든 손패와 모델의 행동을 볼 수 있습니다.
          </p>
        </Modal>
      )}
      {(error || toast) && (
        <button
          role="alert"
          className={error ? "toast" : "toast info"}
          onClick={() => {
            if (error) setError("");
            tell("");
          }}
        >
          {error || toast}
        </button>
      )}
    </div>
  );
}

if (root) createRoot(root).render(<App />);
