import React, { useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import { ChevronLeft, ChevronRight, Trophy } from "lucide-react";
import { Board, Results } from "./app";
import "./replay.css";

const matches = window.mahjongReplay.matches;
const pairedWalls = matches[0].rounds.filter((r, i) =>
  r.wall === matches[1].rounds[i]?.wall
).length;
const roundLabel = (f) =>
  ["동","남","서","북"][Math.floor(f.round / 4)] +
  (f.round % 4 + 1) + "국 " + f.honba + "본장";

function playerName(match, seat) {
  return (match.astra.includes(seat) ? "Astra " : "기존 AI ") + (seat < 2 ? "A" : "B");
}

function Comparison({ close, select }) {
  return (
    <div className="overlay">
      <section role="dialog" aria-label="대국 비교" className="modal compare">
        <div className="modalHead">
          <h2>두 반장 비교</h2>
          <button className="outline" onClick={close}>닫기</button>
        </div>
        <p>두 판에서 배패 순서와 136장이 모두 같은 패산은 {pairedWalls}개예요.
          반장을 바꾸면 같은 패산의 첫 수로 이동해요. 짝이 없으면 동1국부터 시작해요.</p>
        {matches.map((match, i) => {
          const end = match.rounds.at(-1).frames.at(-1);
          const order = [0,1,2,3].sort((a,b) => end.scores[b] - end.scores[a]);
          return (
            <section key={i}>
              <h3>{i + 1}판 · {match.rounds.length}국</h3>
              <table>
                <thead><tr><th>시작 자리</th><th>점수</th><th>화료</th><th>방총</th><th>리치</th></tr></thead>
                <tbody>
                  {order.map(s => {
                    const r = match.stats[s];
                    return <tr key={s} className={match.astra.includes(s) ? "astra" : ""}>
                      <td>{"동남서북"[s]}　{playerName(match, s)}</td>
                      <td>{end.scores[s].toLocaleString("en-US")}</td>
                      <td>{(r.ron || 0) + (r.tsumo || 0)}</td>
                      <td>{r.deal_in || 0}</td><td>{r.riichi || 0}</td>
                    </tr>;
                  })}
                </tbody>
              </table>
              <div className="round-links">
                {match.rounds.map((r, j) =>
                  <button key={j} className="outline" onClick={() => select(i,j)}>
                    #{j + 1} · {roundLabel(r.frames[0])}
                  </button>)}
              </div>
            </section>
          );
        })}
      </section>
    </div>
  );
}

function Replay() {
  const [table, setTable] = useState(0);
  const [round, setRound] = useState(0);
  const [index, setIndex] = useState(0);
  const [paused, setPaused] = useState(true);
  const [delay, setDelay] = useState(0.6);
  const [show, setShow] = useState(false);
  const [compare, setCompare] = useState(false);
  const match = matches[table];
  const hand = match.rounds[round];
  const last = hand.frames.length - 1;
  const final = match.rounds.length - 1;
  const g = {
    ...hand.frames[index],
    renchan: round > 0 && match.rounds[round - 1].frames[0].round === hand.frames[0].round,
    mode: "watch", seat: null, host: true, long: true, rules: "tenhou",
    offline: [], code: "replay", version: index, paused, delay,
    log: hand.actions.slice(0, index),
    names: [0, 1, 2, 3].map((i) => playerName(match, i)),
    avatars: [0, 1, 2, 3].map((i) => match.astra.includes(i) ? 4 : 0),
  };
  function jump(r, i = 0) {
    setPaused(true);
    setRound(r);
    setIndex(i);
    setShow(i === match.rounds[r].frames.length - 1);
  }
  function step() {
    if (index === last) return jump(round === final ? 0 : round + 1);
    setIndex(index + 1);
    if (index + 1 === last) {
      setPaused(true);
      setShow(true);
    }
  }
  function send(cmd, data) {
    if (cmd === "pause") {
      if (index === last) step();
      setPaused(!paused);
    }
    if (cmd === "step") step();
    if (cmd === "speed") setDelay(data.delay);
    if (cmd === "next") jump(round + 1);
  }
  useEffect(() => {
    if (paused) return;
    const timer = setTimeout(step, delay * 1000);
    return () => clearTimeout(timer);
  }, [paused, delay, index, round]);
  return (
    <div className="app replay">
      <header>
        <b>Astra × 기존 AI</b>
        <select aria-label="반장 선택" value={table} onChange={(e) => {
          const other = Number(e.target.value);
          const paired = matches[other].rounds.findIndex(r => r.wall === hand.wall);
          setTable(other);
          setPaused(true);
          setShow(false);
          setRound(Math.max(0, paired));
          setIndex(0);
        }}>
          <option value={0}>1판 · Astra 동서</option>
          <option value={1}>2판 · Astra 남북</option>
        </select>
        <select aria-label="국 선택" value={round} onChange={(e) => jump(Number(e.target.value))}>
          {match.rounds.map((r, i) =>
            <option key={i} value={i}>{roundLabel(r.frames[0])}</option>)}
        </select>
        <button className="outline" onClick={() => jump(round, last)}>국 결과</button>
        <button className="gold" onClick={() => jump(final, match.rounds[final].frames.length - 1)}>
          <Trophy />최종 순위
        </button>
      </header>
      <Board g={g} send={send} busy={false} />
      <footer>
        <button title="이전 수" disabled={!index} onClick={() => jump(round, index - 1)}>
          <ChevronLeft />
        </button>
        <input aria-label="수순" type="range" value={index} min="0" max={last}
          onChange={(e) => jump(round, Number(e.target.value))} />
        <button title="다음 수" onClick={() => { setPaused(true); step(); }}><ChevronRight /></button>
        <span>{index} / {last}</span>
        <button className="outline" onClick={() => { setPaused(true); setCompare(true); }}>대국 비교</button>
      </footer>
      {compare && <Comparison close={() => setCompare(false)} select={(i,j) => {
        setCompare(false);
        setTable(i);
        setIndex(0);
        setRound(j);
      }} />}
      {show && g.result && (
        <Results g={g} send={send} close={() => setShow(false)} start={() => jump(0)} />
      )}
    </div>
  );
}
createRoot(document.getElementById("viewer")).render(<Replay />);
