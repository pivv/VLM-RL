import React from "react";

export function Moon() {
  return (
    <svg viewBox="0 0 64 56" width="54" fill="none" aria-hidden="true">
      <path
        fill="#f4d399"
        d="M48 32A22 22 0 1 0 9 32A21 21 0 0 1 41 8 23 23 0 0 0 48 32"
      />
      <path fill="#edb969" d="M7 37 22 21l7 8 6-5 15 15-15-9-5 5-9-8z" />
      <path
        stroke="#e9c183"
        strokeWidth="1.8"
        strokeLinecap="round"
        d="M2 40h32m-22 4h38m-26 4h14m4-10h14a3 3 0 1 0-3-3m-15 0h9"
      />
      <path fill="#fff0c5" d="M49 4q0 8 6 8-6 0-6 8 0-8-6-8 6 0 6-8" />
    </svg>
  );
}

// Original animal portraits for the four seats.
export function Portrait({ id }) {
  const bg = ["#89c7bb", "#e5815e", "#9cabc8", "#dba34e", "#b85787"][id];
  const ink = "#192734",
    ivory = "#fff2d5";
  return (
    <svg className="portrait" viewBox="0 0 80 80" aria-hidden="true">
      <circle cx="40" cy="40" r="40" fill={bg} />
      <circle cx="49" cy="27" r="23" fill={ivory} opacity=".28" />
      <path
        d="M6 28l6-2 2-6 2 6 6 2-6 2-2 6-2-6zm55-11 4-2 2-4 1 4 4 2-4 1-1 4-2-4z"
        fill="#fff2ce"
      />
      <g stroke={ink} strokeWidth="1.6" strokeLinejoin="round">
        {id === 0 && (
          <>
            <path
              fill={ink}
              d="M12 80Q13 67 23 61C9 53 16 36 14 14Q24 16 31 26Q40 23 50 26Q60 15 66 15L64 37Q71 55 56 62Q65 67 67 80Z"
            />
            <path fill="#eea58d" d="M19 23l9 5-8 5zM60 22l-9 6 8 5z" />
            <path
              fill="#f4d48a"
              d="M22 39q10-4 12 5-9 6-12-5m36 0q-10-4-12 5 9 6 12-5"
            />
            <path d="M29 40v5m22-5v5" strokeWidth="2.6" />
            <path d="M36 49q4-2 8 0l-4 4z" fill="#e9a38c" />
            <path
              stroke={ivory}
              strokeWidth="1"
              d="M25 49 8 46m17 6-17 2m46-4 17-4m-17 7 18 2M35 55q3 2 5-1 2 3 5 1"
            />
            <path stroke="#df6656" strokeWidth="5" d="M21 62q17 8 38 0" />
            <circle cx="40" cy="68" r="5" fill="#fdcf66" />
          </>
        )}
        {id === 1 && (
          <>
            <path
              fill={ivory}
              d="M19 80q0-15 10-20L11 50l8-14-3-23 18 12q6-2 12 0l18-12-3 23 8 14-18 10q9 5 10 20"
            />
            <path d="m19 20 12 9-9 6zm42 0-12 9 9 6z" fill="#e46d4b" />
            <path
              fill="#d6462d"
              stroke="none"
              d="m40 27-4 7 4 10 4-10zm-21 9q8 6 17 7-10-10-17-7m42 0q-8 6-17 7 10-10 17-7M15 49l11-3-8 6zm50 0-11-3 8 6z"
            />
            <path
              fill={ink}
              d="M24 40q7 3 11 6-8 1-11-6m32 0q-7 3-11 6 8 1 11-6M37 52h6l-3 3z"
            />
            <path d="M37 58q3-2 6 0M24 62l18 17 13-16" fill="none" />
            <path fill="#b43932" d="M12 80q3-12 12-15l19 16zm42-16 14 16H38z" />
          </>
        )}
        {(id === 2 || id === 4) && (
          <>
            <path
              fill={id === 4 ? "#ffcad9" : ivory}
              d="M16 80q0-13 12-18-18-11-5-28C12 6 25-7 35 29h9C49-4 67 2 55 35q13 18-4 27 12 6 13 18"
            />
            <path
              fill={id === 4 ? "#f37dad" : "#ecac9e"}
              stroke="none"
              d="M26 32q-6-37 6-3zm21-3q11-34 6 4z"
            />
            <path
              fill={id === 4 ? "#d83e7d" : "#526092"}
              d="M14 80 23 64l16 11 17-11 11 16"
            />
            <path d="M27 42v4m25-4v4" strokeWidth="4.5" strokeLinecap="round" />
            <path d="m37 48 5 0-2 2zM35 52q3 3 5-1 2 4 4 1" fill="none" />
            <circle
              cx="24"
              cy="50"
              r="4"
              stroke="none"
              fill={id === 4 ? "#f987ad" : "#e5a098"}
            />
            <circle
              cx="55"
              cy="50"
              r="4"
              stroke="none"
              fill={id === 4 ? "#f987ad" : "#e5a098"}
            />
            <path d="M34 29l-6-9 11 3 8-3-1 10z" fill="#efc570" />
          </>
        )}
        {id === 3 && (
          <>
            <circle cx="22" cy="30" r="11" fill="#70402a" />
            <circle cx="58" cy="30" r="11" fill="#70402a" />
            <path
              fill="#a4603b"
              d="M9 80q3-12 14-17C-8 40 49 0 65 38q13 18-8 25 11 5 14 17"
            />
            <path fill="#ffdfaa" d="M17 46q22-11 46 0c-1 26-45 26-46 0" />
            <path
              fill="#392723"
              d="M13 49q8-15 19-10h16q14-4 19 10-11 10-27-1-14 10-27 1"
            />
            <path
              d="M22 47q5-6 10-1m16 0q5-5 10 1"
              stroke="#fdce77"
              fill="none"
            />
            <path fill={ink} d="M35 51q5-4 10 0l-5 5z" />
            <path fill="#659750" d="M38 24Q31 9 55 10q0 17-17 14z" />
            <path d="m35 28 12-12" />
            <path d="M25 65q15 7 30 0l8 8q-17 6-44 0z" fill="#ab3529" />
          </>
        )}
      </g>
    </svg>
  );
}

function Pine({ x, y, s }) {
  return (
    <g transform={`translate(${x} ${y}) scale(${s})`} fill="currentColor">
      <path d="M0 0C-2-45 19-55 6-81l3 0q10 21 3 42L42-68 14-33Q4-14 8 0M6-26l-32-24 35 20M10-46l-25-29 27 25" />
      {[
        [6, -78, 20],
        [-15, -68, 17],
        [20, -60, 22],
        [-25, -46, 23],
        [39, -55, 17],
        [24, -30, 15],
      ].map(([cx, cy, r]) => (
        <path
          key={cx}
          transform={`translate(${cx} ${cy}) scale(${r / 20})`}
          d="M-27 2q-2-5 9-6-1-7 10-5 3-8 12-2 8-4 12 4 12 0 10 7L7 3-5 1-9 4z"
        />
      ))}
    </g>
  );
}

export function Landscape() {
  return (
    <svg
      className="land"
      viewBox="0 0 1440 800"
      preserveAspectRatio="none"
      aria-hidden="true"
    >
      <defs>
        <linearGradient id="fade" x2="0" y2="1">
          <stop stopColor="#98d0b6" stopOpacity=".2" />
          <stop offset=".9" stopColor="#225754" stopOpacity="0" />
        </linearGradient>
        <pattern
          id="waves"
          width="52"
          height="26"
          patternUnits="userSpaceOnUse"
        >
          {[0, 1, 2, 3, 4, 5].map((i) => (
            <g key={i} stroke="#9fcaaf" strokeWidth=".85" fill="none">
              <circle cx="0" cy="26" r={i * 4.3 + 2} />
              <circle cx="52" cy="26" r={i * 4.3 + 2} />
            </g>
          ))}
        </pattern>
        <filter id="paper">
          <feTurbulence
            type="fractalNoise"
            baseFrequency=".46"
            numOctaves="3"
            stitchTiles="stitch"
          />
        </filter>
        <g id="clouds" fill="none" stroke="currentColor" strokeWidth="1.4">
          <path d="M0 16h108a6 6 0 1 0-5-10H47a4 4 0 1 1 4-4m56 10H70a6 6 0 1 0 0 12h81m-75-4h54" />
        </g>
      </defs>
      <path
        d="M0 280 93 320 115 310 205 393 260 365 316 412 345 410 517 565 0 632ZM1440 236 1382 293 1330 271 1210 442 1176 416 906 628H1440"
        fill="url(#fade)"
        opacity=".6"
      />
      <g fill="url(#fade)">
        <path d="M0 610 82 525 141 488 210 448 232 451 255 432 273 447 314 466 333 491 383 511 492 592 561 630 0 722Z" />
        <path d="M1440 530 1403 503 1363 480 1326 456 1282 419 1264 429 1257 445 1192 504 1129 479 1064 545 980 589 865 669H1440" />
      </g>
      <path
        d="M0 463 35 484 161 581 202 564 361 623 428 692H0ZM1440 456 1364 552 1314 538 1215 606 1186 601 1045 658 1010 718H1440"
        fill="#062d36"
        opacity=".38"
      />
      <g color="#03272c" opacity=".46">
        {[0, 1].map((k) => (
          <g key={k} transform={k ? "translate(1440 15) scale(-1 1)" : ""}>
            <Pine x={24} y={636} s={2.2} />
            <Pine x={100} y={636} s={1.28} />
            <Pine x={144} y={646} s={0.87} />
            <Pine x={184} y={635} s={0.58} />
            <Pine x={233} y={655} s={0.76} />
            <path d="M0 594q167 50 209 40t297 143H0" />
          </g>
        ))}
      </g>
      <g color="#d9bb7e" opacity=".32">
        <use href="#clouds" x="186" y="206" />
        <use href="#clouds" x="1044" y="244" />
        <use href="#clouds" x="283" y="553" />
        <use href="#clouds" x="1117" y="583" />
      </g>
      <rect
        height="100%"
        width="100%"
        filter="url(#paper)"
        opacity=".105"
        style={{ mixBlendMode: "soft-light" }}
      />
    </svg>
  );
}
