import React, { useEffect, useRef, useState } from "react";
import { Hexagon, Trash2, Undo2 } from "lucide-react";
import "./sketch.css";

const colors = {
  C: "#23364c",
  N: "#1857bf",
  O: "#c7323d",
  S: "#956300",
  P: "#bb5317",
  F: "#117860",
  Cl: "#167341",
  Br: "#943529",
  I: "#7340a0",
};
const blank = { atoms: [], bonds: [], selected: null };
const field = (n) => String(n).padStart(3);
const coord = (n) => (n / 40).toFixed(4).padStart(10);

function molBlock({ atoms, bonds }) {
  return [
    "Sketch",
    "  ChemRetrieval",
    "",
    `${field(atoms.length)}${field(bonds.length)}  0  0  0  0  0  0  0  0999 V2000`,
    ...atoms.map(
      ({ x, y, el }) =>
        `${coord(x)}${coord(-y)}${coord(0)} ${el.padEnd(3)} 0  0  0  0  0  0  0  0  0  0  0  0`,
    ),
    ...bonds.map(
      ([a, b, order]) =>
        `${field(a + 1)}${field(b + 1)}${field(order)}  0  0  0  0`,
    ),
    "M  END",
    "",
  ].join("\n");
}

function benzene() {
  const atoms = Array.from({ length: 6 }, (_, i) => ({
    x: 280 + 64 * Math.cos((i * Math.PI) / 3),
    y: 130 + 64 * Math.sin((i * Math.PI) / 3),
    el: "C",
  }));
  return {
    atoms,
    bonds: atoms.map((_, i) => [i, (i + 1) % 6, 1 + (i % 2)]),
    selected: null,
  };
}

export default function Sketch({ onApply }) {
  const [graph, setGraph] = useState(blank);
  const [history, setHistory] = useState([]);
  const [element, setElement] = useState("C");
  const [order, setOrder] = useState(1);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const request = useRef(null);
  useEffect(() => () => request.current?.abort(), []);
  const { atoms, bonds, selected } = graph;

  function change(next) {
    setHistory((prev) => [...prev.slice(-99), graph]);
    setGraph(next);
    setError("");
  }

  function draw(event) {
    if (busy) return;
    const svg = event.currentTarget;
    const point = new DOMPoint(event.clientX, event.clientY).matrixTransform(
      svg.getScreenCTM().inverse(),
    );
    const x = Math.min(542, Math.max(18, point.x));
    const y = Math.min(242, Math.max(18, point.y));
    const i = atoms.findIndex((a) => Math.hypot(x - a.x, y - a.y) < 28);
    if (i >= 0 && (selected === null || selected === i)) {
      setGraph({ ...graph, selected: selected === i ? null : i });
      return;
    }
    const next = i < 0 ? atoms.length : i;
    const links = bonds.filter(
      ([a, b]) =>
        !((a === selected && b === next) || (b === selected && a === next)),
    );
    if (selected !== null) links.push([selected, next, order]);
    if (next >= 999 || links.length > 999)
      return setError("已达绘图上限，请简化结构。");
    change({
      atoms: i < 0 ? [...atoms, { x, y, el: element }] : atoms,
      bonds: links,
      selected: next,
    });
  }

  async function apply() {
    if (!atoms.length || busy) return;
    setBusy(true);
    setError("");
    const controller = new AbortController();
    request.current = controller;
    try {
      const response = await fetch("/api/draw", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ molblock: molBlock(graph) }),
        signal: controller.signal,
      });
      const data = await response.json().catch(() => null);
      if (!response.ok || !data?.smiles?.trim()) {
        const reason = data?.detail || data?.error || data?.message;
        setError(
          typeof reason === "string"
            ? reason
            : "无法转换为 SMILES，请检查元素和键级。",
        );
        return;
      }
      if (!controller.signal.aborted) onApply(data.smiles.trim());
    } catch (err) {
      if (err.name !== "AbortError")
        setError("转换失败，请检查服务连接并重试。");
    } finally {
      if (!controller.signal.aborted) setBusy(false);
    }
  }

  return (
    <div className="mol-sketch" aria-busy={busy}>
      <div className="ms-row" role="group" aria-label="元素">
        <span>元素</span>
        {Object.entries(colors).map(([el, color]) => (
          <button
            type="button"
            key={el}
            style={{ color }}
            disabled={busy}
            aria-pressed={element === el}
            onClick={() => setElement(el)}
          >
            {el}
          </button>
        ))}
      </div>
      <div className="ms-row" role="group" aria-label="绘制工具">
        <span>键级</span>
        {["单键", "双键", "三键"].map((label, i) => (
          <button
            type="button"
            key={label}
            disabled={busy}
            aria-pressed={order === i + 1}
            onClick={() => setOrder(i + 1)}
          >
            {label}
          </button>
        ))}
        <button
          type="button"
          disabled={busy}
          title="用苯环替换画布，可撤销"
          onClick={() => change(benzene())}
        >
          <Hexagon size={15} />
          苯环
        </button>
        <button
          type="button"
          className="ms-undo"
          disabled={busy || !history.length}
          onClick={() => {
            setGraph(history.at(-1));
            setHistory(history.slice(0, -1));
            setError("");
          }}
        >
          <Undo2 size={15} />
          撤销
        </button>
        <button
          type="button"
          disabled={busy || !atoms.length}
          onClick={() => change(blank)}
        >
          <Trash2 size={15} />
          清空
        </button>
      </div>
      <svg
        viewBox="0 0 560 260"
        className="ms-pad"
        onClick={draw}
        aria-label="分子绘图画布"
      >
        {!atoms.length && (
          <text
            x="280"
            y="132"
            textAnchor="middle"
            fill="#65768b"
            fontSize="14"
          >
            点击添加第一个原子，或选择苯环模板
          </text>
        )}
        {bonds.map(([a, b, n], i) => {
          const start = atoms[a],
            end = atoms[b];
          const angle = Math.atan2(end.y - start.y, end.x - start.x);
          const length = Math.hypot(end.x - start.x, end.y - start.y);
          return (
            <g
              key={i}
              transform={`translate(${start.x} ${start.y}) rotate(${(angle * 180) / Math.PI})`}
            >
              {Array.from({ length: n }, (_, j) => {
                const offset = (j - (n - 1) / 2) * 5;
                return (
                  <line
                    key={j}
                    y1={offset}
                    y2={offset}
                    x2={length}
                    stroke="#354961"
                    strokeWidth="2"
                  />
                );
              })}
            </g>
          );
        })}
        {atoms.map(({ x, y, el }, i) => (
          <g key={i} transform={`translate(${x} ${y})`}>
            <circle
              r="13"
              fill="white"
              stroke={selected === i ? "var(--ms-blue)" : "none"}
              strokeWidth="2"
            />
            <text
              textAnchor="middle"
              dy=".35em"
              fontSize="16"
              fontWeight="600"
              fill={colors[el]}
            >
              {el}
            </text>
          </g>
        ))}
      </svg>
      <div className="ms-note">
        点击空白处延伸，点击已有原子连键或修改键级。再次点击蓝圈取消选中。
      </div>
      {error && (
        <div className="ms-error" role="alert">
          {error}
        </div>
      )}
      <div className="ms-row ms-bottom">
        <span>
          {atoms.length} 个原子 · {bonds.length} 条键
        </span>
        <button
          type="button"
          className="ms-apply"
          disabled={busy || !atoms.length}
          onClick={apply}
        >
          {busy ? "转换中…" : "应用结构"}
        </button>
      </div>
    </div>
  );
}
