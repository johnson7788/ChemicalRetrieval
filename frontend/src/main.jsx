import React, { useState, useEffect, useRef } from "react";
import { createRoot } from "react-dom/client";
import {
  FlaskConical,
  FlaskRound,
  Image as Picture,
  Search,
  Clock,
  Star,
  Settings,
  CircleHelp,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  Crosshair,
  Box,
  Share2,
  Pencil,
  CheckCircle2,
  RotateCcw,
  Lightbulb,
  List,
  LayoutGrid,
  X,
  ZoomIn,
  Copy,
  Repeat2,
  Info,
  Download,
  Columns2,
  LoaderCircle,
  Atom,
} from "lucide-react";
import Sketch from "./Sketch";
import Special from "./Special";
import Help from "./Help";
import "./style.css";

const aspirin = "CC(=O)Oc1ccccc1C(=O)O";
const tabs = {
  structure: ["分子结构检索", FlaskConical],
  image: ["图像识别与查库", Picture],
  reaction: ["反应检索", FlaskRound],
};
const names = {
  rdkit: "RDKit",
  gine: "GINE+SupCon",
  morgan: "Morgan/Tanimoto",
  decimer: "DECIMER-V2",
  b3: "B3 图像对齐",
  c1: "C1 反应检索",
  fingerprint: "RDKit 反应物指纹",
};
const options = {
  structure: ["gine", "morgan"],
  image: ["decimer", "b3"],
  reaction: ["c1", "fingerprint"],
};
const modes = {
  exact: ["查同一分子", Crosshair],
  substructure: ["查子结构", Box],
  similarity: ["找相似物", Share2],
};
const defaults = { structure: "gine", image: "decimer", reaction: "c1" };
function saved(k, fallback) {
  try {
    return JSON.parse(localStorage.getItem("chem:" + k)) ?? fallback;
  } catch {
    return fallback;
  }
}
function store(k, v) {
  try {
    localStorage.setItem("chem:" + k, JSON.stringify(v));
  } catch {
    alert("浏览器存储已满，请清理本地记录");
  }
}
async function request(path, body) {
  const r = await fetch(
    "/api/" + path,
    body
      ? {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        }
      : {},
  );
  const data = await r.json();
  if (!r.ok) throw Error(data.error || "服务不可用");
  return data;
}
function display(x) {
  return x.id === "pubchem:CID2244" ? "Aspirin" : x.name;
}
function code(x) {
  return x.id.replace("pubchem:CID", "CID: ");
}
function score(x) {
  return x.score == null
    ? x.match === "精确匹配"
      ? "精确"
      : ""
    : (x.score * 100).toFixed(1) + "%";
}
function conditionLines(value) {
  return (value || "")
    .split(/;\s*|\r?\n/)
    .map((line) => line.trim())
    .filter(Boolean);
}
function Mol({ item }) {
  return (
    <img
      className="mol"
      alt="分子结构图"
      src={"data:image/svg+xml;charset=utf-8," + encodeURIComponent(item.svg)}
    />
  );
}
function Decor() {
  return (
    <svg className="decor" viewBox="0 0 240 360" aria-hidden="true">
      <defs>
        <radialGradient id="orb" cx="34%" cy="24%">
          <stop stopColor="#8aceff" />
          <stop offset="1" stopColor="#3571bc" />
        </radialGradient>
      </defs>
      <path
        d="M-5 50L50 84L97 54L147 82L146 143L93 174L46 144L50 84M146 143L205 171L240 148M205 171L207 230L158 261L105 238L93 174M46 144L-5 169M158 261L164 318"
        fill="none"
        stroke="#538cd5"
        strokeWidth="4"
      />
      {[
        [50, 84],
        [97, 54],
        [147, 82],
        [146, 143],
        [93, 174],
        [46, 144],
        [205, 171],
        [207, 230],
        [158, 261],
        [105, 238],
        [164, 318],
      ].map(([x, y], i) => (
        <circle key={i} cx={x} cy={y} r={9 + (i % 4)} fill="url(#orb)" />
      ))}
    </svg>
  );
}
function Dialog({ title, close, children }) {
  const ref = useRef();
  useEffect(() => {
    ref.current.showModal();
  }, []);
  return (
    <dialog
      ref={ref}
      className={title === "使用帮助" ? "help-dialog" : undefined}
      onCancel={close}
      onClick={(e) => {
        if (e.target === ref.current) close();
      }}
    >
      <div>
        <h2>
          {title}
          <button aria-label="关闭" onClick={close}>
            <X />
          </button>
        </h2>
        <div className="inside">{children}</div>
      </div>
    </dialog>
  );
}
function Structure({ form: f, change, run, models, open, busy }) {
  const [preview, set] = useState(null);
  useEffect(() => {
    let valid = true;
    set(null);
    if (!f.query.trim()) return;
    const timer = setTimeout(
      () =>
        request("preview", { query: f.query, mode: f.mode })
          .then((v) => valid && set(v))
          .catch((e) => valid && set({ error: e.message })),
      220,
    );
    return () => {
      valid = false;
      clearTimeout(timer);
    };
  }, [f.query, f.mode]);
  const sim = f.mode === "similarity",
    sub = f.mode === "substructure";
  const examples = [
    { name: "阿司匹林", hint: "找同骨架相似 · GINE+SupCon", options: { query: aspirin, mode: "similarity", model: "gine", exclude: false } },
    { name: "咖啡因", hint: "找同骨架相似 · GINE+SupCon", options: { query: "Cn1c(=O)c2c(ncn2C)n(C)c1=O", mode: "similarity", model: "gine", exclude: false } },
    { name: "苯环", hint: "查子结构 · RDKit", options: { query: "c1ccccc1", mode: "substructure" } },
  ];
  function tryExample(example) {
    const next = { ...f, ...example.options };
    change(example.options);
    run("search", { ...next, model: next.mode === "similarity" ? next.model : "rdkit" });
  }
  return (
    <div className="structure">
      <div className="modes">
        {Object.entries(modes).map(([id, [label, Icon]]) => (
          <button
            key={id}
            className={id === f.mode ? "on" : ""}
            onClick={() => change({ mode: id })}
          >
            <Icon size={24} />
            {label}
          </button>
        ))}
      </div>
      <strong className="label">
        输入方式{" "}
        <button onClick={() => open("使用帮助")}>
          <CircleHelp size={16} />
        </button>
      </strong>
      <div className="segment">
        <button className="chosen">
          {sub ? "SMARTS / SMILES" : "SMILES（文本）"}
        </button>
        <button onClick={() => open("结构式绘图")}>
          <Pencil size={16} />
          结构式绘图
        </button>
      </div>
      <textarea
        aria-label="分子结构输入"
        value={f.query}
        placeholder={sub ? "输入 SMARTS 或 SMILES" : "输入 SMILES"}
        onChange={(e) => change({ query: e.target.value })}
      />
      <div className="preview">
        <div>{preview?.svg ? <Mol item={preview} /> : <Atom size={40} />}</div>
        {preview?.svg ? (
          <span>
            <b>
              <CheckCircle2 size={17} />
              格式正确
            </b>
            {sub ? "子结构模式" : "已标准化"}
          </span>
        ) : (
          <small>
            {preview?.error ? "格式无效" : f.query ? "校验中" : "等待输入"}
          </small>
        )}
      </div>
      <details open>
        <summary>
          高级选项 <ChevronDown size={16} />
        </summary>
        {sim ? (
          <fieldset>
            <legend>相似物算法</legend>
            {options.structure.map((m) => (
              <label key={m}>
                <input
                  type="radio"
                  name="algo"
                  checked={f.model === m}
                  disabled={models[m] === false}
                  onChange={() => change({ model: m })}
                />
                {m === "gine" ? "偏同骨架" : "指纹相似"}（{names[m]}）
                {models[m] === false ? "不可用" : ""}
              </label>
            ))}
          </fieldset>
        ) : (
          <p>
            {sub
              ? "RDKit 子图匹配 · 高亮命中片段"
              : "RDKit 精确核验 · 保留立体化学"}
          </p>
        )}
        <label className="limit">
          返回数量
          <select
            value={f.limit}
            onChange={(e) => change({ limit: +e.target.value })}
          >
            {[10, 20, 50].map((n) => (
              <option key={n}>{n}</option>
            ))}
          </select>
        </label>
        {sim && (
          <label>
            <input
              type="checkbox"
              checked={f.exclude}
              onChange={(e) => change({ exclude: e.target.checked })}
            />
            排除自身
          </label>
        )}
      </details>
      <button
        className="primary wide"
        disabled={busy || !preview?.svg || (sim && models[f.model] === false)}
        onClick={() => run("search", { ...f, model: sim ? f.model : "rdkit" })}
      >
        <Search />
        开始检索
      </button>
      <button className="wide" onClick={() => change({ query: "" })}>
        <RotateCcw size={18} />
        清空
      </button>
      <div className="examples">
        <strong><Lightbulb size={17} /> 快速示例 <small>点击立即检索</small></strong>
        {examples.map((example) => (
          <button
            key={example.name}
            type="button"
            onClick={() => tryExample(example)}
            disabled={busy}
          >
            <span><b>{example.name}</b><small>{example.hint}</small></span>
            <ChevronRight size={16} />
          </button>
        ))}
      </div>
    </div>
  );
}
function App() {
  const [prefs, setPrefs] = useState(() => saved("prefs", defaults)),
    [models, setModels] = useState({}),
    [tab, setTab] = useState("structure"),
    [modal, open] = useState(""),
    [toast, setToast] = useState("");
  const [forms, setForms] = useState(() => ({
    structure: {
      query: aspirin,
      mode: "similarity",
      model: prefs.structure,
      limit: 20,
      exclude: false,
    },
    reaction: {
      reactants: [""],
      conditions: "",
      model: prefs.reaction,
      limit: 20,
    },
    image: { image: "", model: prefs.image, limit: 20 },
  }));
  const [result, setResult] = useState(null),
    [sel, select] = useState(null),
    [page, paginate] = useState(0),
    [grid, toggle] = useState(false),
    [sort, order] = useState("相关度"),
    [busy, loading] = useState(false),
    [error, fail] = useState(""),
    [compare, setCompare] = useState(null);
  const [history, setHistory] = useState(() => saved("history", [])),
    [stars, setStars] = useState(() => saved("stars", [])),
    [remember, keep] = useState(() => saved("remember", true));
  const seq = useRef(0),
    timer = useRef();
  const form = forms[tab];
  function notify(msg) {
    setToast(msg);
    clearTimeout(timer.current);
    timer.current = setTimeout(() => setToast(""), 2600);
  }
  function reset() {
    seq.current++;
    setResult(null);
    select(null);
    paginate(0);
    fail("");
    loading(false);
    order("相关度");
    setCompare(null);
  }
  function change(next) {
    reset();
    setForms((prev) => ({ ...prev, [tab]: { ...prev[tab], ...next } }));
  }
  function switchTab(t) {
    if (t !== tab) {
      reset();
      setTab(t);
    }
    open("");
  }
  function reuse(x) {
    reset();
    setTab("structure");
    setForms((prev) => ({
      ...prev,
      structure: {
        ...prev.structure,
        query: x.smiles,
        mode: "similarity",
        exclude: true,
      },
    }));
    open("");
  }
  async function run(path, params, auto = false) {
    reset();
    const id = seq.current;
    loading(true);
    try {
      const data = await request(path, params);
      if (id !== seq.current) return;
      setResult({ ...data, path, params });
      select(window.innerWidth > 990 ? data.items[0] || null : null);
      if (!auto && remember && path !== "image") {
        const next = [
          { path, params, time: new Date().toLocaleString() },
          ...history,
        ].slice(0, 30);
        setHistory(next);
        store("history", next);
      }
    } catch (e) {
      if (id === seq.current) fail(e.message);
    } finally {
      if (id === seq.current) loading(false);
    }
  }
  useEffect(() => {
    request("models")
      .then(setModels)
      .catch(() => fail("本地服务连接失败"));
    run("search", forms.structure, true);
  }, []);
  function savePref(t, m) {
    const p = { ...prefs, [t]: m };
    store("prefs", p);
    setPrefs(p);
    setForms((prev) => ({ ...prev, [t]: { ...prev[t], model: m } }));
    if (t === tab) reset();
  }
  function favorite(x) {
    const next = stars.some((s) => s.id === x.id)
      ? stars.filter((s) => s.id !== x.id)
      : [x, ...stars].slice(0, 50);
    store("stars", next);
    setStars(next);
  }
  async function sideBySide() {
    const id = seq.current;
    open("模型对比");
    setCompare(null);
    try {
      const d = await request("search", {
        ...result.params,
        model: result.model === "gine" ? "morgan" : "gine",
      });
      if (seq.current === id) setCompare(d);
    } catch (e) {
      setCompare({ error: e.message });
    }
  }
  const items = [...(result?.items || [])];
  if (sort === "名称")
    items.sort((a, b) => display(a).localeCompare(display(b)));
  if (sort === "分子量") items.sort((a, b) => a.weight - b.weight);
  const pages = Math.ceil(items.length / 6);
  function download(type) {
    const rows = items.map(({ svg, ...row }) => ({
      ...row,
      model: result.model,
      library: result.library,
      query: JSON.stringify({ ...result.params, image: undefined }),
    }));
    const keys = Object.keys(rows[0]);
    const cell = (x) =>
      '"' +
      String(x ?? "")
        .replace(/^[=+@-]/, "'$&")
        .replaceAll('"', '""') +
      '"';
    const body =
      type === "json"
        ? JSON.stringify(rows, null, 2)
        : "\ufeff" +
          [
            keys.join(","),
            ...rows.map((r) => keys.map((k) => cell(r[k])).join(",")),
          ].join("\r\n");
    const link = document.createElement("a");
    link.href = URL.createObjectURL(new Blob([body]));
    link.download = `ChemRetrieval-${result.model}.${type}`;
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
    open("");
  }
  const action = (label, Icon, fn) => (
    <button title={label} aria-label={label} onClick={fn}>
      <Icon size={18} />
    </button>
  );
  return (
    <div className="app">
      <aside>
        <div className="brand">
          <svg viewBox="0 0 60 68">
            <path
              d="M51 20L33 9 16 20 9 42 21 57"
              stroke="#89caff"
              strokeWidth="3"
              fill="none"
            />
            {[
              [51, 20],
              [33, 9],
              [16, 20],
              [9, 42],
              [21, 57],
            ].map(([x, y]) => (
              <circle key={x} cx={x} cy={y} r="5" fill="#59adff" />
            ))}
          </svg>
          <div>
            ChemRetrieval-FM<small>化学检索工作台</small>
          </div>
        </div>
        {[
          ["检索工作台", Search],
          ["历史记录", Clock],
          ["收藏夹", Star],
          ["设置", Settings],
        ].map(([s, I], i) => (
          <button
            className={i === 0 ? "active" : ""}
            key={s}
            onClick={() => open(i ? s : "")}
          >
            <I />
            {s}
          </button>
        ))}
        <Decor />
        <span className="status">
          <i className={models.rdkit ? "online" : ""} />
          {models.rdkit ? "本地部署" : "连接中"} · v0.1
        </span>
      </aside>
      <main>
        <header>
          <Decor />
          {Object.entries(tabs).map(([k, [s, I]]) => (
            <button
              key={k}
              className={"tab " + (tab === k ? "current" : "")}
              onClick={() => switchTab(k)}
            >
              <I size={31} />
              {s}
            </button>
          ))}
          <button className="pref" onClick={() => open("模型偏好")}>
            模型偏好
            <ChevronDown size={17} />
          </button>
          <button className="help" onClick={() => open("使用帮助")}>
            <CircleHelp size={22} />
            使用帮助
          </button>
        </header>
        <div className={"workspace " + (!sel ? "noDetail" : "")}>
          <section className="left">
            <h2>
              <i />
              查询条件
            </h2>
            {tab === "structure" ? (
              <Structure {...{ form, change, run, models, open, busy }} />
            ) : (
              <Special
                key={tab}
                {...{ tab, form, change, run, models, busy, notify }}
              />
            )}
          </section>
          <section className="center">
            <h2>
              检索结果
              <small>
                {result && `返回 ${items.length} 条 · ${result.seconds} 秒`}
              </small>
              <div className="tools">
                {items.length > 0 && (
                  <>
                    {tab === "structure" &&
                      result.params.mode === "similarity" &&
                      action("模型对比", Columns2, sideBySide)}
                    {action("导出结果", Download, () => open("导出结果"))}
                  </>
                )}
                <select
                  aria-label="排序"
                  value={sort}
                  onChange={(e) => {
                    order(e.target.value);
                    paginate(0);
                  }}
                >
                  {["相关度", "分子量", "名称"].map((s) => (
                    <option key={s} value={s}>
                      排序：{s}
                    </option>
                  ))}
                </select>
                <div className="switch">
                  <button
                    aria-label="列表"
                    className={!grid ? "on" : ""}
                    onClick={() => toggle(false)}
                  >
                    <List size={20} />
                  </button>
                  <button
                    aria-label="网格"
                    className={grid ? "on" : ""}
                    onClick={() => toggle(true)}
                  >
                    <LayoutGrid size={18} />
                  </button>
                </div>
              </div>
            </h2>
            {items.length ? (
              <>
                <div
                  key={page + sort}
                  className={"results " + (grid ? "grid" : "")}
                >
                  {items.slice(page * 6, page * 6 + 6).map((x) => (
                    <button
                      className={"row " + (sel?.id === x.id ? "selected" : "")}
                      key={x.id}
                      onClick={() => select(x)}
                    >
                      <Mol item={x} />
                      <div className="desc">
                        <strong title={x.name}>{display(x)}</strong>
                        <small>
                          {code(x)}　|　来源：{x.source}
                        </small>
                        <em>{x.match}</em>
                        {x.id === "pubchem:CID2244" && (
                          <small>乙酰水杨酸</small>
                        )}
                      </div>
                      <b>{score(x)}</b>
                      <ChevronRight size={20} />
                    </button>
                  ))}
                </div>
                <footer>
                  <button disabled={!page} onClick={() => paginate(page - 1)}>
                    <ChevronLeft />
                  </button>
                  {Array.from({ length: pages }, (_, i) =>
                    Math.abs(i - page) < 2 || i === 0 || i === pages - 1 ? (
                      <button
                        className={i === page ? "on" : ""}
                        key={i}
                        onClick={() => paginate(i)}
                      >
                        {i + 1}
                      </button>
                    ) : Math.abs(i - page) === 2 ? (
                      <span key={i}>…</span>
                    ) : null,
                  )}
                  <button
                    disabled={page + 1 >= pages}
                    onClick={() => paginate(page + 1)}
                  >
                    <ChevronRight />
                  </button>
                  共 {pages} 页
                </footer>
              </>
            ) : (
              <div className="empty" role="status">
                {busy ? <LoaderCircle className="spin" /> : <Search />}
                {busy
                  ? "正在检索，首次加载模型可能需要一些时间…"
                  : error ||
                    (result
                      ? "当前库中没有匹配记录"
                      : tab === "image"
                        ? "上传结构图片，识别或检索库内分子"
                        : tab === "reaction"
                          ? "输入反应物或载入示例，查询已有记录"
                          : "填写左侧查询条件，开始检索")}
                {result?.params.mode === "exact" && (
                  <button
                    className="primary"
                    onClick={() => reuse({ smiles: result.params.query })}
                  >
                    改查相似物
                  </button>
                )}
              </div>
            )}
          </section>
          {sel && (
            <section className="right">
              <h2>结果详情{action("关闭详情", X, () => select(null))}</h2>
              <div className="detail">
                <h3>
                  {display(sel)}
                  <button aria-label="收藏" onClick={() => favorite(sel)}>
                    <Star
                      size={20}
                      fill={
                        stars.some((x) => x.id === sel.id) ? "#ffbd30" : "none"
                      }
                    />
                  </button>
                </h3>
                <em>{sel.match}</em>
                <Mol item={sel} />
                <div className="acts">
                  <button onClick={() => open("放大结构")}>
                    <ZoomIn />
                    放大
                  </button>
                  <button
                    onClick={() =>
                      navigator.clipboard.writeText(sel.smiles).then(
                        () => notify("已复制 SMILES"),
                        () => notify("复制失败，请手动复制"),
                      )
                    }
                  >
                    <Copy />
                    复制 SMILES
                  </button>
                  <button onClick={() => reuse(sel)}>
                    <Repeat2 />
                    用此分子再查
                  </button>
                </div>
              </div>
              <dl>
                {[
                  [
                    sel.reactants ? "记录 ID" : "CID",
                    code(sel).replace("CID: ", ""),
                  ],
                  ["名称", sel.name],
                  ["分子式", sel.formula],
                  ["分子量", sel.weight],
                  ["来源", sel.source],
                  ["数据库", result?.library],
                ].map(([k, v]) => (
                  <React.Fragment key={k}>
                    <dt>{k}</dt>
                    <dd>{v || "—"}</dd>
                  </React.Fragment>
                ))}
              </dl>
              <details open>
                <summary>
                  相关信息 <ChevronDown />
                </summary>
                <div className="metadata">
                  {sel.reactants && (
                    <>
                      <b>反应物</b>
                      <p>{sel.reactants.join(" + ")}</p>
                      <b>记录条件</b>
                      {conditionLines(sel.conditions).length ? (
                        <div className="condition-lines">
                          {conditionLines(sel.conditions).map((line, i) => (
                            <span key={i}>{line}</span>
                          ))}
                        </div>
                      ) : (
                        <p>未收录</p>
                      )}
                    </>
                  )}
                  <div>当前方案　{names[result?.model] || "本地收藏"}</div>
                  <p>SMILES　{sel.smiles}</p>
                </div>
              </details>
              <div className="hint">
                <Info size={18} />
                <span>
                  <b>来源说明</b>
                  <br />
                  {sel.reactants
                    ? "来自 ORD 已收录反应记录，不代表新反应预测。"
                    : "来自本地 PubChem 分子库。相似分数不是识别正确率。"}
                </span>
              </div>
            </section>
          )}
        </div>
      </main>
      {modal && (
        <Dialog title={modal} close={() => open("")}>
          {modal === "结构式绘图" && (
            <Sketch
              onApply={(query) => {
                change({ query });
                open("");
              }}
            />
          )}
          {modal === "放大结构" && sel && <Mol item={sel} />}
          {modal === "导出结果" && (
            <div className="acts">
              {["json", "csv"].map((t) => (
                <button className="wide" key={t} onClick={() => download(t)}>
                  导出 {t.toUpperCase()}
                </button>
              ))}
            </div>
          )}
          {modal === "使用帮助" && <Help />}
          {modal === "模型偏好" && (
            <>
              {Object.keys(tabs).map((t) => (
                <fieldset key={t}>
                  <legend>{tabs[t][0]} · 默认方案</legend>
                  {options[t].map((m) => (
                    <label key={m}>
                      <input
                        type="radio"
                        disabled={!models[m]}
                        checked={prefs[t] === m}
                        onChange={() => savePref(t, m)}
                      />
                      {names[m]} ·{" "}
                      {["morgan", "fingerprint", "decimer"].includes(m)
                        ? "开源"
                        : "自研"}
                      {defaults[t] === m ? " · 推荐" : ""}
                      {!models[m] ? "（依赖或权重不可用）" : ""}
                    </label>
                  ))}
                </fieldset>
              ))}
              <p>
                自研统一模型
                ChemRetrievalFM：实验权重尚未与当前索引适配，暂不可用。
              </p>
              <button
                className="wide"
                onClick={() => {
                  store("prefs", defaults);
                  setPrefs(defaults);
                  setForms((prev) =>
                    Object.fromEntries(
                      Object.keys(defaults).map((t) => [
                        t,
                        { ...prev[t], model: defaults[t] },
                      ]),
                    ),
                  );
                  reset();
                }}
              >
                恢复推荐
              </button>
            </>
          )}
          {modal === "设置" && (
            <>
              <label>
                <input
                  type="checkbox"
                  checked={remember}
                  onChange={(e) => {
                    keep(e.target.checked);
                    store("remember", e.target.checked);
                  }}
                />
                在本浏览器保留最近 30 条查询（不存原图）
              </label>
              <button
                className="wide"
                onClick={() => {
                  store("history", []);
                  setHistory([]);
                  notify("已清空历史记录");
                }}
              >
                清空历史记录
              </button>
              <button className="wide" onClick={() => open("模型偏好")}>
                模型偏好
              </button>
            </>
          )}
          {modal === "历史记录" &&
            (history.length
              ? history.map(({ path, params, time }, i) => (
                  <button
                    key={i}
                    className="entry"
                    onClick={() => {
                      const t = path === "reaction" ? "reaction" : "structure";
                      switchTab(t);
                      setForms((prev) => ({
                        ...prev,
                        [t]: {
                          ...prev[t],
                          ...params,
                          model:
                            params.model === "rdkit"
                              ? prefs.structure
                              : params.model,
                        },
                      }));
                      run(path, params);
                    }}
                  >
                    {time} · {names[params.model]}
                    <br />
                    {params.query || params.reactants.join(" + ")}
                  </button>
                ))
              : "暂无检索历史")}
          {modal === "收藏夹" &&
            (stars.length
              ? stars.map((x) => (
                  <div key={x.id} className="saved">
                    <button className="entry" onClick={() => reuse(x)}>
                      {display(x)} · {code(x)}
                      <br />
                      {x.smiles}
                    </button>
                    {action("取消收藏", X, () => favorite(x))}
                  </div>
                ))
              : "点击结果详情的星标，收藏分子")}
          {modal === "模型对比" &&
            (compare?.error ||
              (!compare ? (
                "正在用另一模型检索…"
              ) : (
                <div className="comparison">
                  {[result, compare].map((data, i) => (
                    <div key={i}>
                      <strong>{names[data.model]}</strong>
                      {data.items.map((x, j) => (
                        <button
                          className={
                            "entry " +
                            ([compare, result][i].items.some(
                              (y) => y.id === x.id,
                            )
                              ? "common"
                              : "")
                          }
                          key={x.id}
                          onClick={() => {
                            setResult({
                              ...result,
                              ...data,
                              params: { ...result.params, model: data.model },
                            });
                            setForms((prev) => ({
                              ...prev,
                              structure: {
                                ...prev.structure,
                                model: data.model,
                              },
                            }));
                            select(x);
                            paginate(Math.floor(j / 6));
                            order("相关度");
                            open("");
                          }}
                        >
                          {j + 1}. {display(x)} · {code(x)}
                        </button>
                      ))}
                    </div>
                  ))}
                </div>
              )))}
        </Dialog>
      )}
      {toast && <div className="toast">{toast}</div>}
    </div>
  );
}
createRoot(document.getElementById("root")).render(<App />);
