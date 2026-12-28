import React, { useEffect, useRef, useState } from "react";
import { Copy, ImagePlus, Plus, ScanLine, Search, X } from "lucide-react";
import "./special.css";

const IMAGE_EXAMPLES = [
  { name: "阿司匹林", src: "/examples/aspirin.png" },
  { name: "咖啡因", src: "/examples/caffeine.png" },
  { name: "苯甲酸", src: "/examples/benzoic-acid.png" },
];

async function request(path, body, signal) {
  const response = await fetch(
    `/api/${path}`,
    body
      ? {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
          signal,
        }
      : { signal },
  );
  const data = await response.json();
  if (!response.ok || data.error)
    throw new Error(data.error || "服务暂时不可用");
  return data;
}

function useStructure(value, limit) {
  const query = value.trim();
  const [result, setResult] = useState(null);
  useEffect(() => {
    if (!query) return;
    const ctrl = new AbortController();
    const timer = setTimeout(async () => {
      try {
        const data = await request(
          "preview",
          { query, mode: "exact", limit },
          ctrl.signal,
        );
        if (!ctrl.signal.aborted) setResult({ query, ...data });
      } catch (err) {
        if (!ctrl.signal.aborted) setResult({ query, error: err.message });
      }
    }, 350);
    return () => {
      clearTimeout(timer);
      ctrl.abort();
    };
  }, [query, limit]);
  return query && result?.query === query ? result : null;
}

function Preview({ result }) {
  if (!result) return <small role="status">正在校验结构…</small>;
  if (result.error)
    return (
      <small className="sp-error" role="alert">
        {result.error}
      </small>
    );
  return (
    <img
      className="sp-mol"
      src={`data:image/svg+xml;charset=utf-8,${encodeURIComponent(result.svg)}`}
      alt={`结构预览 ${result.formula || ""}`}
    />
  );
}

function Reactant({ value, index, update, remove, limit }) {
  const result = useStructure(value, limit);
  return (
    <div>
      <div className="sp-row">
        <input
          aria-label={`反应物 ${index + 1}`}
          maxLength={1024}
          placeholder={`反应物 ${index + 1} · SMILES`}
          value={value}
          onChange={(e) => update(e.target.value)}
        />
        {remove && (
          <button
            type="button"
            aria-label={`移除反应物 ${index + 1}`}
            onClick={remove}
          >
            <X size={16} />
          </button>
        )}
      </div>
      {value.trim() && <Preview result={result} />}
    </div>
  );
}

function Reaction({ form, change, models, run, busy, notify }) {
  const { model, limit, conditions = "" } = form;
  const rows = form.reactants?.length ? form.reactants : [""];
  const finger = model === "fingerprint";
  const [loading, setLoading] = useState(false);
  const exampleRequest = useRef(null);
  useEffect(() => () => exampleRequest.current?.abort(), []);
  async function example() {
    const ctrl = new AbortController();
    exampleRequest.current = ctrl;
    setLoading(true);
    try {
      const data = await request("example", null, ctrl.signal);
      if (!ctrl.signal.aborted)
        change({
          reactants: data.reactants,
          conditions: (data.conditions || "")
            .split(/;\s*/)
            .map((line) => line.trim())
            .filter(Boolean)
            .join("\n"),
        });
    } catch (err) {
      if (!ctrl.signal.aborted) notify(err.message);
    } finally {
      setLoading(false);
    }
  }
  const reactants = rows.map((x) => x.trim());
  return (
    <>
      <div className="sp-row">
        <strong>反应物</strong>
        <button type="button" disabled={loading || busy} onClick={example}>
          {loading ? "载入中…" : "载入示例反应"}
        </button>
      </div>
      <fieldset disabled={loading || busy}>
        {rows.map((value, i) => (
          <Reactant
            key={i}
            index={i}
            value={value}
            limit={limit}
            update={(text) =>
              change({ reactants: rows.map((v, j) => (j === i ? text : v)) })
            }
            remove={
              rows.length > 1
                ? () => change({ reactants: rows.filter((_, j) => j !== i) })
                : null
            }
          />
        ))}
        <button
          type="button"
          className="sp-add"
          disabled={rows.length >= 12}
          onClick={() => change({ reactants: [...rows, ""] })}
        >
          <Plus size={15} />
          添加反应物 · {rows.length}/12
        </button>
        <label>
          反应条件（选填 · 每行一条）
          <textarea
            rows={4}
            disabled={finger}
            placeholder={"每行输入一条条件，例如：\ntemperature 60 celsius\nsolvents CC#N"}
            value={conditions}
            maxLength={1024}
            onChange={(e) => change({ conditions: e.target.value })}
          />
        </label>
        <label>
          检索模型
          <select
            value={model}
            onChange={(e) => change({ model: e.target.value })}
          >
            <option value="c1" disabled={!models.c1}>
              C1 · 候选产物（自研推荐）
            </option>
            <option value="fingerprint" disabled={!models.fingerprint}>
              RDKit · 反应物指纹（开源）
            </option>
          </select>
        </label>
        <small>
          {finger
            ? "仅比较反应物结构，不使用反应条件。"
            : "从 ORD 已知产物中查找候选，不生成新产物。"}
        </small>
        {!models[model] && (
          <small className="sp-error">
            当前模型或反应库未就绪，请检查本地配置。
          </small>
        )}
        <Limit form={form} change={change} />
        <button
          type="button"
          className="primary"
          disabled={!models[model] || reactants.some((s) => !s)}
          onClick={() =>
            run("reaction", {
              model,
              limit,
              reactants,
              conditions: finger
                ? ""
                : conditions
                    .split(/\r?\n/)
                    .map((line) => line.trim())
                    .filter(Boolean)
                    .join("; "),
            })
          }
        >
          <Search size={16} />
          {busy ? "检索中…" : "开始检索"}
        </button>
        <button
          type="button"
          onClick={() => change({ reactants: [""], conditions: "" })}
        >
          清空
        </button>
      </fieldset>
    </>
  );
}

function Limit({ form, change }) {
  return (
    <label>
      返回数量
      <select
        value={form.limit}
        onChange={(e) => change({ limit: Number(e.target.value) })}
      >
        {[10, 20, 50].map((n) => (
          <option key={n} value={n}>
            Top {n}
          </option>
        ))}
      </select>
    </label>
  );
}

function Picture({ form, change, models, run, busy, notify }) {
  const { image, model, limit, smiles = "", lookup = "rdkit" } = form;
  const direct = model === "b3";
  const picker = useRef(null);
  const active = useRef(null);
  const [working, setWorking] = useState("");
  const [error, setError] = useState("");
  const [drag, setDrag] = useState(false);
  const result = useStructure(direct ? "" : smiles, limit);
  const locked = busy || !!working;
  useEffect(() => () => active.current?.abort(), []);
  function upload(file) {
    if (!file || locked) return;
    if (
      !["image/jpeg", "image/png"].includes(file.type) ||
      file.size > 8 * 1024 * 1024 ||
      !file.size
    ) {
      setError("请选择 8 MB 以内的 PNG 或 JPEG 图片。");
      return;
    }
    const reader = new FileReader();
    active.current = reader;
    setWorking("正在读取图片…");
    reader.onload = () => {
      change({ image: reader.result, smiles: "" });
      setError("");
      setWorking("");
    };
    reader.onerror = () => {
      setError("无法读取图片，请重新选择。");
      setWorking("");
    };
    reader.readAsDataURL(file);
  }
  useEffect(() => {
    const paste = (e) => {
      const file = e.clipboardData?.files[0];
      if (file) {
        e.preventDefault();
        upload(file);
      }
    };
    window.addEventListener("paste", paste);
    return () => window.removeEventListener("paste", paste);
  });
  async function recognize(imageValue = image, autoLookup = false) {
    if (!imageValue) return;
    const payload = { model, limit, image: imageValue.split(",")[1] };
    if (direct) return run("image", payload);
    const ctrl = new AbortController();
    active.current = ctrl;
    setWorking("识别中…");
    setError("");
    try {
      const data = await request("image", payload, ctrl.signal);
      if (!data.smiles) throw new Error("未识别到结构，请更换图片或手动输入。");
      if (!ctrl.signal.aborted) {
        change({ smiles: data.smiles });
        if (autoLookup) {
          await run("search", {
            model: lookup,
            mode: lookup === "rdkit" ? "exact" : "similarity",
            query: data.smiles,
            limit,
          });
        }
      }
    } catch (err) {
      if (!ctrl.signal.aborted) setError(err.message);
    } finally {
      setWorking("");
    }
  }
  async function useExample(example) {
    if (locked) return;
    setError("");
    setWorking("正在载入示例…");
    try {
      const response = await fetch(example.src);
      if (!response.ok) throw new Error("示例图片加载失败");
      const blob = await response.blob();
      const dataUrl = await new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => resolve(reader.result);
        reader.onerror = () => reject(new Error("无法读取示例图片"));
        reader.readAsDataURL(blob);
      });
      change({ image: dataUrl, smiles: "" });
      setWorking("");
      await recognize(dataUrl, true);
    } catch (err) {
      setWorking("");
      setError(err.message || "示例测试失败");
    }
  }
  return (
    <fieldset disabled={locked}>
      <div className="sp-row">
        <strong>结构式图片</strong>
        <button
          type="button"
          onClick={() => {
            change({ image: "", smiles: "" });
            setError("");
          }}
        >
          清空
        </button>
      </div>
      <input
        hidden
        ref={picker}
        type="file"
        accept="image/png,image/jpeg"
        onChange={(e) => {
          upload(e.target.files[0]);
          e.target.value = "";
        }}
      />
      <button
        type="button"
        className={`sp-drop${drag ? " sp-drag" : ""}`}
        onClick={() => picker.current.click()}
        onDragOver={(e) => {
          e.preventDefault();
          setDrag(true);
        }}
        onDragLeave={() => setDrag(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDrag(false);
          upload(e.dataTransfer.files[0]);
        }}
      >
        {image ? <img src={image} alt="待检索原图" /> : <ImagePlus size={26} />}
        {image ? "点击替换原图" : "点击上传、拖入或粘贴截图"}
        {!image && <small>PNG / JPEG · 最大 8 MB</small>}
      </button>
      <div className="sp-examples">
        <div className="sp-row">
          <strong>示例图片</strong>
          <small>点击载入并自动识别、查库</small>
        </div>
        <div className="sp-example-list">
          {IMAGE_EXAMPLES.map((example) => (
            <button
              type="button"
              key={example.name}
              aria-label={`示例：${example.name}，点击自动识别并查库`}
              disabled={locked || !models[model]}
              onClick={() => useExample(example)}
            >
              <img src={example.src} alt="" />
              <span>{example.name}</span>
            </button>
          ))}
        </div>
      </div>
      <label>
        图像处理方式
        <select
          value={model}
          onChange={(e) => {
            change({ model: e.target.value });
            setError("");
          }}
        >
          <option value="decimer">DECIMER · 识别后查库</option>
          <option value="b3" disabled={!models.b3}>
            B3 · 直接以图搜库（实验）
          </option>
        </select>
      </label>
      <small>
        {direct
          ? "仅返回相似候选，不代表图片的确定结构。"
          : "请上传单个完整结构，识别后核对键型与手性。"}
      </small>
      {!models[model] && (
        <small className="sp-error">
          模型未就绪。{!direct && "可手动输入 SMILES 查库。"}
        </small>
      )}
      {direct && <Limit form={form} change={change} />}
      <button
        type="button"
        className="primary"
        disabled={!image || !models[model]}
        onClick={() => recognize()}
      >
        <ScanLine size={17} />
        {working ||
          (direct
            ? busy
              ? "检索中…"
              : "以图搜库"
            : smiles
              ? "重新识别"
              : "识别结构")}
      </button>
      {error && (
        <small role="alert" className="sp-error">
          {error}
        </small>
      )}
      {!direct && (
        <>
          <div className="sp-row">
            <label htmlFor="sp-smiles">核对 SMILES</label>
            <button
              type="button"
              disabled={!smiles}
              onClick={async () => {
                try {
                  await navigator.clipboard.writeText(smiles);
                  notify("已复制 SMILES");
                } catch {
                  notify("复制失败，请手动复制");
                }
              }}
            >
              <Copy size={14} />
              复制
            </button>
          </div>
          <textarea
            id="sp-smiles"
            maxLength={1024}
            rows={3}
            placeholder="识别结果可编辑，也可手动输入"
            value={smiles}
            onChange={(e) => change({ smiles: e.target.value })}
          />
          {smiles.trim() && (
            <div className="sp-review">
              {image && <img src={image} alt="核对原图" />}
              <Preview result={result} />
            </div>
          )}
          {result?.svg && (
            <small>
              {image ? "左为原图，右为重绘。" : ""}格式有效，请确认结构正确。
            </small>
          )}
          <label>
            查库方式
            <select
              value={lookup}
              onChange={(e) => change({ lookup: e.target.value })}
            >
              <option value="rdkit">RDKit · 精确查库</option>
              <option value="morgan">Morgan · 指纹相似</option>
              <option value="gine" disabled={!models.gine}>
                GINE+SupCon · 同骨架相似
              </option>
            </select>
          </label>
          <Limit form={form} change={change} />
          <button
            type="button"
            className="primary"
            disabled={!result?.svg || !models[lookup]}
            onClick={() =>
              run("search", {
                model: lookup,
                mode: lookup === "rdkit" ? "exact" : "similarity",
                query: smiles.trim(),
                limit,
              })
            }
          >
            <Search size={16} />
            {busy ? "检索中…" : "确认并查库"}
          </button>
        </>
      )}
    </fieldset>
  );
}

export default function Special({
  tab,
  form,
  change,
  models,
  run,
  busy,
  notify,
}) {
  const Panel = tab === "image" ? Picture : Reaction;
  return (
    <div className="special">
      <Panel {...{ form, change, models, run, busy, notify }} />{" "}
    </div>
  );
}
