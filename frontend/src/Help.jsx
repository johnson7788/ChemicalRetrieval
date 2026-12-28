import React, { useState } from "react";
import { BookOpen, Cpu, Database, Layers, ArrowRight } from "lucide-react";
import "./help.css";

const NAV = [
  { id: "start", label: "快速上手", sub: "三步开始检索", Icon: BookOpen },
  { id: "models", label: "模型", sub: "训练 · 功能 · 限制", Icon: Cpu },
  { id: "data", label: "数据", sub: "来源 · 规模 · 维度", Icon: Database },
  { id: "features", label: "功能描述", sub: "当前前端能做什么", Icon: Layers },
  { id: "graphs", label: "2D 结构总览", sub: "模型架构 · 层与维度", Icon: Layers },
];

const MODELS = [
  {
    name: "GINE+SupCon",
    kind: "自研专用 · 相似结构推荐",
    color: "green",
    task: "structure_to_structure_scaffold",
    process:
      "2 层 GINE 图神经网络（隐藏维度 64），先做原子/键掩码预训练，再在 V4 的 79,961 条训练集上用同骨架分组监督对比学习 5 个 epoch；评估使用 seed 42/43/44。",
    use: "把分子结构编码成 64 维向量，优先找同一骨架的类似分子。当前前端加载 seed42 权重，输出按余弦相似度排序。",
    metric: "V4 same-scaffold Hit@1：val .8735±.0062；tie-aware test .8818±.0051（Morgan .7230）。",
    issues:
      "它优化的是同骨架检索，不等同于所有化学相似性；外部泛化尚需独立验证。当前前端只提供结构相似排序，不能把分数当作生物活性或成药性判断。",
  },
  {
    name: "B3 图像对齐",
    kind: "自研专用 · 实验",
    color: "orange",
    process:
      "先冻结 GINE+SupCon，只用图像塔训练 20 epoch；再解冻结构塔与图像塔联合微调 5 epoch（100k 结构↔图像对，InfoNCE）。",
    use: "把结构图直接映射到结构向量空间，做「以图搜库」；输入是 64×64 灰度结构图，图像编码器输出 64 维向量。",
    metric: "val：structure→image Hit@1 .1326，image→structure .1168；冻结结构时仅 .0015/.0016。",
    issues:
      "效果弱，只适合作为实验性召回；对分辨率/绘图风格敏感（同一分子重绘为 128×128 后 Hit@1 降到 0）。它不是 OCSR，不能告诉你图上画的确定结构。",
  },
  {
    name: "DECIMER-V2",
    kind: "开源识别模型 · 推荐",
    color: "blue",
    process:
      "不在本项目训练。使用开源 DECIMER 2.8.1 预训练权重（独立 .venv-ocsr 环境）；输入单张结构图，输出 SMILES，再由 RDKit 重新解析、标准化和重绘。",
    use: "「图像识别」：先得到可编辑的 SMILES；用户核对后可精确查库或转相似结构检索。",
    metric: "1,000 条 V4 val 子集：合法 SMILES .999，exact canonical .904，Morgan 检索 Top1 .964（子集，不是全 split）。",
    issues:
      "可能误判手性、键级、取代基或电荷；图片清晰度、留白、裁剪会显著影响结果。前端要求用户核对重绘结构，格式校验通过不等于识别正确。",
  },
  {
    name: "C1 ReactionMatchingModel",
    kind: "自研专用 · 反应检索推荐",
    color: "green",
    process:
      "在 V4 隔离后的 ORD 训练记录上训练：50,037 条反应收敛为 1,317 条代表反应/1,317 个唯一产物；反应物图编码 64 维、条件文本哈希 512→96→64 维，共 200 epoch，InfoNCE 加匹配损失。",
    use: "输入一个或多个反应物及可选条件，返回库内已有候选产物，并附一条真实关联 ORD 记录。",
    metric: "候选产物 R@1：val .5035 / test .6224；eval gallery 2,121 个产物。",
    issues:
      "只检索已有产物记录，不做新产物生成、收率预测或逆合成；条件字段不完整。它使用独立专用模型，与结构检索不共享权重（联合后会损伤结构，旧实验 .8777→.7230）。",
  },
  {
    name: "RDKit / Morgan",
    kind: "开源算法 · 确定性基线",
    color: "blue",
    process:
      "无需训练。RDKit 做标准化、精确索引和子结构图匹配；Morgan 指纹 radius=2、2048 bit、包含手性，用 Tanimoto 相似度排序。",
    use: "「查同一分子」「查子结构」使用 RDKit；相似结构可选 Morgan；反应检索的指纹模式对反应物指纹做 OR 合并，再比较 Tanimoto。",
    metric: "同骨架 baseline：val .7034 / tie-aware test .7230；Morgan 按自身 Tanimoto 定义排序，与 GINE 的分数不是同一尺度。",
    issues:
      "子结构和精确匹配只回答结构包含/相等，不代表天然相似或生物相关；反应指纹模式会忽略反应条件（界面已明确提示）。",
  },
  {
    name: "ChemRetrievalFM",
    kind: "自研统一模型原型 · 暂未开放",
    color: "gray",
    process:
      "早期小样本统一架构：共享 96 维空间，含结构/图像/文本适配器、相似排序、属性头、知识对齐和反应编码器，共 282,731 参数。",
    use: "设计上可同时支持跨模态、相似排序、属性、知识和反应任务；当前前端不提供该选项。",
    metric: "尚未在 V4 的 100k 隔离索引与新协议上完成适配和重验。",
    issues:
      "统一模型的 V4/V5 验证未通过结构保护门槛（same-scaffold guard 必须保持 ≥.8677）；旧权重与当前候选库/预处理不适配。为避免把旧小样本成绩当产品成本，暂不开放。",
  },
];

const DATA_ROWS = [
  ["PubChem 分子库", "100,000", "来自 NCBI/NLM PubChem bulk SDF；快照抓取 2026-12-24；扫描 119,117 条，过滤后接收 100k。"],
  ["实体字段", "每实体一条", "CID、规范 SMILES、InChIKey、名称、IUPAC、分子式、分子量、理化属性、来源。"],
  ["模态记录", "400,000", "structure / name / image / description 各 100,000 条。"],
  ["分子图片", "100,000 张", "RDKit 2D 结构图，原始 160×160；进入图像模型前转灰度 64×64。"],
  ["V4 骨架划分", "79,961 / 10,000 / 10,039", "train / val / test；按 Bemis-Murcko scaffold 与 InChIKey 首段共同分组，避免跨集泄漏。"],
  ["ORD 反应库", "70,916 条", "来自 Open Reaction Database；2,121 个唯一产物、2,263 个唯一反应物；当前本地索引覆盖整库。"],
  ["V4 反应隔离训练", "50,037 条 → 1,317 个产物", "V4 隔离后 train；每条产物保留最高收率代表；val 5,587 / test 3,570，其余隔离。"],
  ["外部结构留出", "1,752 实体", "PubChem 新 CID 抽样，与 V4 scaffold/InChIKey 不相交；结构级留出，未接入前端检索库。"],
];

const DIMS = [
  ["GINE 图编码器", "隐藏 64 维 / 64 维分子向量", "2 层 GINE；原子与键特征；输入是分子图，不是图片。"],
  ["分子图像", "1 × 64 × 64 灰度", "0–255 → [-1,1]；StructureImageEncoder 输出 64 维。"],
  ["文本特征", "512 维 → 64 维", "字符 3–5 gram + 词 bag 哈希，sublinear TF 后 L2 归一；TextEncoder 512→96→64。"],
  ["Morgan 指纹", "2,048 bit", "radius=2，includeChirality=True；相似度 Tanimoto。"],
  ["反应条件", "哈希 512 → 96 → 64 维", "C1 将反应物图向量与条件文本向量拼接后进入反应编码器。"],
  ["反应候选产物", "64 维", "context 向量与 gallery 产物向量点积余弦排序。"],
];

const FEATURES = [
  ["分子结构检索", "SMILES 输入与实时结构预览；查同一分子、查子结构（支持 SMARTS 并高亮）、找相似物（GINE+SupCon 或 Morgan）；也可在绘图器中点画分子、选择元素和键级。"],
  ["图像识别与查库", "上传/拖拽/粘贴 PNG/JPEG；三张示例图片可一键自动识别、查库；原始图与重绘图并排核对，识别 SMILES 可修改后重新校验；可切换 B3 直接以图搜库。"],
  ["反应检索", "多个反应物逐项输入与结构预览；反应条件按“每行一条”填写；C1 候选产物或 RDKit 反应物指纹切换；载入 ORD 示例；展开真实记录来源。"],
  ["模型选择", "每个入口提供推荐模型，可临时切换或设为默认；相似结构支持 GINE 与 Morgan 并排对比；不可用/实验模型有文字标识和原因。"],
  ["结果操作", "全部结果含结构图、CID、名称、式量、来源和匹配类型；支持排序、分页、列表/网格；详情可放大、复制 SMILES、收藏、用此分子再查、CSV/JSON 导出。"],
  ["个人与说明", "浏览器保存模型偏好、最近 30 条历史和收藏；设置可关闭历史；帮助页说明模型、数据、功能、指标及当前限制。"],
];

const MODEL_GRAPHS = [
  {
    label: "GINE+SupCon · seed44",
    note: "2 层 GINE 图编码器：输入原子与键的图特征，经两层 GINE 消息传递、mean / max 池化与 readout，输出 64 维分子向量。",
    base: "/help/model-graphs/modelview-gine-supcon-seed44-2d.png",
    expanded: "/help/model-graphs/modelview-gine-supcon-seed44-2d-expanded.png",
    dims: "4755 × 2946",
    expandedDims: "5531 × 7827",
  },
  {
    label: "B3 图像对齐 · finetune",
    note: "图像编码器与结构编码器两条分支，分别把 64×64 灰度结构图和分子图编码为 64 维向量，用于跨模态对齐与以图搜库。",
    base: "/help/model-graphs/modelview-b3-image-alignment-finetune-2d.png",
    expanded: "/help/model-graphs/modelview-b3-image-alignment-finetune-2d-expanded.png",
    dims: "3042 × 1029",
    expandedDims: "5694 × 7827",
  },
  {
    label: "C1 ReactionMatchingModel",
    note: "反应物图向量和反应条件特征进入 ReactionContextEncoder；产物经分子编码器与投影，输出 64 维候选产物向量。",
    base: "/help/model-graphs/modelview-c1-reactionmatching-2d.png",
    expanded: "/help/model-graphs/modelview-c1-reactionmatching-2d-expanded.png",
    dims: "2631 × 1464",
    expandedDims: "5219 × 11661",
  },
];

function ModelCard({ model }) {
  return (
    <article className={`help-model ${model.color}`}>
      <header>
        <h4>{model.name}</h4>
        <span>{model.kind}</span>
      </header>
      <dl>
        <dt>训练过程</dt><dd>{model.process}</dd>
        <dt>功能</dt><dd>{model.use}</dd>
        <dt>指标</dt><dd>{model.metric}</dd>
        <dt>目前问题</dt><dd>{model.issues}</dd>
      </dl>
    </article>
  );
}

export default function Help() {
  const [tab, setTab] = useState("start");
  const [graphIndex, setGraphIndex] = useState(0);
  const [graphExpanded, setGraphExpanded] = useState(false);
  const graph = MODEL_GRAPHS[graphIndex];
  const graphSrc = graphExpanded ? graph.expanded : graph.base;
  return (
    <div className="help-page">
      <div className="help-intro">
        <div>
          <span className="help-kicker">ChemRetrieval-FM · v0.1</span>
          <h3>化学检索工作台 · 使用帮助</h3>
          <p>先选检索任务，再选模型；结果附结构、来源和适用边界。</p>
        </div>
        <strong>本地部署 · 本地数据 · 本地模型</strong>
      </div>
      <nav className="help-nav" aria-label="帮助页面导航">
        {NAV.map(({ id, label, sub, Icon }) => (
          <button key={id} className={tab === id ? "active" : ""} onClick={() => setTab(id)}>
            <Icon size={19} /><span>{label}<small>{sub}</small></span>
          </button>
        ))}
      </nav>
      <div className="help-body">
        {tab === "start" && (
          <div className="help-start">
            <h4>三步开始</h4>
            <div className="help-steps">
              <div><b>01</b><strong>选任务</strong><p>顶部选「分子结构检索」「图像识别与查库」或「反应检索」。输入框会告诉你要填什么。</p></div>
              <div><b>02</b><strong>选方法</strong><p>在「高级选项」选模型。不知道选哪个就用推荐：GINE 找同骨架，RDKit 查精确/子结构，DECIMER 读图，C1 查反应。</p></div>
              <div><b>03</b><strong>看证据</strong><p>返回有结构图、匹配类型、来源和分数。点击结果看右侧详情；相似分数不是概率，识别结果要核对。</p></div>
            </div>
            <h4>三种快速测试</h4>
            <ul className="help-quick">
              <li><b>结构：</b>左侧「快速示例」点阿司匹林、咖啡因或苯环，立即填入并检索。</li>
              <li><b>图片：</b>切到「图像识别与查库」，点「示例图片」，自动识别并查库；识别 SMILES 可修改后重新核对。</li>
              <li><b>反应：</b>切到「反应检索」，点「载入示例反应」，再点开始检索。条件每行一条。</li>
            </ul>
            <div className="help-note"><b>先看这三个边界</b><span>结构精确匹配由 RDKit 判定，不由向量模型判定；「以图搜库」不是「图像转结构」；反应检索只查已有反应记录，不生成新反应。</span></div>
          </div>
        )}
        {tab === "models" && (
          <div className="help-models">
            <div className="help-callout">
              <b>先选任务，再选模型。</b> 当前推荐是自研专用模型（GINE、B3、C1）加确定性 RDKit 和开源 DECIMER。
              自研统一模型 ChemRetrievalFM 尚未适配 100k 索引，暂不开放。分数不能跨任务或跨模型直接比较成「准确率」。
            </div>
            {MODELS.map((m) => <ModelCard key={m.name} model={m} />)}
          </div>
        )}
        {tab === "data" && (
          <div className="help-data">
            <div className="help-callout">
              <b>数据从哪里来：</b>本工作台的查询全部读写本地快照，不在每次请求时访问 PubChem 或 ORD。
              PubChem 数据来自 NCBI/NLM 公共数据；ORD 来自 Open Reaction Database。每条结果保存来源，科研使用请保留原始记录归属。
            </div>
            <h4>来源与规模</h4>
            <div className="help-table-wrap"><table><thead><tr><th>数据</th><th>规模</th><th>说明</th></tr></thead><tbody>
              {DATA_ROWS.map(([a,b,c]) => <tr key={a}><td>{a}</td><td><b>{b}</b></td><td>{c}</td></tr>)}
            </tbody></table></div>
            <h4>模型实际使用的维度</h4>
            <div className="help-table-wrap"><table><thead><tr><th>对象</th><th>维度</th><th>说明</th></tr></thead><tbody>
              {DIMS.map(([a,b,c]) => <tr key={a}><td>{a}</td><td><b>{b}</b></td><td>{c}</td></tr>)}
            </tbody></table></div>
            <div className="help-note"><b>不要把「100k 分子库」理解成整个 PubChem。</b>
              <span>本库是筛选后的 100,000 条快照；候选数、拆分和覆盖都会影响检索结果。描述多为 SDF 属性模板，不是真实文献文本；图片主要来自统一 RDKit 2D 绘图，真实来源图片仍需补充验证。</span></div>
          </div>
        )}
        {tab === "features" && (
          <div className="help-features">
            <h4>当前前端的主要功能</h4>
            <div className="help-feature-list">
              {FEATURES.map(([title, body]) => <article key={title}><ArrowRight size={17}/><div><b>{title}</b><p>{body}</p></div></article>)}
            </div>
            <div className="help-note"><b>当前不包含：</b>
              <span>没有全库名称/自然语言语义检索、没有实验记录批量上传、没有反应生成/逆合成/收率预测、没有在线分子编辑器以外的分子设计功能，也不在云端调用模型。统一模型未开放，不把旧实验成绩当作产品成绩。</span></div>
          </div>
        )}
        {tab === "graphs" && (
          <div className="help-graphs">
            <h4>模型 2D 结构总览</h4>
            <div className="help-callout">
              由 ModelView Studio 静态导出的模型结构图，用于查看模块、连接关系和张量维度。图展示的是模型架构，不代表当前查询的实时激活。
              先选模型，再切换「默认 2D 结构」或「全展开 2D 结构」。
            </div>
            <div className="help-graph-picker" role="tablist" aria-label="选择模型结构图">
              {MODEL_GRAPHS.map((g, i) => (
                <button
                  type="button"
                  key={g.label}
                  className={i === graphIndex ? "active" : ""}
                  onClick={() => { setGraphIndex(i); setGraphExpanded(false); }}
                >
                  {g.label}
                </button>
              ))}
            </div>
            <div className="help-graph-toolbar">
              <div>
                <button type="button" className={!graphExpanded ? "active" : ""} onClick={() => setGraphExpanded(false)}>默认 2D 结构</button>
                <button type="button" className={graphExpanded ? "active" : ""} onClick={() => setGraphExpanded(true)}>全展开 2D 结构</button>
              </div>
              <span>{graphExpanded ? graph.expandedDims : graph.dims}</span>
            </div>
            <div className="help-graph-frame">
              <img
                src={graphSrc}
                alt={`${graph.label} ${graphExpanded ? "全展开" : "默认"} 2D 模型结构图`}
                loading="lazy"
                decoding="async"
              />
            </div>
            <div className="help-graph-caption">{graph.note}</div>
            <a className="help-graph-original" href={graphSrc} target="_blank" rel="noreferrer">
              在新标签页查看原图 ({graphExpanded ? graph.expandedDims : graph.dims}) ↗
            </a>
          </div>
        )}
      </div>
    </div>
  );
}
