"use client";

import { useEffect, useState } from "react";
import { Activity, Radio, Video } from "lucide-react";
import {
  CartesianGrid, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from "recharts";
import { Card, CardHeader, CardTitle } from "../components/card";

const cyan = "#67e8f9";
const gray = "#a5b4c7";
const pct = (value) => (100 * value).toFixed(2) + "%";

function useDemo(path) {
  const [result, setResult] = useState(null);
  useEffect(() => {
    const controller = new AbortController();
    fetch("/demo-api/" + path, { signal: controller.signal, cache: "no-store" })
      .then(async (response) => {
        if (response.ok) return response.json();
        const body = await response.json().catch(() => ({}));
        throw new Error(body.error || "Start the local Python demo API on port 8765.");
      })
      .then((data) => setResult({ path, data }), (error) => {
        if (!controller.signal.aborted) setResult({ path, error: error.message });
      });
    return () => controller.abort();
  }, [path]);
  return result?.path === path ? result : {};
}

function Status({ error, children }) {
  return <p role={error ? "alert" : "status"} className="rounded-lg border border-slate-700 p-4 text-slate-300">{children}</p>;
}

function Clip({ sample }) {
  const [playhead, setPlayhead] = useState(0);
  const [videoError, setVideoError] = useState("");
  function update(event) {
    setPlayhead(event.currentTarget.currentTime);
  }
  return <>
    <p className="mb-4 text-sm text-slate-300">
      {sample.environment.replaceAll("_", " ")} · {sample.band} GHz · {sample.duration.toFixed(3)} s ·
      {" "}Annotation activities {sample.activities.map((a) => a.replaceAll("_", " ")).join(", ")}
    </p>
    <div className="grid gap-5 lg:grid-cols-2">
      <video aria-label={"WiMANS clip " + sample.id} className="aspect-video w-full rounded-lg bg-black"
        controls playsInline preload="metadata" src={sample.video} onTimeUpdate={update} onSeeked={update}
        onLoadedMetadata={(event) => {
          if (Math.abs(event.currentTarget.duration - sample.duration) > 0.05) {
            setVideoError("Browser video duration differs from the clip metadata.");
          }
        }}
        onError={() => setVideoError("The browser could not play this local MP4.")} />
      <div className="min-w-0 rounded-lg border border-slate-700 bg-slate-950 p-3">
        <h3 className="mb-2 font-medium">CSI mean amplitude</h3>
        <ResponsiveContainer width="100%" height={225}>
          <LineChart data={sample.points} margin={{ top: 8, right: 14, bottom: 8, left: 0 }}>
            <CartesianGrid vertical={false} stroke="#243244" />
            <XAxis dataKey="time" type="number" domain={[0, sample.duration]} unit=" s"
              stroke={gray} tickFormatter={(t) => t.toFixed(1)} />
            <YAxis width={40} stroke={gray} domain={["auto", "auto"]} />
            <Tooltip formatter={(a) => [a.toFixed(2), "Mean amplitude"]}
              labelFormatter={(time) => time.toFixed(2) + " s (estimated)"} />
            {!videoError && <ReferenceLine x={playhead} stroke="#fbbf24" />}
            <Line dataKey="amplitude" stroke={cyan} dot={false} strokeWidth={2} isAnimationActive={false} />
          </LineChart>
        </ResponsiveContainer>
      </div>
    </div>
    {videoError && <Status error>{videoError}</Status>}
    <p className="mt-3 text-sm text-slate-300">
      {sample.shape.join(" × ")} (packets × antenna × antenna × subcarriers).
      The cursor follows the video. Ordered CSI packet groups are spread uniformly over the clip duration.
      Alignment is at clip level only. Frame-to-packet timing is unverified.
    </p>
  </>;
}

function Wimans() {
  const { data, error } = useDemo("wimans");
  const [selected, setSelected] = useState("");
  const sample = data?.samples.find((item) => item.id === selected) ?? data?.samples[0];
  return <Card id="wimans">
    <CardHeader>
      <Video className="mb-3 text-cyan-300" aria-hidden="true" />
      <CardTitle>WiMANS: synchronized video + CSI (visualization, no Wallhack prediction)</CardTitle>
      <p className="text-slate-300">WiMANS multi-user recordings pair a reference video and CSI by sample ID. This is an indoor visualization.</p>
    </CardHeader>
    {sample && <>
      <label className="mb-4 flex flex-wrap items-center gap-3">Paired sample
        <select value={sample.id} onChange={(event) => setSelected(event.target.value)}>
          {data.samples.map((item) => <option key={item.id}>{item.id}</option>)}
        </select>
      </label>
      <Clip key={sample.id} sample={sample} />
    </>}
    {!sample && <Status error={Boolean(error)}>{error || (data ? "No verified local pairs available. Wallhack replay is available below." : "Checking local WiMANS files…")}</Status>}
    {data?.issues.map((issue) => <p key={issue} className="mt-2 text-sm text-amber-200">{issue}</p>)}
  </Card>;
}

function Results() {
  const { data, error } = useDemo("results");
  if (!data) return <Status error={Boolean(error)}>{error || "Loading saved evaluation…"}</Status>;
  const metrics = [
    ["Accuracy", data.target.accuracy], ["Macro-F1", data.target.macro_f1],
    ["Balanced accuracy", data.target.balanced_accuracy],
  ];
  return <div className="mt-7 space-y-4 border-t border-slate-700 pt-6">
    <h3 className="text-xl font-semibold">Measured LOS → NLOS · saved baseline</h3>
    <div className="grid gap-3 sm:grid-cols-3">
      {metrics.map(([name, value]) => <div key={name} className="rounded-lg bg-slate-950 p-4">
        <p className="text-sm text-slate-300">{name}</p><strong className="text-3xl text-cyan-200">{pct(value)}</strong>
      </div>)}
    </div>
    <p className="text-slate-300">
      Metrics cover {data.counts.target_final} held-out NLOS windows across BQ and PIFA.
      Training used {data.counts.source_train} LOS windows and checkpoint selection used {data.counts.source_validation} LOS validation windows.
      The no-presence LOS validation split is a temporal holdout from shared recordings.
    </p>
    <p className="text-sm text-slate-300">Seed {data.seed} · selected epoch {data.epoch} · original view<br />
      <code>{data.run}/metrics.json</code><br /><code>{data.config}</code><br /><code>{data.manifest}</code>
    </p>
    {data.comparison.length > 0 && <details>
      <summary className="cursor-pointer font-medium">Phase 5 comparison · mean ± sample SD across seeds 42–44</summary>
      <div className="overflow-x-auto"><table className="mt-2 w-full text-left text-sm">
        <thead><tr><th scope="col">Variant</th><th scope="col">Accuracy</th><th scope="col">Macro-F1</th></tr></thead>
        <tbody>{data.comparison.map((row) => <tr key={row.variant} className="border-t border-slate-700">
          <td className="py-2"><code>{row.variant}</code></td>
          <td>{pct(row.accuracy_mean)} ± {pct(row.accuracy_sd)}</td>
          <td>{pct(row.macro_f1_mean)} ± {pct(row.macro_f1_sd)}</td>
        </tr>)}</tbody>
      </table></div>
      <p className="text-sm"><code>outputs/phase5_comparison_v1/summary.csv</code> · <code>configs/phase5_comparison_v1.json</code></p>
    </details>}
  </div>;
}

function Replay({ data, example }) {
  const [index, setIndex] = useState(example === "los" ? 1 : 0);
  const row = data.timeline[index];
  return <>
    <div className="grid gap-4 lg:grid-cols-[1.5fr_1fr]">
      <figure className="rounded-lg bg-slate-950 p-4">
        <img className="h-32 w-full rounded object-fill [image-rendering:pixelated]"
          src={row.image} alt="CSI amplitude image with packet position on the x-axis and 52 subcarriers on the y-axis" />
        <figcaption className="mt-2 text-sm text-slate-300">Model input · 52 subcarriers × 400 packets · normalized amplitude display clipped to [−3, +3]</figcaption>
      </figure>
      <div className="rounded-lg bg-slate-950 p-4">
        <p className="text-sm text-slate-300">Checkpoint prediction</p>
        <p className="mb-3 text-xl font-semibold text-cyan-200">{data.classes[row.predicted]}</p>
        <p className="text-sm text-slate-300">Ground truth from raw recording</p>
        <p className="text-xl font-semibold">{data.classes[row.truth]}</p>
        <p className={"mt-3 text-sm " + (row.predicted === row.truth ? "text-emerald-300" : "text-amber-300")}>
          {row.predicted === row.truth ? "Correct classification" : "Misclassification"}
        </p>
      </div>
    </div>
    <p className="my-3 text-sm text-slate-300">
      <code>{data.recording}.csv</code> · packets [{row.start}, {row.end}) · <code>{row.role}</code>
    </p>
    <label className="block">Recording window <span className="text-slate-300">{index + 1} / {data.timeline.length}</span>
      <input className="block w-full accent-cyan-300" type="range" min="0" max={data.timeline.length - 1}
        value={index} onChange={(event) => setIndex(Number(event.target.value))} />
    </label>
    <h3 className="mt-3 font-medium">Checkpoint output across the recording</h3>
    <ResponsiveContainer width="100%" height={170}>
      <LineChart data={data.timeline} margin={{ top: 10, right: 20, bottom: 5, left: 0 }}>
        <CartesianGrid vertical={false} stroke="#243244" />
        <XAxis dataKey="start" type="number" domain={[0, "dataMax"]} stroke={gray} />
        <YAxis width={52} ticks={[0, 1, 2]} domain={[-0.2, 2.2]} stroke={gray} />
        <ReferenceLine x={row.start} stroke="#fbbf24" />
        <Tooltip formatter={(value, label) => [data.classes[value], label]} labelFormatter={(packet) => "Start packet " + packet} />
        <Line dataKey="truth" name="Ground truth" stroke={gray} type="stepAfter" strokeDasharray="5 4" dot={false} isAnimationActive={false} />
        <Line dataKey="predicted" name="Prediction" stroke={cyan} type="stepAfter" dot={false} isAnimationActive={false} />
      </LineChart>
    </ResponsiveContainer>
    <p className="text-sm text-slate-300">X: start packet · Y: 0 no presence, 1 walking, 2 walking + arm waving · Cyan prediction · Dashed gray ground truth</p>
  </>;
}

function Wallhack() {
  const [example, setExample] = useState("los");
  const { data, error } = useDemo("replay/" + example);
  return <Card id="wallhack">
    <CardHeader>
      <Activity className="mb-3 text-cyan-300" aria-hidden="true" />
      <CardTitle>Wallhack1.8k: CSI model predictions (no paired video)</CardTitle>
      <p className="text-slate-300">PyTorch inference replays stored raw CSI with a fixed source-selected checkpoint. WiMANS is a separate recording collection.</p>
    </CardHeader>
    <label className="mb-4 flex flex-wrap items-center gap-3">Example
      <select value={example} onChange={(event) => setExample(event.target.value)}>
        <option value="los">LOS · source validation</option>
        <option value="nlos">NLOS · held-out error case</option>
      </select>
    </label>
    {data ? <Replay key={example} data={data} example={example} /> :
      <Status error={Boolean(error)}>{error || "Running checkpoint inference from recorded packets…"}</Status>}
    <Results />
  </Card>;
}

export default function Page() {
  return <main className="mx-auto max-w-6xl space-y-6 px-4 py-9 sm:px-8">
    <header className="mb-8 space-y-4">
      <h1 className="flex items-center gap-3 text-3xl font-bold tracking-tight sm:text-5xl">
        <Radio className="shrink-0 text-cyan-300" aria-hidden="true" /> Wi-Fi CSI Activity Recognition
      </h1>
      <nav aria-label="Demo sections" className="flex flex-wrap gap-5 text-cyan-300">
        <a className="underline underline-offset-4" href="#wimans">WiMANS visualization</a>
        <a className="underline underline-offset-4" href="#wallhack">Wallhack evaluation</a>
      </nav>
    </header>
    <Wimans />
    <Wallhack />
  </main>;
}
