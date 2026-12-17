"""Build the 40-row ledger and two-camera catalogue from immutable trial evidence."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import io
import json
from pathlib import Path

from vericap_libero40_trial import BASE, interrupted_row, read

from cap_harness.artifacts import atomic_json

RESULTS = Path("results/libero40")
PHASES = ("calibration", "dev", "validation", "final")
FIRST = {"kitchen01", "bowls01", "groceries01"}


def replace(file, text):
    tmp = file.with_suffix(file.suffix + ".tmp")
    tmp.write_text(text)
    tmp.replace(file)


def table(path, rows, fields):
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fields, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    replace(path, buffer.getvalue())


def describe(folder, row):
    score = read(folder / "score.json")
    lost, missing = [], []
    for key, status in score.get("protection", {}).items():
        if status["first_lost"] is not None:
            lost.append(f"{key}@{status['first_lost']}")
        elif status["satisfied"] is None:
            missing.append(key)
    held = [name for name, ok in score.get("released", {}).items() if ok is not True]
    unsupported = [name for name, ok in score.get("allowed_support", {}).items() if ok is not True]
    stop = score.get("strategy_native_at_stop")
    stable = score.get("native_stable_at_stop_and_ten_ticks")
    native = read(folder / "native.json")
    reasons = []
    if row["program"] != "ok":
        reasons.append(row["program"])
    if row["status"] != "complete":
        reasons.append(row["status"])
    if lost:
        reasons.append("保护失守")
    if held:
        reasons.append("未脱手")
    if not stop:
        reasons.append("停止未满足")
    elif not stable:
        reasons.append("未保持十拍")
    if unsupported:
        reasons.append("支撑不足或未知")
    if missing:
        reasons.append("保护未证实")
    return dict(
        row,
        first=score.get("strategy_native_first_success_step"),
        stop=stop,
        stable=stable,
        loss=" ".join(lost),
        unestablished=" ".join(missing),
        held=" ".join(held),
        unsupported=" ".join(unsupported),
        issue="、".join(reasons),
        finished=native["finished"],
        cpu_s=round(native["cpu_s"] + score["cpu_s"], 4),
    )


def collect():
    rows = []
    stats = {phase: Counter() for phase in PHASES}
    batches = []
    for phase in PHASES:
        for path in sorted((BASE / phase).glob("*/plan.json")):
            root = path.parent
            plan = read(path)
            summary = read(root / "summary.json") if (root / "summary.json").exists() else {}
            batch = dict(
                phase=phase,
                label=root.name,
                gpu=plan["gpu"],
                jobs=plan["jobs"],
                started=plan["started"],
                finished=summary.get("finished"),
                planned=sum(len(task["slots"]) for task in plan["tasks"]),
                complete=0,
                interrupted=0,
                passed=0,
                loss_slots=0,
                started_slots=0,
            )
            stat = stats[phase]
            for task in plan["tasks"]:
                for slot in task["slots"]:
                    folder = root / f"{task['index']:02d}" / f"{slot['slot']:04d}"
                    if not folder.exists():
                        continue
                    batch["started_slots"] += 1
                    if (folder / "interruption.json").exists():
                        row = interrupted_row(folder, phase)
                    elif (folder / "row.json").is_file():
                        row = describe(folder, read(folder / "row.json"))
                    else:
                        continue
                    row.update(phase=phase, batch=root.name)
                    rows.append(row)
                    interrupted = row["status"] == "interrupted"
                    for key, value in (
                        ("complete", int(not interrupted)),
                        ("interrupted", int(interrupted)),
                        ("passed", int(row["passed"])),
                        ("loss_slots", int(bool(row["loss"]))),
                    ):
                        batch[key] += value
                        stat[key] += value
                    stat["protection_breaches"] += len(row["lost"])
                    count = len(row["videos"]) if interrupted else 2
                    stat["videos"] += count
                    stat["frames"] += count * (row["steps"] + 1)
                    stat["reset_ticks"] += row.get("reset_ticks", 20)
                    stat["unacknowledged"] += row.get("unacknowledged", 0)
                    stat["missing_reset_receipts"] += int(row["program"] == "reset_interrupted")
                    stat["unknown"] += int(row["independent"] is None)
                    for key in (
                        "steps",
                        "replay_steps",
                        "scoring_steps",
                        "video_bytes",
                        "cpu_s",
                        "wall_s",
                    ):
                        stat[key] += row[key]
            if (
                not summary
                and batch["complete"] + batch["interrupted"] == batch["planned"]
                and (root / "errors.json").exists()
            ):
                batch["finished"] = read(root / "errors.json")["finished"]
            batches.append(batch)
    scenes = [read(path) for path in sorted((BASE / "scenes").glob("*/scene.json"))]
    stats["preparation"] = {
        "resets": len(scenes),
        "reset_ticks": sum(s["reset_ticks"] for s in scenes),
        "wall_s": round(sum(s["wall_s"] for s in scenes), 3),
    }
    diagnostics = [read(p) for p in sorted((BASE / "diagnostics").glob("*/*/*/summary.json"))]
    stats["diagnostics"] = {
        "replays": len(diagnostics),
        **{
            k: sum(item[k] for item in diagnostics)
            for k in ("reset_ticks", "replay_steps", "scoring_steps", "wall_s", "cpu_s")
        },
    }
    for stat in stats.values():
        stat["cycles"] = sum(
            stat.get(key, 0) for key in ("reset_ticks", "steps", "replay_steps", "scoring_steps")
        )
        for key in ("wall_s", "cpu_s"):
            if key in stat:
                stat[key] = round(stat[key], 3)
    totals = dict(sum((Counter(s) for s in stats.values()), Counter()))
    for key in ("cpu_s", "wall_s"):
        totals[key] = round(totals[key], 3)
    cards = defaultdict(list)
    for file in BASE.glob("*/*/telemetry.jsonl"):
        for record in file.read_text().splitlines():
            for card in json.loads(record).get("gpus", []):
                cards[int(card["index"])].append(card)
    bench = [read(p) for p in (BASE / "diagnostics/bench").glob("*account.json")]
    summary = dict(
        updated=datetime.now(timezone.utc).isoformat(),
        phases=stats,
        totals=totals,
        active_or_incomplete=[b["label"] for b in batches if b["finished"] is None],
        recorded_cpu_scope="worker process time only; interrupted native CPU time unavailable",
        wall_scope="sum of worker durations, not elapsed time",
        gpu_samples={
            str(key): dict(
                samples=len(values),
                peak_mib=max(v["memory.used"] for v in values),
                peak_watts=max(v["power.draw"] for v in values),
                peak_utilization_pct=max(v["utilization.gpu"] for v in values),
            )
            for key, values in cards.items()
        },
        gpu_sample_scope="device-wide event samples; incomplete coverage, overlapping jobs",
        model_cost=None,
        model_usage="model-usage.json" if (RESULTS / "model-usage.json").is_file() else None,
        bench=dict(
            cases=sum(d["cases"] for d in bench),
            substeps=sum(d["substeps"] for d in bench),
            measured_cpu_s=round(sum(d["cpu_s"] for d in bench), 3),
            timing_note="CPU time of recorded passive component cases only; no task steps",
        ),
    )
    return sorted(rows, key=lambda r: r["finished"]), batches, summary


def confirmed_panels(rows):
    """Preserve every registered denominator, including unissued slots after a stop."""
    by_path = {r["path"]: r for r in rows}
    panels, positions = [], []
    for phase in ("validation", "final"):
        for file in sorted((BASE / phase).glob("*/adjudication.json")):
            report = read(file)
            batch = file.parent.name
            for t in report["tasks"]:
                task = t["index"]
                clips = []
                for slot in range(t["planned"]):
                    key = f"{phase}/{batch}/{task:02d}/{slot:04d}"
                    row = by_path.get(key)
                    if not row:
                        if not t["stopped"] or slot < t["executed"]:
                            raise ValueError(f"missing completed evidence at {key}")
                        positions.append(
                            dict(
                                phase=phase,
                                batch=batch,
                                index=task,
                                slot=slot,
                                status="not_issued_after_third_failure",
                            )
                        )
                        continue
                    clips.append(row)
                    positions.append(row)
                if len(clips) != t["executed"] or sum(r["passed"] for r in clips) != t["passed"]:
                    raise ValueError("stored campaign count does not match slot evidence")
                panels.append(
                    dict(
                        phase=phase,
                        batch=batch,
                        index=task,
                        scope=clips[0]["scope"],
                        planned=t["planned"],
                        executed=t["executed"],
                        passed=t["passed"],
                        omitted=t["omitted"],
                        fraction=t["passed"] / t["planned"],
                        protected_loss_slots=len(t["lost"]),
                        qualified=t["qualified"],
                        failures=" ".join(map(str, t["failures"])),
                        stopped=t["stopped"],
                        program=report["identities"][str(task)],
                    )
                )
    return panels, positions


def round_result(rows, n, *, final=False):
    if not rows:
        return "—"
    passed = sum(x["passed"] for x in rows)
    faults = len(rows) - passed
    losses = sum(bool(x["loss"]) for x in rows)
    if final and faults >= 3:
        return f"{passed}/{n}，实测 {len(rows)}，停测"
    if len(rows) != n:
        return f"{passed}/{len(rows)}，进行中"
    if not final and (passed < 9 or losses or any(r["status"] != "complete" for r in rows)):
        return f"{passed}/10，待改"
    return f"{passed}/{n}"


def ledger(tasks, rows, summary):
    per_task = defaultdict(list)
    for row in rows:
        if row["phase"] != "calibration":
            per_task[row["index"]].append(row)
    out = [
        "# 40 项熟悉任务开发与验收台账",
        "",
        f"更新于 {summary['updated'][:19]} UTC。题号对应[数据集映射](mapping.md)。",
        "首编为每题第一个开发槽，开发列显示最近一批主程序的已核销结果。中断和未知均不计成功。所有旧版和单变量实验保留在[逐槽记录](slots.csv)中。校验与最终列按批次单列。",
        "",
        "[登记](registration.md) · [版本取舍](baseline.md) · [批次](batches.csv) · [保护失守](losses.csv) · [资源](resources.json) · [工作站回放](../../validation-artifacts/libero40/videos.html)",
        "",
        "|题号|套件与 ID|首编|最近开发批次|开发通过/已核销|最近校验|最终测试|失守槽数|",
        "|---:|---|---|---|---|---|---|---:|",
    ]
    for task in tasks:
        records = per_task[task["index"]]
        initial = next((r for r in records if r["batch"] in FIRST), None)
        development = [r for r in records if r["phase"] == "dev" and r["batch"] != "rimClearance01"]
        latest = development[-1]["batch"] if development else "—"
        dev = [r for r in development if r["batch"] == latest]
        first = ("通过" if initial["passed"] else initial["issue"]) if initial else "—"
        passes = f"{sum(r['passed'] for r in dev)}/{len(dev)}" if dev else "—"

        def phase_results(phase, n, all_rounds=False):
            by_group = defaultdict(list)
            for r in records:
                if r["phase"] == phase:
                    by_group[r["batch"]].append(r)
            items = list(by_group.items())
            keep = items if all_rounds else items[-1:]
            return (
                "<br>".join(
                    f"{name} {round_result(group, n, final=all_rounds)}" for name, group in keep
                )
                or "—"
            )

        cells = [
            str(task["index"]),
            task["scope"].split(":", 1)[1],
            first,
            latest,
            passes,
            phase_results("validation", 10),
            phase_results("final", 20, True),
            str(sum(bool(r["loss"]) for r in records)),
        ]
        out.append("|" + "|".join(cells) + "|")
    return "\n".join(out) + "\n"


def outcomes(tasks, rows, panels, batches, updated):
    """Publish only adjudicated panels, in registration order, including stopped tests."""
    archive = "../../validation-artifacts/libero40"
    started = {(b["phase"], b["label"]): b["started"] for b in batches}
    tests = defaultdict(dict)
    latest = {}
    for result in sorted(panels, key=lambda p: started[p["phase"], p["batch"]]):
        if result["phase"] == "validation":
            latest[result["index"]] = result
        else:
            tests[result["batch"]][result["index"]] = result
    losses = [r for r in rows if r["lost"]]
    passed = sum(r["qualified"] for r in latest.values())
    lines = [
        "# 逐题验收结果",
        "",
        f"统计到 {updated[:19]} UTC。只汇总已裁决的完整批次。"
        "进行中的批次见[进度](progress.md)，历史成绩见[全部裁决](panels.csv)。",
        "",
        f"最近已结案的独立校验中，**{passed}/{len(tasks)} 题**达到每题 9/10 且无失守的要求。"
        "最终准入另需核对最新登记及统一冻结的程序身份。",
    ]
    if not tests:
        lines += ["", "**尚无已裁决的正式轮次。**"]
    for label, group in tests.items():
        if set(group) != set(range(40)) or any(p["planned"] != 20 for p in group.values()):
            raise ValueError("final denominator must be 40 tasks × 20 layouts")
        won = sum(p["passed"] for p in group.values())
        issued = sum(p["executed"] for p in group.values())
        weak = sorted(i for i, p in group.items() if not p["qualified"])
        breached = sum(p["protected_loss_slots"] for p in group.values())
        verdict = "达标" if won >= 760 and not weak else "未达标"
        lines.extend(
            [
                "",
                f"**{label} {verdict}，{won}/800（{won / 800:.2%}）**。"
                f"实际执行 {issued} 槽，按第三次失败停止规则留空 {800 - issued} 槽。"
                f"失守 {breached} 槽。未达 18/20 的题号为 "
                + ("、".join(map(str, weak)) or "无")
                + f"。[裁决]({archive}/final/{label}/adjudication.json)"
                + f" · [统一冻结]({archive}/frozen/{label}/freeze.json)"
                + f" · [主试]({archive}/frozen/{label}/chair.json)",
            ]
        )
    lines.extend(
        [
            "",
            "正式成绩按每题 20 槽和全局 800 槽计算。校验与正式失败的槽号从零开始。"
            "任务名称、套件编号和原生条件见[映射](mapping.md)。",
            "",
            "|题号|任务|最近已结案校验|校验失守槽数|"
            + "".join(f"{label} 通过率|{label} 失败槽|{label} 失守槽数|" for label in tests),
            "|---:|---|---|---:|" + "---|---|---:|" * len(tests),
        ]
    )
    for task in tasks:
        index = task["index"]
        result = latest.get(index)
        cols = [str(index), task["task"]]
        if result is None:
            cols.extend(["—", "—"])
        else:
            batch = result["batch"]
            state = "" if result["qualified"] else " 未达标"
            cols.extend(
                [
                    f"[{batch}]({archive}/validation/{batch}/adjudication.json) "
                    f"{result['passed']}/10{state}",
                    str(result["protected_loss_slots"]),
                ]
            )
        for label, group in tests.items():
            p = group[index]
            note = f"（停测，实发 {p['executed']} 槽）" if p["stopped"] else ""
            cols.extend(
                [
                    f"{p['passed']}/20 · {p['fraction']:.0%}{note}",
                    p["failures"] or "—",
                    str(p["protected_loss_slots"]),
                ]
            )
        lines.append("|" + "|".join(cols) + "|")

    def evidence(r):
        path = f"{archive}/{r['path']}"
        verdict = "interruption" if r["status"] == "interrupted" else "score"
        return (
            f"[判卷]({path}/{verdict}.json) · [事件]({path}/events.jsonl) · "
            f"[外视]({path}/agentview.mp4) · [腕视]({path}/robot0_eye_in_hand.mp4)"
        )

    lines += [
        "",
        "## 所有已发现的保护失守",
        "",
        "开发、校验与每轮正式测试分别保留。每项记录首次越界拍。"
        "中断且无回执的末拍不能确认，另见[中断表](interruptions.csv)。",
        "",
        "|阶段|批次|题号|槽号|保护项|首次失守拍|证据|",
        "|---|---|---:|---:|---|---:|---|",
    ]
    for r in losses:
        for name, tick in r["lost"].items():
            lines.append(
                f"|{r['phase']}|{r['batch']}|{r['index']}|{r['slot']}|"
                f"`{name}`|{tick}|{evidence(r)}|"
            )
    lines += [
        "",
        "## 各次校验与正式测试的失败",
        "",
        "下表列判卷未满足的条件。动作根因和整改见[故障分析](recovery.md)。"
        "截断后未发出的槽位只在[登记表](panels-slots.csv)留空。",
        "",
        "|阶段|批次|题号|槽号|执行拍数|判卷|证据|",
        "|---|---|---:|---:|---:|---|---|",
    ]
    for r in rows:
        if r["phase"] in {"validation", "final"} and not r["passed"]:
            lines.append(
                f"|{r['phase']}|{r['batch']}|{r['index']}|{r['slot']}|{r['steps']}|"
                f"{r['issue']}|{evidence(r)}|"
            )
    return "\n".join(lines) + "\n"


def catalogue(tasks, rows):
    clips = [
        dict(
            name=f"{r['index']:02d} · {r['phase']} · {r['batch']} · {r['slot']} · "
            + ("通过" if r["passed"] else r["issue"]),
            path=r["path"],
            task=tasks[r["index"]]["task"],
            loss=min(r["lost"].values(), default=None),
            steps=r["steps"],
            receipt="interruption.json" if r["status"] == "interrupted" else "score.json",
        )
        for r in reversed(rows)
        if r["video_bytes"]
    ]
    return (
        """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<title>VeriCaP · LIBERO 40</title><meta name="viewport" content="width=device-width, initial-scale=1">
<style>
body{background:#101822;color:#ebf2f8;max-width:1440px;margin:3vw auto;font:16px/1.5 system-ui;padding:0 3vw}
h1{font-weight:600;letter-spacing:.02em} select,button,input{font:inherit;color:inherit;background:#22364b;border:1px solid #45617d;border-radius:6px;padding:.5em;margin:.2em;max-width:94%}
section{display:grid;grid-template-columns:1fr 1fr;gap:1em}video{width:100%;border-radius:8px}a{color:#77d7ce}
@media(max-width:760px){section{grid-template-columns:1fr}} </style>
<h1>VeriCaP · LIBERO 40</h1><input id="search" placeholder="题号、批次或失守"><select id="clips"></select>
<p id="task"></p><section><div>外视<video controls id="main" preload="metadata"></video></div>
<div>腕视<video muted id="wrist" preload="metadata"></video></div></section>
<button id="prev">上一拍</button><button id="next">下一拍</button><button id="lost">首次失守</button>
<span id="counter"></span>　<a id="evidence">独立复放</a>　<a id="events">动作事件</a>
<script>const rows="""
        + json.dumps(clips, ensure_ascii=False).replace("</", "<\\/")
        + """;
const $=id=>document.getElementById(id), a=$('main'), b=$('wrist'), menu=$('clips');
let current;
function show(){
 if(menu.selectedIndex<0)return;
 current=rows[+menu.value];const path=current.path+'/';
 a.pause();b.pause();a.src=path+'agentview.mp4'; b.src=path+'robot0_eye_in_hand.mp4';
 $('task').textContent=current.task; $('evidence').href=path+current.receipt; $('events').href=path+'events.jsonl';
 $('lost').disabled=current.loss===null;}
function update(){menu.replaceChildren();const term=$('search').value.toLowerCase();
 rows.forEach((row,i)=>{if((row.name+' '+row.task).toLowerCase().includes(term))menu.add(new Option(row.name,i))}); show()}
function seek(t){a.pause();b.pause();a.currentTime=b.currentTime=Math.max(0,t/20+.0001)}
$('prev').onclick=()=>seek(Math.floor(20*a.currentTime)-1);$('next').onclick=()=>seek(Math.floor(20*a.currentTime)+1);
$('lost').onclick=()=>seek(current.loss);menu.onchange=show;$('search').oninput=update;
a.onplay=()=>{b.currentTime=a.currentTime;b.play()};a.onpause=()=>b.pause();
a.onseeked=()=>b.currentTime=a.currentTime;a.onratechange=()=>b.playbackRate=a.playbackRate;
a.ontimeupdate=()=>{if(Math.abs(b.currentTime-a.currentTime)>.06)b.currentTime=a.currentTime;
 if(current)$('counter').textContent=Math.min(current.steps,Math.floor(20*a.currentTime))+' / '+current.steps};
update();</script></html>"""
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    tasks = read(RESULTS / "tasks.json")
    rows, batches, summary = collect()
    cols = [
        "index",
        "scope",
        "phase",
        "batch",
        "slot",
        "seed",
        "passed",
        "independent",
        "status",
        "program",
        "steps",
        "unacknowledged",
        "replay_steps",
        "scoring_steps",
        "first",
        "stop",
        "stable",
        "loss",
        "unestablished",
        "held",
        "unsupported",
        "issue",
        "error",
        "wall_s",
        "cpu_s",
        "video_bytes",
        "path",
    ]
    table(RESULTS / "slots.csv", rows, cols)
    table(RESULTS / "losses.csv", [r for r in rows if r["loss"]], cols)
    table(RESULTS / "interruptions.csv", [r for r in rows if r["status"] == "interrupted"], cols)
    table(RESULTS / "batches.csv", batches, list(batches[0]))
    panels, positions = confirmed_panels(rows)
    if panels:
        table(RESULTS / "panels.csv", panels, list(panels[0]))
        table(RESULTS / "panels-slots.csv", positions, cols)
    diagnostics = [read(p) for p in sorted((BASE / "diagnostics").glob("*/*/*/summary.json"))]
    if diagnostics:
        table(RESULTS / "diagnostics.csv", diagnostics, list(diagnostics[0]))
    atomic_json(RESULTS / "resources.json", summary)
    replace(RESULTS / "progress.md", ledger(tasks, rows, summary))
    replace(RESULTS / "outcomes.md", outcomes(tasks, rows, panels, batches, summary["updated"]))
    replace(BASE / "videos.html", catalogue(tasks, rows))
    print(json.dumps(summary["totals"], ensure_ascii=False))


if __name__ == "__main__":
    main()
