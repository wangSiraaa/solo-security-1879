"""值守覆盖核查：把原始回放里“任务真正摸到处理器”的时段，换算成具名岗位的
在岗时段，再按轮值表核对要求区间里是否真有岗位在服务。

与 `interpreter` 的分工：

* interpreter 给出每个事件（任务）的到达 / 启动 / 完成。启动到完成之间可能被
  更高级任务抢占，**整段并不等于真正执行**。
* 本模块把被抢占的子区间从父任务里减掉，得到 half-open（含起时、不含止时）的
  真实处理器时段；再按任务→岗位的已签对应汇总成岗位在岗时段。

覆盖结论分三种，互不代填：

* ``covered``       — 要求区间内有允许岗位真正在服务；
* ``uncovered``     — 回放已确定该段无人服务（最早一段即“最早缺口”）；
* ``undetermined``  — 缺证：回放尚未确定（超出回放时限，或记录未收齐 / 中继中断），
  既不算有人也不算无人。

批次规则：轮值表（及据此出的闭班回执）是“任务终止件”，只在与本场回放属于
同一批次时生效；批次不符时仍可打印板端诊断，但不得据此签字或释放钥匙。
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .interpreter import EventRecord, ReplayResult

Interval = tuple[int, int]          # half-open [start, end)
Segment = tuple[int, int, str, str | None]   # start, end, status, witness_post

COVERED = "covered"
UNCOVERED = "uncovered"
UNDETERMINED = "undetermined"


# ---------------------------------------------------------------------------
# 区间工具（全部 half-open）
# ---------------------------------------------------------------------------
def merge_intervals(intervals) -> list[Interval]:
    out: list[Interval] = []
    for a, b in sorted((int(a), int(b)) for a, b in intervals):
        if b <= a:
            continue
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def subtract_intervals(start: int, end: int, spans) -> list[Interval]:
    """从 [start, end) 里减掉若干子区间，返回剩余的真实执行时段。"""
    cur = start
    out: list[Interval] = []
    for a, b in merge_intervals(spans):
        if b <= cur:
            continue
        if a > cur:
            out.append((cur, min(a, end)))
        cur = max(cur, b)
        if cur >= end:
            break
    if cur < end:
        out.append((cur, end))
    return [(a, b) for a, b in out if b > a]


def intersect_intervals(a_list, b_list) -> list[Interval]:
    a, b = merge_intervals(a_list), merge_intervals(b_list)
    out: list[Interval] = []
    i = j = 0
    while i < len(a) and j < len(b):
        lo, hi = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if lo < hi:
            out.append((lo, hi))
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return out


def _covered_by(intervals, t: int) -> bool:
    return any(a <= t < b for a, b in intervals)


# ---------------------------------------------------------------------------
# 1. 任务真实处理器时段
# ---------------------------------------------------------------------------
@dataclass
class TaskOccupancy:
    """一个任务在原始回放里的进入 / 抢占 / 重返 / 完成。"""
    seq: int
    level: str
    arrival: int
    started: int | None
    finished: int | None
    state: str
    preempted: list[Interval] = field(default_factory=list)   # 被更高级任务占去的子区间
    served: list[Interval] = field(default_factory=list)      # 真正摸到处理器的时段
    resumes: list[int] = field(default_factory=list)          # 抢占结束后重返服务的时刻

    def as_dict(self) -> dict:
        return {
            "seq": self.seq,
            "level": self.level,
            "arrival": self.arrival,
            "started": self.started,
            "finished": self.finished,
            "state": self.state,
            "preempted": [list(x) for x in self.preempted],
            "served": [list(x) for x in self.served],
            "resumes": list(self.resumes),
        }


def processor_occupancy(records: list[EventRecord]) -> list[TaskOccupancy]:
    """把启动/完成之间的墙钟跨度还原成真实执行时段。

    单个处理器上事件只会**嵌套**而不会并行：高级任务若完全落在某个低级任务的
    启动—完成之间，就是它的子区间。一个任务真正占处理器的时段 = 自身跨度减去
    所有直接子区间。同一层的兄弟区间可能首尾相接，先合并再相减即可。
    """
    served = [r for r in records if r.started is not None and r.finished is not None]
    out: list[TaskOccupancy] = []
    for r in records:
        occ = TaskOccupancy(r.seq, r.level, r.arrival, r.started, r.finished, r.state)
        if r.started is not None and r.finished is not None:
            contained = [
                (c.started, c.finished)
                for c in served
                if c is not r
                and c.started >= r.started
                and c.finished <= r.finished
                and (c.started, c.finished) != (r.started, r.finished)
            ]
            # 只保留“最外层”的嵌套区间：被另一个嵌套区间包含的更深层由外层代表
            direct = [
                span for span in contained
                if not any(
                    span != other and other[0] <= span[0] and span[1] <= other[1]
                    for other in contained
                )
            ]
            occ.preempted = merge_intervals(direct)
            occ.served = subtract_intervals(r.started, r.finished, occ.preempted)
            occ.resumes = sorted(
                {b for _, b in occ.preempted if b < r.finished}
            )
        out.append(occ)
    return out


# ---------------------------------------------------------------------------
# 2. 轮值表与岗位在岗时段
# ---------------------------------------------------------------------------
def _qualified_windows(post: str, positions: dict) -> list[Interval] | None:
    """岗位的“有资格”时段；未声明上限则返回 None（视为全程有效）。"""
    spec = positions.get(post)
    if not spec:
        return None
    q = spec.get("qualified")
    if not q:
        return None
    return merge_intervals([(int(a), int(b)) for a, b in q])


def _facility_open_map(facilities: dict) -> dict[str, bool]:
    """机台 → 其对应岗位当下是否可用。

    一条设施既可显式写 ``post`` 指向某岗位，也可直接用岗位名作键。任一台为该
    岗位服务的机台闭合，演练员又不可替班，则该岗位此段不算真正在服务。
    """
    status: dict[str, bool] = {}
    for name, spec in facilities.items():
        post = spec.get("post", name)
        opened = bool(spec.get("open", True))
        status[post] = status.get(post, True) and opened
    return status


def post_service(occupancies: list[TaskOccupancy], task_post: dict) -> dict[str, list[Interval]]:
    """按已签的“任务等级 → 具名岗位”对应，汇总每个岗位的真实在岗时段。"""
    raw: dict[str, list[Interval]] = {}
    for occ in occupancies:
        post = task_post.get(occ.level)
        if post is None:
            continue
        raw.setdefault(post, []).extend(occ.served)
    return {post: merge_intervals(ivs) for post, ivs in raw.items()}


def effective_service(raw: dict[str, list[Interval]], positions: dict,
                      facilities: dict) -> dict[str, list[Interval]]:
    """在岗时段还要受两道约束：机台是否闭合、岗位是否在该课程区间被承认有资格。"""
    out: dict[str, list[Interval]] = {}
    open_map = _facility_open_map(facilities)
    for post, ivs in raw.items():
        if not open_map.get(post, True):
            out[post] = []
            continue
        q = _qualified_windows(post, positions)
        out[post] = intersect_intervals(ivs, q) if q is not None else list(ivs)
    return out


# ---------------------------------------------------------------------------
# 3. 逐段覆盖
# ---------------------------------------------------------------------------
@dataclass
class RequirementResult:
    start: int
    end: int
    posts: list[str]
    segments: list[Segment]
    earliest_gap: int | None
    covered: int
    uncovered: int
    undetermined: int

    def as_dict(self) -> dict:
        return {
            "start": self.start,
            "end": self.end,
            "posts": list(self.posts),
            "segments": [
                {"start": a, "end": b, "status": st, "witness": w}
                for a, b, st, w in self.segments
            ],
            "earliest_gap": self.earliest_gap,
            "covered_us": self.covered,
            "uncovered_us": self.uncovered,
            "undetermined_us": self.undetermined,
        }


def _classify(lo: int, hi: int, allowed: list[str],
              effective: dict[str, list[Interval]],
              undetermined: list[Interval]) -> list[Segment]:
    bounds = {lo, hi}
    for a, b in undetermined:
        if b > lo and a < hi:
            a2, b2 = max(a, lo), min(b, hi)
            if a2 < b2:
                bounds.update((a2, b2))
    for p in allowed:
        for a, b in effective.get(p, ()):
            if b > lo and a < hi:
                a2, b2 = max(a, lo), min(b, hi)
                if a2 < b2:
                    bounds.update((a2, b2))

    pts = sorted(bounds)
    raw: list[list] = []
    for a, b in zip(pts, pts[1:]):
        if b <= a:
            continue
        mid = a
        if _covered_by(undetermined, mid):
            status, witness = UNDETERMINED, None
        else:
            witness = next((p for p in allowed if _covered_by(effective.get(p, ()), mid)), None)
            status = COVERED if witness else UNCOVERED
        raw.append([a, b, status, witness])

    merged: list[list] = []
    for a, b, st, w in raw:
        if merged and merged[-1][2] == st and merged[-1][3] == w and merged[-1][1] == a:
            merged[-1][1] = b
        else:
            merged.append([a, b, st, w])
    return [tuple(x) for x in merged]


def _unresolved_windows(records: list[EventRecord], horizon: int) -> list[Interval]:
    """完整回放里仍未落定的记录：到达/启动后没有完成的时段属缺证。"""
    out: list[Interval] = []
    for r in records:
        if r.started is not None and r.finished is None:
            out.append((r.started, horizon))
        elif r.started is None and r.state in ("deferred_overflow", "arrived"):
            out.append((r.arrival, horizon))
    return merge_intervals([(a, b) for a, b in out if b > a])


# ---------------------------------------------------------------------------
# 4. 汇总评估
# ---------------------------------------------------------------------------
@dataclass
class DutyReport:
    batch: str | None
    replay_batch: str | None
    batch_ok: bool
    drill_ended: bool
    complete: bool
    horizon: int
    occupancies: list[TaskOccupancy]
    post_intervals: dict[str, list[Interval]]
    effective: dict[str, list[Interval]]
    closed_facilities: list[str]
    requirements: list[RequirementResult]
    earliest_gap: int | None
    undetermined: list[Interval]
    can_continue: bool
    signable: bool
    reasons: list[str]

    def as_dict(self) -> dict:
        return {
            "batch": self.batch,
            "replay_batch": self.replay_batch,
            "batch_ok": self.batch_ok,
            "drill_ended": self.drill_ended,
            "complete": self.complete,
            "horizon": self.horizon,
            "occupancies": [o.as_dict() for o in self.occupancies],
            "post_intervals": {p: [list(x) for x in ivs] for p, ivs in self.post_intervals.items()},
            "effective": {p: [list(x) for x in ivs] for p, ivs in self.effective.items()},
            "closed_facilities": list(self.closed_facilities),
            "requirements": [r.as_dict() for r in self.requirements],
            "earliest_gap": self.earliest_gap,
            "undetermined": [list(x) for x in self.undetermined],
            "can_continue": self.can_continue,
            "signable": self.signable,
            "reasons": list(self.reasons),
        }


def evaluate(result: ReplayResult, sheet: dict, *,
             replay_batch: str | None = None,
             drill_ended: bool = False,
             known_until: int | None = None,
             complete: bool = False,
             extra_undetermined=None) -> DutyReport:
    """核心评估。

    * ``complete=True`` 用于班末闭班：回放已收齐，未落定记录与超出时限都算缺证。
    * ``known_until`` 用于实时排演的中途询问：只对已确定的时段下结论，前方仍
      等待的时段属缺证，但**不**妨碍“能否继续”。
    """
    horizon = known_until if known_until is not None else result.finished_at
    occupancies = processor_occupancy(result.records)
    task_post = sheet.get("task_post", {})
    positions = sheet.get("positions", {})
    facilities = sheet.get("facilities", {})

    raw = post_service(occupancies, task_post)
    eff = effective_service(raw, positions, facilities)
    for post in raw:                       # 无原始在岗的岗位也纳入，便于诊断
        eff.setdefault(post, [])

    undetermined: list[Interval] = []
    if extra_undetermined:
        undetermined.extend(extra_undetermined)
    if complete:
        undetermined.extend(_unresolved_windows(result.records, horizon))
    if known_until is not None and known_until < result.finished_at:
        undetermined.append((known_until, result.finished_at))
    undetermined = merge_intervals(undetermined)

    batch = sheet.get("batch")
    batch_ok = replay_batch is not None and replay_batch == batch
    closed = sorted(p for p, opened in _facility_open_map(facilities).items() if not opened)

    reasons: list[str] = []
    if not batch_ok:
        reasons.append(
            f"批次不符：轮值表批次 {batch!r}，本场回放批次 {replay_batch!r}；"
            "终止件不得用于非本批次回放（旧板端诊断仍可查）"
        )

    reqs: list[RequirementResult] = []
    global_undet: list[Interval] = []
    for req in sheet.get("requirements", []):
        lo, hi = int(req["start"]), int(req["end"])
        allowed = list(req.get("posts", []))
        segs = _classify(lo, hi, allowed, eff, undetermined)
        e_gap = next((a for a, _, st, _ in segs if st == UNCOVERED), None)
        cov = sum(b - a for a, b, st, _ in segs if st == COVERED)
        unc = sum(b - a for a, b, st, _ in segs if st == UNCOVERED)
        und = sum(b - a for a, b, st, _ in segs if st == UNDETERMINED)
        reqs.append(RequirementResult(lo, hi, allowed, segs, e_gap, cov, unc, und))
        global_undet.extend((a, b) for a, b, st, _ in segs if st == UNDETERMINED)
        if unc:
            reasons.append(
                f"要求区间 [{lo},{hi}) 有 {unc}us 无人服务，最早缺口 {e_gap}us"
            )

    gaps = [r.earliest_gap for r in reqs if r.earliest_gap is not None]
    earliest = min(gaps) if gaps else None
    global_undet = merge_intervals(global_undet)

    can_continue = batch_ok and not gaps
    signable = can_continue and drill_ended and not global_undet
    if not drill_ended:
        reasons.append("演练尚未确认结束，不得据值守单释放教室钥匙")
    if global_undet:
        reasons.append(
            "仍有缺证时段，未形成可核的闭班回执前不得认定已覆满全过程："
            + "，".join(f"[{a},{b})" for a, b in global_undet)
        )

    return DutyReport(
        batch=batch,
        replay_batch=replay_batch,
        batch_ok=batch_ok,
        drill_ended=drill_ended,
        complete=complete,
        horizon=horizon,
        occupancies=occupancies,
        post_intervals=raw,
        effective=eff,
        closed_facilities=closed,
        requirements=reqs,
        earliest_gap=earliest,
        undetermined=global_undet,
        can_continue=can_continue,
        signable=signable,
        reasons=reasons,
    )


def build_certificate(report: DutyReport) -> dict:
    """仅在可签字时生成带证明的闭班逐段覆盖回执。"""
    if not report.signable:
        raise ValueError("尚不可闭班：" + "；".join(report.reasons))
    return {
        "schema": "fwstack/duty-cert/v1",
        "batch": report.batch,
        "replay_batch": report.replay_batch,
        "drill_ended": report.drill_ended,
        "covered_through": report.horizon,
        "requirements": [r.as_dict() for r in report.requirements],
        "positions": {
            post: {"effective": [list(x) for x in ivs]}
            for post, ivs in report.effective.items()
        },
    }
