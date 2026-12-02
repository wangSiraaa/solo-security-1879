"""fwstack 离线工具的单元测试：python3 -m unittest discover -s tests。"""
import json
import os
import tempfile
import unittest

from fwstack.analyzer import analyze
from fwstack.deliver import build_config, load_config, save_config, verify_fingerprints
from fwstack.duty import (
    build_certificate,
    evaluate,
    intersect_intervals,
    processor_occupancy,
    subtract_intervals,
)
from fwstack.interpreter import ReplayError, replay
from fwstack.model import ISOLATED, SHARED
from fwstack.parser import ParseError, parse_board_file, parse_program_file

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROG = os.path.join(ROOT, "examples/programs/sampler.fw")
PROG_LATE = os.path.join(ROOT, "examples/programs/sampler_late.fw")
PROG_WIDE = os.path.join(ROOT, "examples/programs/sampler_wide.fw")
BOARDS = os.path.join(ROOT, "examples/boards/boards.fwboard")


def board(name):
    return parse_board_file(BOARDS, name)


class ParserTests(unittest.TestCase):
    def test_parses_program_and_board(self):
        prog = parse_program_file(PROG)
        self.assertEqual(set(prog.modes), {"SAMPLE", "CALIB"})
        self.assertEqual(set(prog.isrs), {"high", "low"})
        nano = board("NANO")
        self.assertEqual(nano.ram_total, 1024)
        self.assertEqual([(s, z) for s, z in nano.free_gaps()], [(0, 896)])

    def test_reserved_fragments(self):
        nano_p = board("NANO_P")
        self.assertEqual(nano_p.free_gaps(), [(0, 704), (784, 112)])

    def test_rejects_call_to_handler(self):
        bad = """
        program p {
          mode A entry e;
          irq high handler h arrivals 1 per_period;
          irq low handler l arrivals 1 per_period;
          func e(frame 10 bytes, work 1 us) { call h; }
          func h(frame 10 bytes, work 1 us) {}
          func l(frame 10 bytes, work 1 us) {}
        }"""
        with self.assertRaises(ParseError):
            from fwstack.parser import parse_program_text
            parse_program_text(bad)

    def test_rejects_overlapping_reserves(self):
        bad = """
        board B {
          ram 100 bytes;
          reserve a [10, 30);
          reserve b [20, 40);
          period 100 us;
          deadline high 10 us;
          deadline low 20 us;
        }"""
        from fwstack.parser import parse_boards_text
        with self.assertRaises(ParseError):
            parse_boards_text(bad)


class AnalysisTests(unittest.TestCase):
    def setUp(self):
        self.prog = parse_program_file(PROG)
        self.nano = board("NANO")

    def test_baseline_numbers(self):
        r = analyze(self.prog, self.nano)
        self.assertTrue(r.ok, r.gaps)
        self.assertEqual(r.mode_reports["SAMPLE"].fg_peak, 344)
        self.assertEqual(r.level_reports["high"].worst_response, 1150)
        self.assertEqual(r.level_reports["low"].worst_response, 1950)
        # 高打断低的嵌套中断栈峰值
        self.assertEqual(r.level_reports["low"].nested_peak, 420)
        # 共享栈：最深前台帧 + 嵌套中断链
        self.assertEqual(r.plans[SHARED].peak, 704)
        # 隔离栈：前台峰值 + 中断栈峰值
        self.assertEqual(r.plans[ISOLATED].peak, 352 + 420)
        self.assertTrue(r.plans[SHARED].fits)
        self.assertTrue(r.plans[ISOLATED].fits)

    def test_late_variant_breaks_high_deadline(self):
        r = analyze(parse_program_file(PROG_LATE), self.nano)
        self.assertFalse(r.ok)
        self.assertTrue(any("响应违约" in g and "high" in g for g in r.gaps))
        self.assertEqual(r.level_reports["high"].worst_response, 1640)

    def test_wide_variant_has_shortest_closed_window(self):
        r_base = analyze(self.prog, self.nano)
        r_wide = analyze(parse_program_file(PROG_WIDE), self.nano)
        self.assertLess(r_wide.level_reports["high"].max_closed,
                        r_base.level_reports["high"].max_closed)
        self.assertEqual(r_wide.level_reports["high"].worst_response, 560)

    def test_fragmentation_blocks_isolated_but_not_shared(self):
        r = analyze(self.prog, board("NANO_P"))
        self.assertTrue(r.plans[SHARED].fits)
        self.assertFalse(r.plans[ISOLATED].fits)
        self.assertTrue(any("碎片" in g for g in r.plans[ISOLATED].gaps))

    def test_pure_fragmentation_despite_sufficient_total(self):
        # NANO_F：空闲总量 800B > 隔离栈 772B，但每块仅 400B，两种接法都失败
        r = analyze(self.prog, board("NANO_F"))
        self.assertEqual(sum(s for _, s in board("NANO_F").free_gaps()), 800)
        self.assertFalse(r.plans[SHARED].fits)
        self.assertFalse(r.plans[ISOLATED].fits)
        for plan in r.plans.values():
            self.assertTrue(all("碎片" in g for g in plan.gaps))

    def test_tight_deadline_board(self):
        r = analyze(parse_program_file(PROG_WIDE), board("MID"))
        self.assertTrue(r.ok, r.gaps)
        r2 = analyze(self.prog, board("MID"))
        self.assertFalse(r2.ok)  # 基线版 W=950，high 响应 1150 > 600


class DeliveryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.prog = parse_program_file(PROG)
        self.board = board("NANO")
        self.result = analyze(self.prog, self.board)

    def test_build_and_replay_shared(self):
        cfg = build_config(self.result, SHARED)
        path = os.path.join(self.tmp, "cfg.json")
        save_config(cfg, path)
        loaded = load_config(path)
        self.assertEqual(verify_fingerprints(loaded, ROOT), [])
        # low 在 sensor_read 调用树内进入，high 再在 low 的 lo_window 内
        # 嵌套（high 启动早于 low 完成即证明嵌套）。实测峰值不得超过静态
        # 分析给出的 704B 安全上界。
        events = [
            {"at": 1000, "level": "low"},
            {"at": 1500, "level": "high"},
            {"at": 1900, "level": "high"},
        ]
        rep = replay(loaded, events, mode="SAMPLE", base_dir=ROOT)
        self.assertTrue(rep.ok, rep.violations)
        self.assertEqual(rep.stack_model, SHARED)
        self.assertLessEqual(rep.peak_bytes, loaded["guarantees"]["shared_peak_bytes"])
        self.assertEqual(loaded["guarantees"]["shared_peak_bytes"], 704)
        self.assertGreater(rep.peak_bytes,
                           loaded["guarantees"]["foreground_peak_bytes"])
        served = [r for r in rep.records if r.state == "served"]
        self.assertEqual(len(served), 3)
        # 高优先级在低级处理期间启动并先于低级完成 -> 嵌套返回
        hi = next(r for r in rep.records if r.level == "high" and r.arrival == 1500)
        lo = rep.records[0]
        self.assertGreater(hi.started, lo.started)
        self.assertLess(hi.finished, lo.finished)
    def test_isolated_capacity_accounting(self):
        cfg = build_config(self.result, ISOLATED)
        events = [{"at": 1000, "level": "low"}, {"at": 1100, "level": "high"}]
        rep = replay(cfg, events, mode="SAMPLE", base_dir=ROOT)
        self.assertTrue(rep.ok, rep.violations)
        # 隔离栈：任一侧物理深度都不超过中断栈 420B
        self.assertLessEqual(rep.peak_bytes, 420)

    def test_replay_rejects_over_bound_event_list(self):
        cfg = build_config(self.result, SHARED)
        events = [{"at": i * 100, "level": "high"} for i in range(3)]
        with self.assertRaises(ReplayError):
            replay(cfg, events, base_dir=ROOT)

    def test_fingerprint_fails_after_program_change(self):
        cfg = build_config(self.result, SHARED)
        # 把交付配置指向“仅移动开放点”的变体，指纹必须失配
        cfg["program"]["path"] = os.path.relpath(PROG_LATE, ROOT)
        problems = verify_fingerprints(cfg, ROOT)
        self.assertEqual(len(problems), 1)
        self.assertIn("指纹失配", problems[0])
        with self.assertRaises(ReplayError):
            replay(cfg, [{"at": 100, "level": "high"}], base_dir=ROOT)

    def test_cannot_deliver_unfit_model(self):
        r = analyze(self.prog, board("NANO_P"))
        with self.assertRaises(ValueError):
            build_config(r, ISOLATED)


class ReplaySemanticsTests(unittest.TestCase):
    def setUp(self):
        self.cfg = build_config(
            analyze(parse_program_file(PROG), board("NANO")), SHARED
        )

    def test_deferred_event_waits_for_open_region(self):
        # 事件在封闭区间（setup 阶段）到达，必须推迟到 sample_window 才启动
        events = [{"at": 100, "level": "high"}]
        rep = replay(self.cfg, events, mode="SAMPLE", base_dir=ROOT)
        self.assertTrue(rep.ok, rep.violations)
        rec = rep.records[0]
        # 封闭区间 950us 后才进入开放区间
        self.assertGreaterEqual(rec.started, 950)
        self.assertEqual(rec.latency, rec.started - rec.arrival)

    def test_deadline_violation_reported(self):
        # 构造一块能装下、但 high 最晚响应卡到 500us 的临时板卡：
        # 静态分析仍达标（最坏响应 560 不达标，故改用 600 交付），
        # 再把配置中的 deadline 收紧到 500，回放必须报告违约。
        wide = parse_program_file(PROG_WIDE)
        tight = board("MID")                      # high deadline 600，最坏 560 达标
        cfg = build_config(analyze(wide, tight), SHARED)
        cfg["guarantees"]["deadline_us"]["high"] = 500
        events = [{"at": 100, "level": "high"}]
        rep = replay(cfg, events, mode="SAMPLE", base_dir=ROOT)
        self.assertFalse(rep.ok)
        self.assertTrue(any("超过最晚响应" in v for v in rep.violations))


class IntervalMathTests(unittest.TestCase):
    def test_subtract_removes_nested_spans(self):
        self.assertEqual(subtract_intervals(0, 100, [(30, 50)]), [(0, 30), (50, 100)])
        self.assertEqual(subtract_intervals(0, 100, [(30, 50), (60, 70)]),
                         [(0, 30), (50, 60), (70, 100)])

    def test_intersect_and_half_open(self):
        self.assertEqual(intersect_intervals([(0, 10)], [(5, 20)]), [(5, 10)])
        # half-open：端点相接不算重叠
        self.assertEqual(intersect_intervals([(0, 10)], [(10, 20)]), [])


def _cfg(prog_path=None, stack=SHARED):
    prog = parse_program_file(prog_path or PROG)
    return build_config(analyze(prog, board("NANO")), stack)


def _duty_sheet(lo, hi, posts, *, task_post=None, positions=None,
                facilities=None, batch="B1"):
    return {
        "batch": batch,
        "task_post": task_post or {"high": "urgent", "low": "nonurgent"},
        "positions": positions or {},
        "facilities": facilities or {},
        "requirements": [{"start": lo, "end": hi, "posts": list(posts)}],
    }


class DutyOccupancyTests(unittest.TestCase):
    """真实处理器时段：被更高级任务抢占的子区间要从墙钟跨度里剥掉。"""

    def setUp(self):
        self.cfg = _cfg()

    def test_single_preemption_real_seconds(self):
        # 引用示例：急务复读实际起于 1530、止于 1730；低速任务在 1530-1730 被抢占。
        rep = replay(self.cfg, [
            {"at": 1000, "level": "low"},
            {"at": 1500, "level": "high"},
            {"at": 1900, "level": "high"},
        ], mode="SAMPLE", base_dir=ROOT)
        occ = {o.seq: o for o in processor_occupancy(rep.records)}
        self.assertEqual(occ[0].preempted, [(1530, 1730)])
        self.assertEqual(occ[0].served, [(1110, 1530), (1730, 1910)])
        self.assertEqual(occ[1].served, [(1530, 1730)])      # 急务自始至终独享
        self.assertEqual(occ[1].resumes, [])

    def test_double_preemption_and_resume(self):
        rep = replay(self.cfg, [
            {"at": 1000, "level": "low"},
            {"at": 1300, "level": "high"},
            {"at": 1600, "level": "high"},
        ], mode="SAMPLE", base_dir=ROOT)
        occ = {o.seq: o for o in processor_occupancy(rep.records)}
        # 两次抢占合并成一整段，之后重返一次
        self.assertEqual(occ[0].preempted, [(1530, 1930)])
        self.assertEqual(occ[0].resumes, [1930])
        self.assertEqual(occ[0].served, [(1110, 1530), (1930, 2110)])

    def test_half_open_means_no_double_count(self):
        rep = replay(self.cfg, [{"at": 1500, "level": "high"}],
                     mode="SAMPLE", base_dir=ROOT)
        occ = processor_occupancy(rep.records)[0]
        # [a,b) 与 [b,c) 不重叠：总执行恰好等于跨度
        total = sum(b - a for a, b in occ.served)
        self.assertEqual(total, (occ.finished - occ.started))


class DutyCoverageTests(unittest.TestCase):
    def setUp(self):
        self.cfg = _cfg()
        self.rep = replay(self.cfg, [
            {"at": 1000, "level": "low"},
            {"at": 1500, "level": "high"},
            {"at": 1900, "level": "high"},
        ], mode="SAMPLE", base_dir=ROOT)

    def test_urgent_alone_covers_its_own_interval(self):
        rep = evaluate(self.rep, _duty_sheet(1530, 1730, ["urgent"]),
                       replay_batch="B1", drill_ended=True, complete=True)
        self.assertTrue(rep.signable, rep.reasons)
        self.assertEqual(rep.requirements[0].segments,
                         [(1530, 1730, "covered", "urgent")])
        self.assertIsNone(rep.requirements[0].earliest_gap)

    def test_no_qualified_post_leaves_earliest_gap(self):
        # 该段只承认非紧急岗位，而它正被急务抢走 -> 无人
        rep = evaluate(self.rep, _duty_sheet(1530, 1730, ["nonurgent"]),
                       replay_batch="B1", drill_ended=True, complete=True)
        self.assertFalse(rep.signable)
        self.assertEqual(rep.earliest_gap, 1530)
        self.assertEqual(rep.requirements[0].segments,
                         [(1530, 1730, "uncovered", None)])

    def test_later_urgent_does_not_fill_earlier_interval(self):
        # 合格急务更晚到达，原区间无人 -> 不能签完
        rep = replay(self.cfg, [
            {"at": 1000, "level": "low"},
            {"at": 1800, "level": "high"},
        ], mode="SAMPLE", base_dir=ROOT)
        out = evaluate(rep, _duty_sheet(1530, 1730, ["urgent"]),
                       replay_batch="B1", drill_ended=True, complete=True)
        self.assertEqual(out.earliest_gap, 1530)
        self.assertFalse(out.signable)

    def test_closed_facility_voids_service(self):
        # 仅把该段复读台随设施停用：即便回放里急务在跑，也不准签
        sheet = _duty_sheet(1530, 1730, ["urgent"],
                            facilities={"repeater_bench": {"post": "urgent", "open": False}})
        out = evaluate(self.rep, sheet, replay_batch="B1", drill_ended=True, complete=True)
        self.assertEqual(out.closed_facilities, ["urgent"])
        self.assertEqual(out.requirements[0].segments,
                         [(1530, 1730, "uncovered", None)])
        self.assertFalse(out.signable)

    def test_post_qualified_only_in_first_half_earliest_gap(self):
        # 连续两次抢占；非紧急岗位只在前半 [0,1700) 被承认为有资格
        rep = replay(self.cfg, [
            {"at": 1000, "level": "low"},
            {"at": 1300, "level": "high"},
            {"at": 1600, "level": "high"},
        ], mode="SAMPLE", base_dir=ROOT)
        sheet = _duty_sheet(
            1110, 2110, ["nonurgent"],
            positions={"nonurgent": {"qualified": [[0, 1700]]}},
        )
        out = evaluate(rep, sheet, replay_batch="B1", drill_ended=True, complete=True)
        # 前半段真实服务且被承认；1530 起被抢占、且资格也已过期
        self.assertEqual(out.effective["nonurgent"], [(1110, 1530)])
        self.assertEqual(out.earliest_gap, 1530)
        self.assertFalse(out.signable)

    def test_batch_mismatch_blocks_signature_but_keeps_diagnostics(self):
        out = evaluate(self.rep, _duty_sheet(1530, 1730, ["urgent"]),
                       replay_batch="OTHER", drill_ended=True, complete=True)
        self.assertFalse(out.batch_ok)
        self.assertFalse(out.signable)
        self.assertTrue(any("批次不符" in r for r in out.reasons))
        # 旧板端诊断仍可查：覆盖明细仍然算出来
        self.assertEqual(out.requirements[0].segments,
                         [(1530, 1730, "covered", "urgent")])

    def test_signature_requires_drill_ended(self):
        out = evaluate(self.rep, _duty_sheet(1530, 1730, ["urgent"]),
                       replay_batch="B1", drill_ended=False, complete=True)
        self.assertTrue(out.can_continue)
        self.assertFalse(out.signable)
        with self.assertRaises(ValueError):
            build_certificate(out)

    def test_midway_known_until_marks_tail_undetermined(self):
        out = evaluate(self.rep, _duty_sheet(1530, 1730, ["urgent"]),
                       replay_batch="B1", drill_ended=False, known_until=1600)
        self.assertTrue(out.can_continue)       # 中途问能否继续：能
        self.assertEqual(out.requirements[0].segments,
                         [(1530, 1600, "covered", "urgent"),
                          (1600, 1730, "undetermined", None)])
        self.assertFalse(out.signable)

    def test_midway_gap_stops_continuation(self):
        out = evaluate(self.rep, _duty_sheet(1530, 1730, ["nonurgent"]),
                       replay_batch="B1", known_until=1600)
        self.assertFalse(out.can_continue)
        self.assertEqual(out.earliest_gap, 1530)

    def test_unresolved_record_is_undetermined_not_filled(self):
        # 完整回放里仍有未落定记录：其时段标缺证，不代填为有人或无人
        from fwstack.duty import evaluate as ev
        from fwstack.interpreter import EventRecord, ReplayResult
        fake = ReplayResult(
            ok=True, mode="SAMPLE", stack_model=SHARED, peak_bytes=0,
            capacity_bytes=704, overflow=False, finished_at=2000,
            records=[EventRecord(0, "high", 100, started=1500, finished=None)],
        )
        out = ev(fake, _duty_sheet(1500, 2000, ["urgent"]),
                 replay_batch="B1", drill_ended=True, complete=True)
        self.assertEqual(out.requirements[0].segments,
                         [(1500, 2000, "undetermined", None)])
        self.assertFalse(out.signable)

    def test_certificate_has_proof_segments(self):
        out = evaluate(self.rep, _duty_sheet(1530, 1730, ["urgent"]),
                       replay_batch="B1", drill_ended=True, complete=True)
        cert = build_certificate(out)
        self.assertEqual(cert["schema"], "fwstack/duty-cert/v1")
        self.assertEqual(cert["batch"], "B1")
        self.assertEqual(cert["requirements"][0]["segments"][0]["status"], "covered")


if __name__ == "__main__":
    unittest.main()
