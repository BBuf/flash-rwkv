"""Run with python profile/test_summarize_traces.py."""
import unittest

from summarize_traces import timeline, read_mode
from pathlib import Path


def event(start, duration, category="kernel", name="op"):
    return dict(ph="X", cat=category, name=name, ts=start, dur=duration)


class TimelineTest(unittest.TestCase):
    step = event(0, 50, "user_annotation", "ProfilerStep#1")

    def test_unsorted_nested_overlap_and_clipped_cpu(self):
        row = timeline([self.step, event(25, 2), event(1, 10), event(3, 3),
                        event(10, 5), event(12, 30, "cpu_op"), event(27, 1)])
        self.assertEqual((row["total"], row["covered"], row["span"]), (21, 17, 27))
        self.assertEqual((row["gap"], row["overlap"]), (10, 10))

    def test_missing_or_ambiguous_events(self):
        for events in ([self.step], [event(1, 3)], [self.step, self.step, event(1, 3)],
                       [self.step, event(2, -1)]):
            with self.assertRaises(ValueError):
                timeline(events)

    def test_archive(self):
        archive = Path(__file__).with_name("rwkv6_profile_result")
        for mode in ("hf", "chunk", "recurrent", "cuda"):
            rows = read_mode(archive / mode)
            for row in rows:
                self.assertEqual(row["total"], row["covered"])
                self.assertLessEqual(row["gap"], row["span"] - row["covered"])
        outlier = read_mode(archive / "recurrent")[-1]
        self.assertEqual((outlier["total"], outlier["span"], outlier["gap"]), (129, 22522, 19734))
        self.assertEqual((outlier["cpu"], outlier["overlap"]), ("aten::log_sigmoid", 19044))


if __name__ == "__main__":
    unittest.main()
