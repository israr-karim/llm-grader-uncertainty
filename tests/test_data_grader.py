import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gd.data import Item, is_dev, load_asap_sas, load_ellipse
from gd.grader import build_prompt, load_variants, score_token_ids


def write(tmp, name, text):
    p = Path(tmp) / name
    p.write_text(text)
    return p


class Data(unittest.TestCase):
    def test_is_dev_is_stable_and_about_ten_percent(self):
        ids = [f"x-{i}" for i in range(5000)]
        self.assertEqual([is_dev(i) for i in ids], [is_dev(i) for i in ids])
        share = sum(map(is_dev, ids)) / len(ids)
        self.assertTrue(0.08 < share < 0.12, share)

    def test_asap_sas_drops_image_sets_and_missing_scores(self):
        csv = ("Id,essay_set,prompt,Score1,Score2,essay_text,image_urls\n"
               "1,1,Q1,2,3,an answer,\n"
               "2,3,Q3,1,1,needs picture,http://x\n"
               "3,1,Q1,,1,missing,\n")
        with tempfile.TemporaryDirectory() as t:
            items = load_asap_sas(write(t, "train.csv", csv))
        self.assertEqual([i.item_id for i in items], ["sas-1"])
        self.assertEqual((items[0].lo, items[0].hi, items[0].disagree, items[0].group), (0, 3, True, "set1"))

    def test_asap_sas_rejects_out_of_scale(self):
        csv = "Id,essay_set,prompt,Score1,Score2,essay_text,image_urls\n1,7,Q,3,1,a,\n"
        with tempfile.TemporaryDirectory() as t, self.assertRaises(ValueError):
            load_asap_sas(write(t, "train.csv", csv))

    def test_ellipse_drops_flags_and_zero(self):
        head = "Filename,Text,Overall_1,Overall_2,Identifying_Info_1,Identifying_Info_2\n"
        rows = ("10,good essay,3,4,0,0\n"
                "11,has a name,3,3,1,0\n"
                "12,unscorable,0,2,0,0\n")
        with tempfile.TemporaryDirectory() as t:
            items = load_ellipse(write(t, "e.csv", head + rows), write(t, "r.txt", "RUBRIC"))
        self.assertEqual([i.item_id for i in items], ["ell-10"])
        self.assertIn("RUBRIC", items[0].task)


class Grader(unittest.TestCase):
    def test_build_prompt(self):
        it = Item("d", "i", "g", "TASK", "ANSWER", 0, 2, 1, 1)
        out = build_prompt("{task}|{answer}|{lo}-{hi}", it)
        self.assertEqual(out, "TASK|ANSWER|0-2")

    def test_base_prompt_is_valid(self):
        self.assertIn("base", load_variants(min_variants=1))

    def test_score_token_ids(self):
        class Tok:
            def encode(self, s, add_special_tokens=False):
                return {"0": [10], "1": [11], " 1": [21], "2": [12], " 0": [5, 6], " 2": [5, 7]}[s]
        self.assertEqual(score_token_ids(Tok(), 0, 2), {0: [10], 1: [11, 21], 2: [12]})

        class Bad:
            def encode(self, s, add_special_tokens=False):
                return [1, 2]
        with self.assertRaises(ValueError):
            score_token_ids(Bad(), 0, 1)


if __name__ == "__main__":
    unittest.main()
