"""Tests for candidate prompt v1.15.0 and its case file (#290, D049): the owner's rulings from
#289's spot-check and #282's whole-article sale-listing criterion, stated in the prompt, and scored
by owner_rulings_289.json with #300's sale corrections as cases."""

import json
from pathlib import Path

import pytest

from scripts import compare_prompts
from src.data_collection.provenance import HUMAN_RULINGS
from src.evaluation.comparator import RULING_FAMILIES, matching_prompt_example, prompt_examples
from src.labeling.prompt_manager import PromptManager

ROOT = Path(__file__).resolve().parents[1]
PROMPTS_DIR = ROOT / "prompts" / "labeling"
CASES_DIR = PROMPTS_DIR / "eval_cases"
CASE_FILE = CASES_DIR / "owner_rulings_289.json"
ALL_CASE_FILES = sorted(CASES_DIR.glob("*.json"))

# The text evaluated in report v1.14.0_vs_v1.15.0_20261201T030544Z (failed D049's bar; frozen as the
# record, D049 §6). A later version takes over instead of an edit here.
V1_15_0_SYSTEM_HASH = "6100bc8d00b2"
V1_15_0_USER_HASH = "f9e786d07439"
V1_15_0_SCHEMA_HASH = "96064689a1f3"

# One phrase per change v1.15.0 states (#290); a reworded ruling fails here
RULING_PHRASES = {
    "whole_article": "**Sale, deal and shopping pieces: judge the whole article, not one sentence.**",
    "substantial": "`product` when describing or evaluating the brand's products is a substantial part of the piece",
    "retail_side": "its product description is limited to stock features any similar item has or to praise of the brand in general",
    "edition": "a distinct product the brand released, such as a special, limited, commemorative or seasonal edition or a collaboration, is `product` for that brand even with only a line of description for each item",
    "team_merch": "Ordinary licensed team or fan merchandise",
    "category": "describes or evaluates a specific product or a category of the brand's products",
    "results_depth": "An original, reported results story that breaks the brand's results down (by brand, channel or region) and gives the company's reasons for them is `financial`",
    "passing_scope": "A product named in passing in a story about something else (a celebrity's family member photographed in the brand's shoes, a building modeled on its product) is `mention_only`, not `product` or `retail_only`.",
    "passing_bullet": "**A product named in passing in a story about something else**",
    "sponsor_event": "An event named after its title sponsor (a festival, tour, race or invitational that carries the brand's name) is not a story about the sponsorship",
    "sponsor_bullet": "**An event named after its title sponsor**",
    "sponsor_exception": "unless the story is about the brand's role in the event.",
    "framing": "is a substantial part of the piece, however the piece is framed (a deal, a celebrity sighting, a gift guide):",
    "repairable": "(durable, repairable, quality, sustainable)",
    "guidance_alone": "Results or guidance reported on their own (against consensus or not)",
    "price_trigger": "a price move with only the event that triggered it (results, guidance)",
    "drop_explained": "a stock drop the article explains by tariffs or demand",
    "preview_teaser": "a short preview or teaser that asks a question about the stock without judging the brand",
    "exec_quote": "an executive's quote that only restates the figures or the guidance is not",
}

# Text the owner's answers on #307's review withdrew (2026-11-30); none may return
WITHDRAWN = (
    "One sentence is enough when it says how the product is built",
    "A sale listing or deal piece that also describes the product is `product`",
    "A sale listing that gives only the name, the price and a one-line blurb",
    "Build or performance detail for the products the piece lists is substantial",
    "a feature list",
    "however many features the piece lists",
    "deals roundups and gift guides are usually `retail_only`",
    "who wore it, what it inspired",
    "reports what the brand does in the event or decided about it",
)

# The owner's ruling per case: brand, sportswear, categories. One changes only with this table
# (#289's record, #282's ruling of 2026-11-30, #300's review, #290's guard comment).
EXPECTED = {
    "20262ea9-058f-497e-a606-56b8e9d7451c": ("Deckers", True, ()),
    "0f8d488c-44eb-4815-ac20-714b562f650c": ("Nike", False, None),
    "14ff9195-1cde-4820-b1cc-290053b71c66": ("Nike", False, None),
    "817009ec-b8ff-433e-a72b-59338a2e2ffe": ("Nike", False, None),
    "8803d7f5-f5af-4d59-8033-b9ffa664ac04": ("Columbia Sportswear", False, None),
    "a68fdab7-0f54-4213-9f58-09fafee246ed": ("Columbia Sportswear", False, None),
    "afe77d4c-b315-4ca3-be7e-a32e5302fdd3": ("Adidas", False, None),
    "91031fcc-c40b-4add-bed8-3ce2bafc9e43": ("Puma", True, ()),
    "7bd9b616-646b-433f-81c4-6bc5797b6e7e": ("Nike", False, None),
    "deca91df-4b8c-413f-8386-913f00a33ff6": ("Adidas", False, None),
    "6cd61de9-fbc3-453e-a5eb-c324ad95eb2a": ("Vans", False, None),
    "20cbcd27-e7d9-48f8-83be-9b76fa34b8a9": ("Adidas", False, None),
    "a4f1323c-d0ed-468b-9718-947a4c4f4bfd": ("Vans", False, None),
    "cc2393f9-5ce4-4449-b452-c84120d64bd2": ("Vans", False, None),
    "cf7846a7-3390-47dd-867c-265ad863ac9c": ("Patagonia", False, None),
    "faffdc87-48b0-49d3-be75-0828e07014c5": ("Skechers", True, ()),
    "d0e5c227-145a-45db-a3ac-a749a1987272": ("Athleta", True, ()),
    "f4399042-f7ba-404a-8f86-6d59d8565bc8": ("Timberland", True, ()),
    "85609112-528a-44ac-a729-b0f8cff98204": ("New Balance", True, ()),
    "67d3e7db-e3e7-434e-b27f-97951b9ccabe": ("Vuori", True, ()),
    "08698912-e3cc-401a-a838-1d7db38de1ce": ("Nike", False, None),
    "d9ba94c6-f01d-49ff-a759-c85ab398a641": ("Adidas", False, None),
    "1fe66929-a227-4ce3-a7fb-78df8661c7c9": ("Nike", True, ()),
    "887dc4d1-6642-4ae4-a629-54f5d0607d5d": ("ASICS", True, ()),
    "0956d655-01e5-42e4-8cea-8805f9711831": ("Patagonia", True, ()),
    "05b0ed9e-00e7-40b4-8c14-748c7ceb84c5": ("Anta", True, ()),
    "8b0719e4-faec-49f2-ae25-8d6d3de74706": ("Nike", True, ()),
    "3bb19314-ab3a-4a52-977f-09eb2c5df027": ("Hoka", True, ()),
    "6c12f566-f74d-45f3-b83d-254190b88b7a": ("Adidas", True, ()),
    "4068c564-5de9-4174-9f5e-45c7b9ea691c": ("Skechers", True, ()),
    "94a563b7-2c67-4c74-9884-66f7a4f35ee8": ("Converse", True, ()),
    "aa37cad0-25ac-49a1-9aa4-db23b0187e28": ("Nike", False, None),
}

# D049's corrections: rows v1.14.0 decided and the owner corrected, plus #282's boundary cases
CORRECTIONS = {
    "v115_correction_financial": {
        "20262ea9", "7bd9b616", "deca91df", "0f8d488c", "8803d7f5", "a68fdab7",
    },
    "v115_correction_passing": {"6cd61de9", "20cbcd27"},
    "v115_correction_sponsor": {"a4f1323c", "cc2393f9"},
    "v115_correction_sale": {
        "cf7846a7", "faffdc87", "d0e5c227", "f4399042", "85609112", "67d3e7db",
        "3bb19314", "6c12f566", "4068c564", "94a563b7",
    },
}

# D049's guards: confirmations v1.15.0 must not break
GUARDS = {
    "v115_guard_financial": {"08698912", "d9ba94c6", "91031fcc"},
    "v115_guard_sale": {"1fe66929", "887dc4d1"},
}

# Read, not barred (D049): the two edges of #282's criterion, and #290's guard comment rows
# and #289 short-skip rows whose shape matches text or guards the owner kept (#307 review, Q-A, Q-B)
READ_ONLY = {"aa37cad0", "0956d655", "05b0ed9e", "8b0719e4", "afe77d4c", "14ff9195", "817009ec"}


@pytest.fixture(scope="module")
def cases():
    return json.loads(CASE_FILE.read_text())["cases"]


@pytest.fixture(scope="module")
def specs():
    return compare_prompts.parse_case_file(json.loads(CASE_FILE.read_text()))


@pytest.fixture(scope="module")
def v1_15_0():
    return PromptManager(prompts_dir=PROMPTS_DIR).load_version("v1.15.0")


@pytest.fixture(scope="module")
def v1_14_0():
    return PromptManager(prompts_dir=PROMPTS_DIR).load_version("v1.14.0")


def _section(text: str, start: str, end: str) -> str:
    """The text of `text` from `start` up to the next `end`."""
    rest = text[text.index(start):]
    return rest[: rest.index(end, len(start))]


class TestCandidate:
    def test_text_is_frozen_at_the_evaluated_hashes(self, v1_15_0):
        """Any edit to v1.15.0 fails here: its eval is the record (D049 §6, D036)."""
        assert (v1_15_0.system_prompt_hash, v1_15_0.user_prompt_hash, v1_15_0.reply_schema_hash) == (
            V1_15_0_SYSTEM_HASH, V1_15_0_USER_HASH, V1_15_0_SCHEMA_HASH,
        ), "v1.15.0 changed: its evaluated text is the record; make a new version instead"

    def test_the_registry_records_the_failed_eval(self):
        entry = json.loads((PROMPTS_DIR / "registry.json").read_text())["versions"]["v1.15.0"]
        assert "Failed its contrastive eval against v1.14.0" in entry["description"]
        assert "6100bc8d00b2" in entry["description"]

    def test_registered_as_candidate_and_production_unchanged(self):
        registry = json.loads((PROMPTS_DIR / "registry.json").read_text())
        assert registry["production"] == "v1.14.0"
        entry = registry["versions"]["v1.15.0"]
        assert entry["tags"]["status"] == "candidate"
        assert entry["model_recommendations"] == registry["versions"]["v1.14.0"]["model_recommendations"]

    def test_config_names_its_version(self):
        config = json.loads((PROMPTS_DIR / "v1.15.0" / "config.json").read_text())
        old = json.loads((PROMPTS_DIR / "v1.14.0" / "config.json").read_text())
        assert config["version"] == "v1.15.0"
        assert {k: v for k, v in config.items() if k != "version"} == {
            k: v for k, v in old.items() if k != "version"
        }

    @pytest.mark.parametrize("name", ["user_prompt.txt", "reply_schema.json"])
    def test_user_prompt_and_schema_unchanged(self, name):
        assert (PROMPTS_DIR / "v1.15.0" / name).read_bytes() == (PROMPTS_DIR / "v1.14.0" / name).read_bytes()

    @pytest.mark.parametrize("key", sorted(RULING_PHRASES))
    def test_each_ruling_is_stated(self, v1_15_0, key):
        assert RULING_PHRASES[key] in v1_15_0.system_prompt

    @pytest.mark.parametrize("text", WITHDRAWN)
    def test_withdrawn_text_is_gone(self, v1_15_0, text):
        """#282: the line is a property of the whole article, not of one sentence; v1.14.0's two
        sale bullets, the genre prior and the wider wordings review found are gone."""
        assert text not in v1_15_0.system_prompt

    def test_the_v1_14_0_sale_bullets_were_there_to_withdraw(self, v1_14_0):
        for text in WITHDRAWN[:3]:
            assert text in v1_14_0.system_prompt

    def test_the_sponsor_named_festival_example_is_gone(self, v1_15_0):
        """Ruling 3's cases are Warped Tour stories; the Social table no longer calls one a
        sponsorship (D040 §2: no quoted example may match a case title)."""
        assert "Warped Tour" not in v1_15_0.system_prompt

    def test_the_criterion_sits_in_the_product_article_rule(self, v1_15_0):
        prompt = v1_15_0.system_prompt
        start = "**Product-article rule** (the one rule"
        assert prompt.count(start) == 1 and prompt.index(start) > prompt.index("**`mention_only`")
        rule = _section(prompt, start, "**`financial`")
        for key in ("whole_article", "substantial", "retail_side", "edition", "team_merch", "category", "passing_scope", "framing"):
            assert RULING_PHRASES[key] in rule, key

    def test_the_retail_only_definition_names_repairability_as_brand_praise(self, v1_15_0):
        """cf7846a7's only product content is durability and repairability praise (#282); the
        definition itself, not only the sale bullet, must say so."""
        definition = _section(v1_15_0.system_prompt, "- **`retail_only`** — for this brand", "\n")
        assert RULING_PHRASES["repairable"] in definition
        assert "a line of sizes or capacity," in definition

    def test_the_check_line_exempts_stock_features(self, v1_15_0):
        line = _section(v1_15_0.system_prompt, "- Check your reasoning against the type: if your reasoning says the article describes how", "\n")
        assert "Stock features any similar item has, and praise of the brand in general, do not count." in line

    def test_results_depth_is_stated_where_it_would_lose(self, v1_15_0):
        """Ruling 1 sits in the financial definition and key test, and qualifies the filing-notice
        line that sends a summary of reported figures to mention_only."""
        prompt = v1_15_0.system_prompt
        financial = _section(prompt, "**`financial`", "**Key test")
        for key in ("results_depth", "guidance_alone", "preview_teaser", "price_trigger"):
            assert RULING_PHRASES[key] in financial, key
        assert RULING_PHRASES["drop_explained"] in prompt
        assert RULING_PHRASES["exec_quote"] in _section(prompt, "**Key test for financial articles:**", "\n")
        assert "A reported results story that breaks the results down and gives the company's reasons is analysis;" in _section(
            prompt, "**Key test for financial articles:**", "\n"
        )
        assert "only restates reported figures (a reported results story that breaks the brand's results down" in _section(
            prompt, "**Filing and data-feed notices**", "**Pure stock"
        )

    def test_sponsor_events_are_kept_out_of_business(self, v1_15_0):
        """Ruling 3 narrows D046 R2 at the mention_only paragraph, in tangential mentions, and in
        the business definition's sponsorships."""
        prompt = v1_15_0.system_prompt
        mention_only = _section(prompt, "**`mention_only`", "1. **Template")
        assert RULING_PHRASES["sponsor_event"] in mention_only
        assert RULING_PHRASES["sponsor_exception"] in mention_only
        assert RULING_PHRASES["sponsor_bullet"] in _section(prompt, "2. **Tangential mentions", "3. **Brand")
        assert RULING_PHRASES["passing_bullet"] in _section(prompt, "2. **Tangential mentions", "3. **Brand")
        business = _section(prompt, "**`business`", "\n")
        assert "a story about its own sponsorship (not an event merely named after its sponsor)" in business
        assert " sponsorships, athlete signings" not in business


class TestCaseFile:
    def test_owner_rulings_pinned(self, specs):
        got = {
            k: (s.expected.brand, s.expected.is_sportswear_brand, s.expected.categories)
            for k, s in specs.items()
        }
        assert got == EXPECTED

    def test_every_case_is_an_owner_ruling_on_the_same_side(self, specs):
        assert all(s.owner_ruled is True for s in specs.values())
        for article_id, spec in specs.items():
            want = "false_positive" if not spec.expected.is_sportswear_brand else (
                "labeled" if spec.expected.categories else "skipped"
            )
            assert HUMAN_RULINGS.get(article_id) == want, article_id

    def test_every_case_repeats_five_times(self, cases):
        """D049's bar counts four of five answered replies per case, in one paid stage."""
        assert cases and all(c["repeats"] == 5 for c in cases)

    def test_the_case_files_merge(self):
        """A case repeated from another file copies its expectation exactly; an unequal one is
        refused at load (`merge_case_specs`)."""
        merged = compare_prompts.read_case_files(ALL_CASE_FILES)
        assert compare_prompts.case_ruling_disagreements(merged, HUMAN_RULINGS) == []
        for article_id in EXPECTED:
            assert merged[article_id].repeats == 5, article_id

    def test_repeated_cases_copy_their_source_expectation(self, specs):
        others = {}
        for path in ALL_CASE_FILES:
            if path != CASE_FILE:
                for k, s in compare_prompts.parse_case_file(json.loads(path.read_text())).items():
                    others.setdefault(k, s)
        shared = {k for k in specs if k in others}
        assert {k[:8] for k in shared} == {"3bb19314", "6c12f566", "4068c564", "94a563b7", "aa37cad0"}
        assert all(specs[k].expected.categories == () for k in shared if specs[k].expected.is_sportswear_brand)
        for k in shared:
            assert specs[k].expected == others[k].expected, k

    def test_corrections_guards_and_read_rows(self):
        """Over the specs the run scores, merged from every case file (strata are joined)."""
        merged = compare_prompts.read_case_files(ALL_CASE_FILES)
        specs = {k: merged[k] for k in EXPECTED}
        families = {f.name: f for f in RULING_FAMILIES}
        corrections, guards = families["D049 corrections"], families["D049 guards"]
        assert corrections.falsifier_pair == ("v1.14.0", "v1.15.0") and guards.falsifier_pair is None
        assert corrections.min_passed_replies == guards.min_passed_replies == 4
        in_family = set(corrections.strata) | set(guards.strata)
        by_stratum: dict[str, set[str]] = {}
        read = set()
        for article_id, spec in specs.items():
            ours = spec.strata & in_family
            assert len(ours) <= 1, article_id
            if not ours:
                read.add(article_id[:8])
                assert not spec.strata & {s for f in RULING_FAMILIES for s in f.strata}, article_id
            for stratum in ours:
                by_stratum.setdefault(stratum, set()).add(article_id[:8])
        assert {k: v for k, v in by_stratum.items() if k in corrections.strata} == CORRECTIONS
        assert {k: v for k, v in by_stratum.items() if k in guards.strata} == GUARDS
        assert read == READ_ONLY

    def test_cf7846a7_is_a_correction(self, specs):
        """v1.14.0 typed it product; the owner re-ruled it retail_only on #282. It is the barred
        case on the retail_only side of the new criterion."""
        [spec] = [s for k, s in specs.items() if k.startswith("cf7846a7")]
        assert "v115_correction_sale" in spec.strata and spec.expected.is_sportswear_brand is False

    def test_no_titled_case_is_a_prompt_example_of_the_candidate(self, v1_15_0):
        """Across every case file with a title (D040 §2)."""
        quotes = prompt_examples(v1_15_0.system_prompt + v1_15_0.user_prompt)
        assert quotes
        hits = {}
        for path in ALL_CASE_FILES:
            for c in json.loads(path.read_text())["cases"]:
                if c.get("title"):
                    hits[c["article_id"]] = matching_prompt_example(c["title"], quotes)
        assert hits and {k: v for k, v in hits.items() if v} == {}
