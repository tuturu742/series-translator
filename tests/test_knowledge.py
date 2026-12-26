import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import URLError

from seriesdub import knowledge as k


class KnowledgeTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.series = Path(temp.name)
        self.kb = self.series / "kb"
        self.sources = self.kb / "wiki/sources/en"
        self.sources.mkdir(parents=True)
        self.episode = self.series / "episodes/S01E01"
        self.work = self.episode / "work"
        self.work.mkdir(parents=True)
        self.config = dict(source_lang="en", target_langs=["sv"], wiki={})
        self.args = (self.series, None, self.episode, self.config)

    def test_index_and_guard(self):
        (self.sources / "notes.md").write_text(
            "# Dr Vance\nmax_season: 2\nSecret identity. [[sv:Doktor Vance]]"
        )
        (self.sources / "a.xml").write_text(
            '<mediawiki xmlns="urn:wiki"><page><title>Carrier</title><revision>'
            "<text>Large boat</text></revision></page></mediawiki>"
        )
        (self.sources / "b.html").write_text("<p>Alice</p><script>hidden</script>")
        self.assertEqual(k.wiki_index(*self.args)["chunks"], 3)
        context, future = k._context(self.kb, self.config, "Dr Vance", "sv", 1)
        self.assertTrue(future)
        self.assertEqual(context["glossary"][0]["translations"]["sv"], "Doktor Vance")
        self.config["wiki"]["spoiler_guard"] = "strict_season"
        context, future = k._context(self.kb, self.config, "Dr Vance", "sv", 1)
        self.assertFalse(future)
        self.assertEqual(context["snippets"], [])
        self.assertEqual(context["glossary"], [])
        (self.sources / "notes.md").unlink()
        self.assertEqual(k.wiki_index(*self.args)["chunks"], 2)

    def test_locked_term(self):
        term = dict(source_term="Vance", translations={"sv": "Vance"}, locked=True)
        k._save(self.kb / "glossary.json", {"terms": [term]})
        (self.sources / "Vance.md").write_text("[[sv:Vans]]")
        self.assertEqual(k.wiki_index(*self.args)["conflicts"], 1)
        self.assertEqual(k.wiki_index(*self.args)["conflicts"], 0)
        self.assertEqual(k._load(self.kb / "glossary.json", {})["terms"], [term])
        self.assertEqual(k._load(self.kb / "pending_terms.json", [])[0]["proposed"], "Vans")

    def test_transcript_becomes_subtitles_when_the_episode_has_none(self):
        line = dict(start=1, end=2.5, speaker="A", text="Hello")
        k._save(self.work / "transcript.json", [line])
        other = dict(type="subtitle", language="sv")
        self.assertEqual(k._transcript_subtitles([other], self.episode, self.config), ["en"])
        written = (self.work / "generated/en.srt").read_text()
        self.assertEqual(written, "1\n00:00:01,000 --> 00:00:02,500\nHello\n\n")
        has = [other, dict(type="subtitle", language="en")]
        self.assertEqual(k._transcript_subtitles(has, self.episode, self.config), [])

    def test_only_missing_languages_are_wanted(self):
        def track(kind, lang, **more):
            return dict(type=kind, language=lang, **more)

        tracks = [
            track("audio", "en"),
            track("audio", "ru"),
            track("subtitle", "ru"),
            track("subtitle", "sv", forced=True),
        ]
        config = dict(target_langs=["ru", "sv"])
        self.assertEqual(k.wanted(tracks, config), ({"sv"}, {"sv"}))
        config["passes"] = {"dub_tts": False}
        self.assertEqual(k.wanted(tracks, config), (set(), {"sv"}))
        config["subtitle_policy"] = {"overwrite_existing": True}
        self.assertEqual(k.wanted(tracks, config), (set(), {"ru", "sv"}))

    def test_replies_are_bounded_and_have_one_string_per_line(self):
        reply = {"choices": [{"message": {"content": '{"draft": ["a", "b"]}'}}]}
        with patch.object(k.urllib.request, "urlopen") as urlopen:
            urlopen.return_value.__enter__.return_value = io.BytesIO(json.dumps(reply).encode())
            lines = [dict(start=0, end=1, text="A"), dict(start=1.5, end=9, text="B")]
            k._chat({}, k._DRAFT, {"lines": lines})
        body = json.loads(urlopen.call_args[0][0].data)
        self.assertLess(body["max_tokens"], 1000)
        draft = body["response_format"]["json_schema"]["schema"]["properties"]["draft"]
        self.assertEqual(draft["required"], ["1", "2"])
        sent = json.loads(body["messages"][1]["content"])["lines"]
        self.assertEqual(sent, {"1": dict(text="A", room=24), "2": dict(text="B", room=144)})

    def test_dashes_the_source_does_not_have_are_removed(self):
        self.assertEqual(k._no_dash("Hej", "— Привет"), "Привет")
        self.assertEqual(k._no_dash("- Hej", "- Привет"), "- Привет")

    @patch.object(k, "_chat")
    def test_junk_in_place_of_a_line_is_asked_again(self, chat):
        payload = {"lines": [dict(text="Hello"), dict(text="...")]}
        chat.side_effect = [{"draft": {"1": "],", "2": "..."}}, {"draft": {"1": "Hej", "2": "..."}}]
        self.assertEqual(k._validated_chat({}, k._DRAFT, payload), {"draft": ["Hej", "..."]})

    @patch.object(k, "_chat")
    def test_translation(self, chat):
        chat.side_effect = [
            {"draft": ["Hej!"]},
            {
                "subtitles": ["Hej, Tim"],
                "speech": ["Hallå, Tim"],
                "terms": {"Tim": "Tim", "Fiction": "Fiktion"},
            },
        ]
        k._save(
            self.work / "transcript.json", [dict(start=0.1, end=2, speaker="A", text="Hello Tim")]
        )
        self.assertEqual(k.translate(*self.args)["lines"], 1)
        self.assertEqual(
            (self.work / "generated/sv.srt").read_text(),
            "1\n00:00:00,100 --> 00:00:02,000\nHej, Tim\n\n",
        )
        self.assertEqual(json.loads((self.work / "sv.json").read_text())[0]["text"], "Hallå, Tim")
        self.assertEqual(len(k._load(self.kb / "glossary.json", {})["terms"]), 1)

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg unavailable")
    @patch.object(k, "_chat")
    def test_subtitle_fallback_and_invalid_response(self, chat):
        path = self.series / "intro.en.srt"
        path.write_text("1\n00:00:00,100 --> 00:00:02,000\nHello\n\n")
        k._save(
            self.episode / "manifest.json",
            {
                "tracks": [
                    dict(type="subtitle", language="en", index=0, codec="subrip", path=str(path))
                ]
            },
        )
        lines, _ = k._inputs(self.episode, self.config)
        self.assertEqual(lines[0]["text"], "Hello")
        chat.return_value = {"draft": ["one", "two"]}
        with self.assertRaisesRegex(ValueError, "Expected 1"):
            k.translate(*self.args)
        self.assertFalse((self.work / "generated/sv.srt").exists())

    def test_base_dub_reference(self):
        line = dict(start=0.1, end=2, speaker="A", text="Hello")
        k._save(self.work / "transcript.json", [line])
        k._save(self.work / "base_dubs.json", {"sv": [dict(line, text="Hej")]})
        _, bases = k._inputs(self.episode, self.config)
        self.assertEqual(bases["sv"][0]["text"], "Hej")

    @patch.object(k, "_chat")
    def test_retry_polish_only(self, chat):
        k._save(self.work / "transcript.json", [dict(start=0, end=2, text="Hello")])
        chat.side_effect = [
            {"draft": ["Hej"]},
            {"subtitles": ["Hej"], "speech": []},
            {"subtitles": ["Hej"], "speech": ["Hallå"]},
        ]
        k.translate(*self.args)
        self.assertEqual(chat.call_count, 3)
        self.assertEqual(chat.call_args.args[2]["draft"], ["Hej"])

    @patch.object(k, "_chat")
    def test_resume_split_batch_and_invalidate_changed_input(self, chat):
        rows = [dict(start=i, end=i + 1, text=t) for i, t in enumerate(("Hello Ada", "Bye"))]
        k._save(self.work / "transcript.json", rows)
        chat.side_effect = [
            {"draft": []},
            {"draft": []},
            {"draft": ["Hej Ada"]},
            {"subtitles": ["Hej Ada"], "speech": ["Hej Ada"], "terms": {"Ada": "Ada"}},
            URLError("server unavailable"),
        ]
        with self.assertRaises(URLError):
            k.translate(*self.args)
        self.assertFalse((self.work / "sv.json").exists())
        self.assertEqual(chat.call_count, 5)
        chat.reset_mock()
        chat.side_effect = [
            {"draft": ["Adjö"]},
            {"subtitles": ["Adjö"], "speech": ["Adjö"]},
        ]
        k.translate(*self.args)
        self.assertEqual(chat.call_count, 2)
        self.assertEqual(chat.call_args.args[2]["lines"], rows[1:])
        self.assertEqual(
            [r["text"] for r in k._load(self.work / "sv.json", [])], ["Hej Ada", "Adjö"]
        )
        self.assertEqual(k._load(self.kb / "glossary.json", {})["terms"][0]["source_term"], "Ada")
        rows[0]["text"] = "Thanks"
        k._save(self.work / "transcript.json", rows)
        chat.side_effect = [
            {"draft": ["Tack", "Adjö"]},
            {"subtitles": ["Tack", "Adjö"], "speech": ["Tack", "Adjö"]},
        ]
        k.translate(*self.args)
        self.assertEqual(k._load(self.work / "sv.json", [])[0]["text"], "Tack")

    @patch.object(k, "_chat")
    def test_resume_complete_batches(self, chat):
        rows = [dict(start=i, end=i + 1, text=str(i)) for i in range(2)]
        k._save(self.work / "transcript.json", rows)
        self.config["llm"] = {"batch_size": 1}
        chat.side_effect = [
            {"draft": ["Noll"]},
            {"subtitles": ["Noll"], "speech": ["Noll"]},
            {"draft": []},
            {"draft": []},
        ]
        with self.assertRaisesRegex(ValueError, "Expected 1"):
            k.translate(*self.args)
        chat.side_effect = [{"draft": ["Ett"]}, {"subtitles": ["Ett"], "speech": ["Ett"]}]
        k.translate(*self.args)
        self.assertEqual(chat.call_args.args[2]["lines"], rows[1:])
        self.assertIn(
            "2\n00:00:01,000 --> 00:00:02,000\nEtt", (self.work / "generated/sv.srt").read_text()
        )

    @patch.object(k, "_chat")
    def test_recursive_split_preserves_odd_batch_order(self, chat):
        rows = [dict(start=i, end=i + 1, text=str(i), speaker=f"S{i}") for i in range(5)]
        k._save(self.work / "transcript.json", rows)

        def single_only(settings, instruction, payload):
            if len(payload["lines"]) > 1:
                return {"draft": []}
            text = payload["lines"][0]["text"]
            if "draft" in payload:
                return {"subtitles": [text], "speech": [text]}
            return {"draft": [text]}

        chat.side_effect = single_only
        k.translate(*self.args)
        self.assertEqual(k._load(self.work / "sv.json", []), rows)
        chat.reset_mock()
        k.translate(*self.args)
        chat.assert_not_called()
