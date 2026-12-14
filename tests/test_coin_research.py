"""
/newcoins and /research: what reaches Telegram, and what counts as a report.

Telegram rejects a MarkdownV2 message with any reserved character left
unescaped, and the bot then answers nothing — as /newcoins did over a bare
'|'. And a research reply cut off by max_tokens (thinking counts toward it)
held no report, yet went on as one with every score empty.
"""
import asyncio
import json
import unittest
from types import SimpleNamespace
from unittest import mock

from telegram.error import BadRequest

import coin_researcher as cr
import main

RESERVED = set("_*[]()~`>#+-=|{}.!")
FORMATTING = set("*_")      # the formatters' own bold and italics


def unescaped(text: str) -> list[str]:
    """Reserved characters MarkdownV2 would reject: not escaped, not markup."""
    found, i = [], 0
    while i < len(text):
        if text[i] == "\\":
            i += 2
            continue
        if text[i] in RESERVED - FORMATTING:
            found.append(text[i])
        i += 1
    return found


NASTY = "Layer-2 (zk) rollup. Fees +50%! [beta] #1 = best | more_{x}"


def report(**kw):
    r = {"symbol": "MON", "name": "Monad (L1.5)", "investment_score": 72.5,
         "team_score": 15, "technology_score": 17.5, "market_score": 12,
         "tokenomics_score": 9, "usecase_score": 14, "verdict": "watch",
         "suggested_usd": 12.5, "hold_months": 6, "risks": [NASTY],
         "opportunities": [NASTY], "summary": NASTY, "price_usd": 0.00747,
         "market_cap": 193767060.0, "volume_24h": 44320753.0, "change_7d": -1.34,
         "_db_id": "3"}
    r.update(kw)
    return r


class Formatting(unittest.TestCase):
    def test_scan_summary_escapes_every_value(self):
        text = cr.format_scan_summary([report(), report(market_cap=5e5, summary=None)])
        self.assertEqual(unescaped(text), [])
        self.assertIn("Monad", text)

    def test_empty_scan_escapes_its_full_stop(self):
        self.assertEqual(unescaped(cr.format_scan_summary([])), [])

    def test_deep_report_escapes_every_value(self):
        self.assertEqual(unescaped(cr.format_deep_report(report())), [])


def response(text, stop_reason="end_turn"):
    return SimpleNamespace(stop_reason=stop_reason, model="claude-fable-5",
                           content=[SimpleNamespace(type="thinking", thinking=""),
                                    SimpleNamespace(type="text", text=text)])


DETAIL = {"id": "monad", "symbol": "MON", "name": "Monad", "price_usd": 0.007,
          "market_cap_usd": 1.9e8, "volume_24h_usd": 4.4e7, "change_7d_pct": -1.3}


class ResearchReply(unittest.TestCase):
    def research(self, resp):
        with mock.patch.object(cr.claude_deep, "call_deep_model", return_value=resp) as call:
            return cr.research_coin(dict(DETAIL)), call

    def test_a_reply_cut_off_before_its_report_is_no_report(self):
        r, _ = self.research(response("", stop_reason="max_tokens"))
        self.assertIsNone(r)

    def test_a_reply_without_a_score_is_no_report(self):
        r, _ = self.research(response('{"verdict": "watch"}'))
        self.assertIsNone(r)

    def test_a_full_reply_is_a_report(self):
        r, call = self.research(response(json.dumps(
            {"investment_score": 61, "verdict": "watch", "summary": "ok"})))
        self.assertEqual(r["investment_score"], 61)
        self.assertEqual(r["symbol"], "MON")
        self.assertGreaterEqual(call.call_args.kwargs["max_tokens"], 16000)


class ReplyFallback(unittest.TestCase):
    def test_rejected_markdown_is_sent_as_plain_text(self):
        sent = []

        async def reply_text(text, **kw):
            if kw.get("parse_mode"):
                raise BadRequest("Can't parse entities: character '|' is reserved")
            sent.append(text)

        update = SimpleNamespace(effective_message=SimpleNamespace(reply_text=reply_text))
        asyncio.run(main._reply_md(update, "Score: 72\\.5 | Cap: $1\\.5M"))
        self.assertEqual(sent, ["Score: 72.5 | Cap: $1.5M"])


if __name__ == "__main__":
    unittest.main()
