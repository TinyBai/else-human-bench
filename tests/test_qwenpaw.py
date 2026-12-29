"""QwenPaw workspace chats: fictional fixtures for the QwenPaw adapter."""
import json
import os
import sqlite3
import tempfile
import time
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from parsers import qwenpaw
from pipeline.inputs import prepare_sources


def _chat(session_id, storage_id, *, source="chat", user_id="default", channel="console"):
    return {
        "session_id": session_id,
        "storage_id": storage_id,
        "user_id": user_id,
        "channel": channel,
        "source": source,
        "created_at": "2026-09-12T00:00:00Z",
    }


def _write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


class QwenPawAdapter(unittest.TestCase):
    def setUp(self):
        self._temp = tempfile.TemporaryDirectory()
        self.addCleanup(self._temp.cleanup)
        self.home = Path(self._temp.name)
        self.workspace = self.home / ".qwenpaw" / "workspaces" / "default"

    def _chats(self, chats):
        _write(self.workspace / "chats.json", {"chats": chats})

    def test_state_snapshot_turns_steps_and_usage(self):
        self._chats([_chat("s1", "st1")])
        context = [
            {"name": "user", "role": "user", "id": "u1",
             "created_at": "2026-09-12T08:00:00.000000",
             "metadata": {"qwenpaw_tag": "external_user_query"},
             "content": [{"type": "text", "text": "write the file"}]},
            {"name": "assistant", "role": "assistant", "id": "a1",
             "created_at": "2026-09-12T08:00:05.000000",
             "metadata": {"qwenpaw_turn_usage": {"usage": {
                 "model_name": "mock-model", "prompt_tokens": 1000,
                 "completion_tokens": 50, "cache_read_tokens": 600,
                 "cache_write_tokens": 0}}},
             "usage": {"input_tokens": 1000, "output_tokens": 50,
                       "cache_input_tokens": 600, "cache_creation_input_tokens": 0},
             "content": [
                 {"type": "thinking", "thinking": "internal reasoning"},
                 {"type": "text", "text": "done"},
                 {"type": "tool_call", "id": "call_1", "name": "write_file",
                  "input": json.dumps({"file_path": "/project/note.md", "content": "hi"})},
             ]},
            {"name": "assistant", "role": "assistant", "id": "s1",
             "created_at": "2026-09-12T08:00:06.000000",
             "content": [{"type": "tool_result", "id": "call_1", "name": "write_file",
                          "output": [{"type": "text", "text": "ok"}]}]},
        ]
        _write(self.workspace / "sessions" / "console" / "default_s1.json",
               {"agent": {"state": {"context": context}}})
        audit = {}
        sessions = list(qwenpaw.parse(self.home, audit))
        self.assertEqual(len(sessions), 1)
        session = sessions[0]
        self.assertEqual((session["client"], session["session_id"]), ("qwenpaw", "s1"))
        self.assertEqual(session["workspace_path"], str(self.workspace))
        turn, = session["turns"]
        self.assertEqual(turn["user_text"], "write the file")
        self.assertEqual(turn["timestamp"], datetime(2026, 9, 12, 8).astimezone(
            timezone.utc).isoformat(timespec="microseconds"))
        self.assertIn("done", turn["assistant_text"])
        self.assertNotIn("internal reasoning", turn["assistant_text"])
        self.assertEqual(len(turn["steps"]), 1)
        step = turn["steps"][0]
        self.assertEqual(step["tool_name"], "write_file")
        self.assertTrue(step["is_write"])
        self.assertEqual(step["write_paths"], ["/project/note.md"])
        self.assertEqual(step["outcome"], "success")
        self.assertEqual(turn["usage"]["input_tokens"], 400)
        self.assertEqual(turn["usage"]["cache_read_tokens"], 600)
        self.assertEqual(turn["usage"]["output_tokens"], 50)
        self.assertEqual(turn["model_name"], "mock-model")
        self.assertEqual(turn["native_turn_id"], "u1")
        self.assertEqual(turn["tool_history_status"], "partial")

    def test_memory_snapshot_legacy_format(self):
        self._chats([_chat("s2", "st2")])
        content = [
            [{"id": "u1", "name": "user", "role": "user",
              "content": [{"type": "text", "text": "hello"}],
              "metadata": {}, "timestamp": "2026-09-12 08:00:00.000"}, []],
            [{"id": "a1", "name": "assistant", "role": "assistant",
              "content": [{"type": "text", "text": "hi"},
                          {"type": "tool_use", "id": "call_1", "name": "execute_shell_command",
                           "input": {"command": "ls /project"}}],
              "metadata": {}, "timestamp": "2026-09-12 08:00:05.000"}, []],
            [{"id": "s1", "name": "system", "role": "system",
              "content": [{"type": "tool_result", "id": "call_1",
                           "name": "execute_shell_command",
                           "output": [{"type": "text", "text": "ok"}]}],
              "metadata": {}, "timestamp": "2026-09-12 08:00:06.000"}, []],
        ]
        _write(self.workspace / "sessions" / "console" / "default_s2.json",
               {"agent": {"memory": {"content": content}}})
        sessions = list(qwenpaw.parse(self.home, {}))
        self.assertEqual(len(sessions), 1)
        turn, = sessions[0]["turns"]
        self.assertEqual(turn["user_text"], "hello")
        self.assertEqual(turn["timestamp"], datetime(2026, 9, 12, 8).astimezone(
            timezone.utc).isoformat(timespec="microseconds"))
        self.assertEqual(turn["assistant_text"], "hi")
        self.assertEqual(len(turn["steps"]), 1)
        self.assertEqual(turn["steps"][0]["tool_name"], "execute_shell_command")
        self.assertEqual(turn["steps"][0]["outcome"], "success")

    def _transcript_db(self, storage_id, session_id, *, user_id="default", channel="console"):
        path = self.workspace / "transcripts" / (storage_id + ".db")
        path.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(path)
        db.executescript("""
            CREATE TABLE transcript_sessions (session_id TEXT PRIMARY KEY, storage_id TEXT,
                                              user_id TEXT, channel TEXT);
            CREATE TABLE transcript_turns (session_id TEXT, turn_seq INTEGER, turn_id TEXT,
                                           status TEXT, created_at TEXT, finished_at TEXT);
            CREATE TABLE transcript_messages (session_id TEXT, turn_id TEXT, message_id TEXT,
                                              ordinal INTEGER, role TEXT, envelope_json TEXT,
                                              client_message_id TEXT, superseded_at TEXT,
                                              created_at TEXT, finished_at TEXT);
            CREATE TABLE transcript_blocks (session_id TEXT, message_id TEXT, block_id TEXT,
                                            ordinal INTEGER, kind TEXT, content_hash TEXT,
                                            payload_json TEXT, byte_length INTEGER,
                                            version INTEGER);
            CREATE TABLE projection_turn_usage (session_id TEXT, turn_id TEXT,
                                                usage_json TEXT, event_seq INTEGER);
        """)
        db.execute("INSERT INTO transcript_sessions VALUES (?, ?, ?, ?)",
                   (session_id, storage_id, user_id, channel))
        return db, path

    @staticmethod
    def _message(db, session_id, turn_id, message_id, ordinal, role, envelope):
        db.execute("INSERT INTO transcript_messages VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                   (session_id, turn_id, message_id, ordinal, role,
                    json.dumps(envelope, ensure_ascii=False), None, None,
                    "2026-09-12T10:00:00+08:00", None))

    @staticmethod
    def _block(db, session_id, message_id, block_id, ordinal, kind, payload):
        db.execute("INSERT INTO transcript_blocks VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                   (session_id, message_id, block_id, ordinal, kind, "hash", payload, 1, 1))

    @unittest.skipUnless(hasattr(time, "tzset"), "changing the process timezone requires tzset")
    def test_naive_dates_follow_local_dst_and_explicit_offsets_are_preserved(self):
        try:
            with patch.dict(os.environ, TZ="America/New_York"):
                time.tzset()
                self.assertEqual(qwenpaw._iso("2026-01-12T08:00:00"), "2026-01-12T13:00:00.000000+00:00")
                self.assertEqual(qwenpaw._iso("2026-07-12T08:00:00"), "2026-07-12T12:00:00.000000+00:00")
                self.assertEqual(qwenpaw._iso("2026-07-12T08:00:00+08:00"), "2026-07-12T00:00:00.000000+00:00")
                self.assertEqual(qwenpaw._iso("2026-07-12T08:00:00Z"), "2026-07-12T08:00:00.000000+00:00")
        finally:
            time.tzset()

    def _retry_db(self):
        self._chats([_chat("s", "retry")])
        db, _ = self._transcript_db("retry", "s")
        self.addCleanup(db.close)
        db.execute("ALTER TABLE transcript_turns ADD COLUMN replaces_turn_id TEXT")
        return db

    def _run(self, db, seq, turn, lines, *, replaces=None, status="completed", retire_from=0):
        stamp = f"2026-09-12T10:{seq:02}:00+00:00"
        db.execute("INSERT INTO transcript_turns VALUES ('s', ?, ?, ?, ?, ?, ?)",
                   (seq, turn, status, stamp, stamp, replaces))
        if replaces and status == "completed":
            db.execute("UPDATE transcript_messages SET superseded_at=? "
                       "WHERE turn_id=? AND ordinal>=? AND superseded_at IS NULL", (stamp, replaces, retire_from))
        for i, (role, text) in enumerate(lines):
            mid = f"m{seq}-{i}"
            self._message(db, "s", turn, mid, i, role, {"type": "message", "metadata": {"timestamp": stamp}})
            self._block(db, "s", mid, "b" + mid, 0, "text", json.dumps({"text": text}))
        db.execute("INSERT INTO projection_turn_usage VALUES ('s', ?, ?, ?)",
                   (turn, json.dumps({"prompt_tokens": 9, "completion_tokens": 1}), seq))
        db.commit()

    def test_regeneration_replaces_only_the_suffix_and_keeps_manual_resends(self):
        db = self._retry_db()
        self._run(db, 1, "original", [("user", "first"), ("assistant", "prefix"),
                                      ("user", "again"), ("assistant", "retired")])
        self._run(db, 2, "regenerate:two", [("user", "again"), ("assistant", "second")],
                  replaces="original", retire_from=2)
        self._run(db, 3, "regenerate:three", [("user", "again"), ("assistant", "third")],
                  replaces="regenerate:two")
        self._run(db, 4, "manual", [("user", "again"), ("assistant", "fourth")])
        session, = qwenpaw.parse(self.home, {})
        turns = session["turns"]
        self.assertEqual([(t["user_text"], t["assistant_text"]) for t in turns],
                         [("first", "prefix"), ("again", "third"), ("again", "fourth")])
        self.assertEqual(turns[1]["timestamp"], "2026-09-12T10:01:00.000000+00:00")
        self.assertEqual([c["kind"] for c in session["control_events"]], ["regenerate"] * 2)
        self.assertEqual(session["unallocated_usage"]["total_tokens"], 10)
        self.assertEqual(sum(t["usage"]["total_tokens"] for t in turns), 30)

    def test_successful_regeneration_is_one_input_even_across_midnight(self):
        db = self._retry_db()
        self._run(db, 1, "first", [("user", "question"), ("assistant", "previous")])
        db.execute("UPDATE transcript_messages SET envelope_json=? WHERE message_id='m1-0'",
                   (json.dumps({"type": "message", "metadata": {"timestamp": "2026-09-11T23:59:59Z"}}),))
        self._run(db, 2, "regenerate:next", [("user", "question"), ("assistant", "current")],
                  replaces="first")
        session, = qwenpaw.parse(self.home, {})
        turn, = session["turns"]
        self.assertEqual(turn["timestamp"], "2026-09-11T23:59:59.000000+00:00")
        self.assertEqual(turn["assistant_text"], "current")
        self.assertEqual(session["unallocated_usage"]["total_tokens"], 10)

    def test_index_cannot_select_a_database_outside_transcripts(self):
        outside = self.home / "other"
        self._chats([_chat("s", str(outside))])
        db, _ = self._transcript_db(str(outside), "s")
        db.close()
        audit = {}
        self.assertFalse(list(qwenpaw.parse(self.home, audit)))
        self.assertEqual(audit["claimed_paths"], [])

    def test_unsuccessful_retries_keep_original_and_do_not_add_an_input(self):
        db = self._retry_db()
        self._run(db, 1, "original", [("user", "question"), ("assistant", "original answer")])
        for i, status in enumerate(("failed", "cancelled", "running"), 2):
            self._run(db, i, f"regenerate:{i}", [("user", "question"), ("assistant", "orphan")],
                      replaces="original", status=status)
        self._run(db, 5, "regenerate:unresolved", [("user", "question"), ("assistant", "orphan"),
                                                  ("user", "steer"), ("assistant", "ok")])
        session, = qwenpaw.parse(self.home, {})
        self.assertEqual([(t["user_text"], t["assistant_text"]) for t in session["turns"]],
                         [("question", "original answer"), ("steer", "ok")])
        self.assertEqual(session["unallocated_usage"]["total_tokens"], 30)

    def test_transcript_database_blocks_usage_and_steering(self):
        session_id = "s3"
        db, path = self._transcript_db("st3", session_id)
        db.execute("INSERT INTO transcript_turns VALUES (?, ?, ?, ?, ?, ?)",
                   (session_id, 1, "legacy:1", "completed",
                    "2026-09-12T10:00:00.000000+08:00", "2026-09-12T10:00:09.000000+08:00"))
        self._message(db, session_id, "legacy:1", "u1", 0, "user",
                      {"type": "message", "role": "user", "id": "u1",
                       "metadata": {"qwenpaw_tag": "external_user_query"}})
        self._block(db, session_id, "u1", "b1", 0, "text",
                    json.dumps({"text": "edit"}, ensure_ascii=False))
        self._block(db, session_id, "u1", "b2", 1, "text",
                    json.dumps({"text": "<system-reminder>hidden</system-reminder>"}, ensure_ascii=False))
        self._message(db, session_id, "legacy:1", "r1", 1, "assistant",
                      {"type": "reasoning", "role": "assistant", "id": "r1"})
        self._block(db, session_id, "r1", "b3", 0, "text", json.dumps({"text": "thinking"}))
        self._message(db, session_id, "legacy:1", "c1", 2, "assistant",
                      {"type": "plugin_call", "role": "assistant", "id": "c1"})
        self._block(db, session_id, "c1", "b4", 0, "data", json.dumps({"data": {
            "call_id": "call_1", "name": "read_file",
            "arguments": json.dumps({"file_path": "/project/note.md"})}}))
        self._message(db, session_id, "legacy:1", "o1", 3, "assistant",
                      {"type": "plugin_call_output", "role": "assistant", "id": "o1"})
        self._block(db, session_id, "o1", "b5", 0, "data", json.dumps({"data": {
            "call_id": "call_1", "name": "read_file", "output": "ok"}}))
        self._message(db, session_id, "legacy:1", "a1", 4, "assistant",
                      {"type": "message", "role": "assistant", "id": "a1"})
        self._block(db, session_id, "a1", "b6", 0, "text", json.dumps({"text": "done"}))
        db.execute("INSERT INTO projection_turn_usage VALUES (?, ?, ?, ?)",
                   (session_id, "legacy:1", json.dumps({"usage": {
                       "prompt_tokens": 1000, "completion_tokens": 50,
                       "cache_read_tokens": 600, "model_name": "mock-model"}}), 1))
        # A second user message inside the same native turn is a steering input.
        self._message(db, session_id, "legacy:1", "u2", 5, "user",
                      {"type": "message", "role": "user", "id": "u2",
                       "metadata": {"qwenpaw_tag": "external_user_query"}})
        self._block(db, session_id, "u2", "b7", 0, "text", json.dumps({"text": "next"}))
        db.commit()
        db.close()
        self._chats([_chat(session_id, "st3")])

        sessions = list(qwenpaw.parse(self.home, {}))
        self.assertEqual(len(sessions), 1)
        session = sessions[0]
        self.assertEqual(session["client"], "qwenpaw")
        self.assertEqual(len(session["turns"]), 2)
        turn = session["turns"][0]
        self.assertEqual(turn["user_text"], "edit")
        self.assertEqual(turn["assistant_text"], "done")
        self.assertEqual(len(turn["steps"]), 1)
        step = turn["steps"][0]
        self.assertEqual(step["tool_name"], "read_file")
        self.assertEqual(step["outcome"], "success")
        self.assertEqual(turn["usage"]["input_tokens"], 400)
        self.assertEqual(turn["usage"]["cache_read_tokens"], 600)
        self.assertEqual(turn["model_name"], "mock-model")
        self.assertEqual(turn["native_turn_id"], "legacy:1")
        self.assertEqual(turn["tool_history_status"], "complete")
        self.assertEqual(session["turns"][1]["user_text"], "next")
        self.assertTrue(path.exists())

    def test_non_human_chats_and_synthetic_users_are_skipped(self):
        self._chats([
            _chat("sub-1", "st4", source="subagent"),
            _chat("sub-2", "st5"),
            _chat("a2:to:default:1:2", "st6"),
            _chat("main", "st7"),
            _chat("cron_job", "st8"),
        ])
        audit = {}
        self.assertEqual(list(qwenpaw.parse(self.home, audit)), [])
        self.assertEqual(audit.get("non_human_chats"), 5)

        self._chats([_chat("s4", "st9")])
        context = [
            {"name": "user", "role": "user", "id": "u1",
             "created_at": "2026-09-12T08:00:00.000000",
             "metadata": {"qwenpaw_tag": "scroll_memory"},
             "content": [{"type": "text", "text": "injected scroll memory"}]},
            {"name": "user", "role": "user", "id": "u2",
             "created_at": "2026-09-12T08:00:05.000000",
             "metadata": {"qwenpaw_tag": "external_user_query"},
             "content": [{"type": "text", "text": "question"}]},
        ]
        _write(self.workspace / "sessions" / "console" / "default_s4.json",
               {"agent": {"state": {"context": context}}})
        sessions = list(qwenpaw.parse(self.home, {}))
        self.assertEqual(len(sessions), 1)
        self.assertEqual([t["user_text"] for t in sessions[0]["turns"]], ["question"])

    def test_other_people_channels_are_unverified_in_both_storage_formats(self):
        """A feishu chat in the same workspace must not count as local input.

        Only the Console channel is confined to this machine's user; other
        channels can carry other people's messages, so they are counted as
        unverified records and their content is not admitted.
        """
        self._chats([
            _chat("s11", "st11"),
            _chat("s12", "st12"),
            _chat("s13", "st13", channel="feishu", user_id="other_user"),
            _chat("s14", "st14", channel="feishu", user_id="other_user"),
        ])
        for storage_id, session_id, channel, user_id, text in (
            ("st11", "s11", "console", "default", "console text"),
            ("st13", "s13", "feishu", "other_user", "feishu text"),
        ):
            db, _ = self._transcript_db(storage_id, session_id, user_id=user_id, channel=channel)
            db.execute("INSERT INTO transcript_turns VALUES (?, ?, ?, ?, ?, ?)",
                       (session_id, 1, "legacy:1", "completed",
                        "2026-09-13T10:00:00+08:00", "2026-09-13T10:00:09+08:00"))
            self._message(db, session_id, "legacy:1", "u1", 0, "user",
                          {"type": "message", "role": "user", "id": "u1",
                           "metadata": {"qwenpaw_tag": "external_user_query"}})
            self._block(db, session_id, "u1", "b1", 0, "text",
                        json.dumps({"text": text}, ensure_ascii=False))
            db.commit()
            db.close()
        for session_id, channel, user_id, text in (
            ("s12", "console", "default", "console snapshot"),
            ("s14", "feishu", "other_user", "feishu snapshot"),
        ):
            context = [{"name": "user", "role": "user", "id": "u1",
                        "created_at": "2026-09-13T10:00:00.000000",
                        "metadata": {"qwenpaw_tag": "external_user_query"},
                        "content": [{"type": "text", "text": text}]}]
            _write(self.workspace / "sessions" / channel / (user_id + "_" + session_id + ".json"),
                   {"agent": {"state": {"context": context}}})

        audit = {}
        sessions = list(qwenpaw.parse(self.home, audit))
        self.assertEqual(len(sessions), 4)
        by_id = {s["session_id"]: s for s in sessions}
        for session_id in ("s11", "s12"):
            self.assertNotIn("ownership_status", by_id[session_id])
        for session_id in ("s13", "s14"):
            self.assertEqual(by_id[session_id]["ownership_status"], "unverified")
            self.assertEqual(by_id[session_id]["ownership_reason"],
                             qwenpaw._REMOTE_CHANNEL_REASON)
        self.assertEqual(audit.get("unverified_owner_chats"), 2)

        dated, undated, unattributed = prepare_sources(sessions, self.home)
        self.assertEqual(sorted(s["session_id"] for s in dated), ["s11", "s12"])
        self.assertEqual(sorted(s["session_id"] for s in unattributed), ["s13", "s14"])
        self.assertFalse(undated)
        self.assertEqual([t["user_text"] for s in dated for t in s["turns"]],
                         ["console text", "console snapshot"])
        self.assertEqual(sum(len(s["turns"]) for s in unattributed), 2)

    def test_cron_chats_and_visual_history_are_not_human_input(self):
        """Scheduled runs and model-written history collapse are not requests."""
        self._chats([
            _chat("cron:target:job:daily", "st21", source="cron"),
            _chat("cron:old-job", "st22"),
            _chat("s20", "st23"),
            _chat("s21", "st24"),
        ])
        db, _ = self._transcript_db("st21", "cron:target:job:daily",
                                    user_id="cron", channel="console")
        db.execute("INSERT INTO transcript_turns VALUES (?, ?, ?, ?, ?, ?)",
                   ("cron:target:job:daily", 1, "legacy:1", "completed",
                    "2026-09-14T10:00:00+08:00", "2026-09-14T10:00:09+08:00"))
        self._message(db, "cron:target:job:daily", "legacy:1", "u1", 0, "user",
                      {"type": "message", "role": "user", "id": "u1", "metadata": {}})
        self._block(db, "cron:target:job:daily", "u1", "b1", 0, "text",
                    json.dumps({"text": "cron prompt"}, ensure_ascii=False))
        db.commit()
        db.close()
        _write(self.workspace / "sessions" / "console" / "default_cron--old-job.json",
               {"agent": {"state": {"context": [
                   {"name": "user", "role": "user", "id": "u1",
                    "created_at": "2026-09-14T10:00:00.000000",
                    "metadata": {},
                    "content": [{"type": "text", "text": "cron snapshot prompt"}]}]}}})

        db, _ = self._transcript_db("st23", "s20")
        db.execute("INSERT INTO transcript_turns VALUES (?, ?, ?, ?, ?, ?)",
                   ("s20", 1, "legacy:1", "completed",
                    "2026-09-14T10:00:00+08:00", "2026-09-14T10:00:09+08:00"))
        self._message(db, "s20", "legacy:1", "u1", 0, "user",
                      {"type": "message", "role": "user", "id": "u1",
                       "metadata": {"qwenpaw_tag": "external_user_query"}})
        self._block(db, "s20", "u1", "b1", 0, "text",
                    json.dumps({"text": "question"}, ensure_ascii=False))
        self._message(db, "s20", "legacy:1", "u2", 1, "user",
                      {"type": "message", "role": "user", "id": "u2",
                       "name": "visual_history", "metadata": {}})
        self._block(db, "s20", "u2", "b2", 0, "text",
                    json.dumps({"text": "[pages 1-3 of prior history]"}, ensure_ascii=False))
        self._message(db, "s20", "legacy:1", "a1", 2, "assistant",
                      {"type": "message", "role": "assistant", "id": "a1", "metadata": {}})
        self._block(db, "s20", "a1", "b3", 0, "text",
                    json.dumps({"text": "answer"}, ensure_ascii=False))
        db.commit()
        db.close()
        _write(self.workspace / "sessions" / "console" / "default_s21.json",
               {"agent": {"state": {"context": [
                   {"name": "visual_history", "role": "user", "id": "v1",
                    "created_at": "2026-09-14T09:59:55.000000",
                    "metadata": {},
                    "content": [{"type": "text", "text": "[pages 1-3 of prior history]"}]},
                   {"name": "user", "role": "user", "id": "u1",
                    "created_at": "2026-09-14T10:00:00.000000",
                    "metadata": {"qwenpaw_tag": "external_user_query"},
                    "content": [{"type": "text", "text": "snapshot question"}]}]}}})

        audit = {}
        sessions = list(qwenpaw.parse(self.home, audit))
        self.assertEqual(sorted(s["session_id"] for s in sessions), ["s20", "s21"])
        self.assertEqual(audit.get("non_human_chats"), 2)
        self.assertEqual(audit.get("skipped_synthetic_user_messages"), 2)
        by_id = {s["session_id"]: s for s in sessions}
        self.assertEqual([t["user_text"] for t in by_id["s20"]["turns"]], ["question"])
        self.assertEqual([t["user_text"] for t in by_id["s21"]["turns"]], ["snapshot question"])

    def test_unrecognized_json_is_not_treated_as_a_conversation(self):
        self._chats([_chat("s6", "st6")])
        _write(self.workspace / "sessions" / "console" / "default_s6.json",
               {"agent": {"state": {"context": []}}})
        self.assertEqual(list(qwenpaw.parse(self.home, {})), [])


if __name__ == "__main__":
    unittest.main()
