"""QwenPaw workspace chats: fictional fixtures for the QwenPaw adapter."""
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from parsers import qwenpaw


def _chat(session_id, storage_id, *, source="chat", user_id="default", channel="console"):
    return {
        "session_id": session_id,
        "storage_id": storage_id,
        "user_id": user_id,
        "channel": channel,
        "source": source,
        "created_at": "2026-11-16T06:15:54Z",
    }


def _write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


class QwenPawAdapter(unittest.TestCase):
    def setUp(self):
        self._temp = tempfile.TemporaryDirectory()
        self.home = Path(self._temp.name)
        self.workspace = self.home / ".qwenpaw" / "workspaces" / "default"

    def tearDown(self):
        self._temp.cleanup()

    def _chats(self, chats):
        _write(self.workspace / "chats.json", {"chats": chats})

    def test_state_snapshot_turns_steps_and_usage(self):
        self._chats([_chat("202611160001", "storage-state")])
        context = [
            {"name": "user", "role": "user", "id": "u1",
             "created_at": "2026-11-16T14:15:54.371636",
             "metadata": {"qwenpaw_tag": "external_user_query"},
             "content": [{"type": "text", "text": "请整理这份材料"}]},
            {"name": "2B", "role": "assistant", "id": "a1",
             "created_at": "2026-11-16T14:16:05.000000",
             "metadata": {"qwenpaw_turn_usage": {"usage": {
                 "model_name": "deepseek-flash", "prompt_tokens": 1000,
                 "completion_tokens": 50, "cache_read_tokens": 600,
                 "cache_write_tokens": 0}}},
             "usage": {"input_tokens": 1000, "output_tokens": 50,
                       "cache_input_tokens": 600, "cache_creation_input_tokens": 0},
             "content": [
                 {"type": "thinking", "thinking": "内部推理"},
                 {"type": "text", "text": "好的。"},
                 {"type": "tool_call", "id": "call_1", "name": "write_file",
                  "input": json.dumps({"file_path": "/tmp/note.md", "content": "hi"})},
             ]},
            {"name": "2B", "role": "assistant", "id": "s1",
             "created_at": "2026-11-16T14:16:06.000000",
             "content": [{"type": "tool_result", "id": "call_1", "name": "write_file",
                          "output": [{"type": "text", "text": "done"}]}]},
        ]
        _write(self.workspace / "sessions" / "console" / "default_202611160001.json",
               {"agent": {"state": {"context": context}}})
        audit = {}
        sessions = list(qwenpaw.parse(self.home, audit))
        self.assertEqual(len(sessions), 1)
        session = sessions[0]
        self.assertEqual((session["client"], session["session_id"]), ("qwenpaw", "202611160001"))
        self.assertEqual(session["workspace_path"], str(self.workspace))
        turn, = session["turns"]
        self.assertEqual(turn["user_text"], "请整理这份材料")
        self.assertEqual(turn["timestamp"], "2026-11-16T06:15:54.371636+00:00")
        self.assertIn("好的。", turn["assistant_text"])
        self.assertNotIn("内部推理", turn["assistant_text"])
        self.assertEqual(len(turn["steps"]), 1)
        step = turn["steps"][0]
        self.assertEqual(step["tool_name"], "write_file")
        self.assertTrue(step["is_write"])
        self.assertEqual(step["write_paths"], ["/tmp/note.md"])
        self.assertEqual(step["outcome"], "success")
        self.assertEqual(turn["usage"]["input_tokens"], 400)
        self.assertEqual(turn["usage"]["cache_read_tokens"], 600)
        self.assertEqual(turn["usage"]["output_tokens"], 50)
        self.assertEqual(turn["model_name"], "deepseek-flash")
        self.assertEqual(turn["native_turn_id"], "u1")
        self.assertEqual(turn["tool_history_status"], "partial")

    def test_memory_snapshot_legacy_format(self):
        self._chats([_chat("202604090001", "storage-memory")])
        content = [
            [{"id": "u1", "name": "user", "role": "user",
              "content": [{"type": "text", "text": "你好"}],
              "metadata": {}, "timestamp": "2026-04-09 11:00:00.014"}, []],
            [{"id": "a1", "name": "2B", "role": "assistant",
              "content": [{"type": "text", "text": "在的。"},
                          {"type": "tool_use", "id": "call_1", "name": "execute_shell_command",
                           "input": {"command": "ls /tmp"}}],
              "metadata": {}, "timestamp": "2026-04-09 11:00:05.000"}, []],
            [{"id": "s1", "name": "system", "role": "system",
              "content": [{"type": "tool_result", "id": "call_1",
                           "name": "execute_shell_command",
                           "output": [{"type": "text", "text": "ls ok"}]}],
              "metadata": {}, "timestamp": "2026-04-09 11:00:06.000"}, []],
        ]
        _write(self.workspace / "sessions" / "console" / "default_202604090001.json",
               {"agent": {"memory": {"content": content}}})
        sessions = list(qwenpaw.parse(self.home, {}))
        self.assertEqual(len(sessions), 1)
        turn, = sessions[0]["turns"]
        self.assertEqual(turn["user_text"], "你好")
        self.assertEqual(turn["timestamp"], "2026-04-09T03:00:00.014000+00:00")
        self.assertEqual(turn["assistant_text"], "在的。")
        self.assertEqual(len(turn["steps"]), 1)
        self.assertEqual(turn["steps"][0]["tool_name"], "execute_shell_command")
        self.assertEqual(turn["steps"][0]["outcome"], "success")

    def _transcript_db(self, storage_id, session_id):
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
                   (session_id, storage_id, "default", "console"))
        return db, path

    @staticmethod
    def _message(db, session_id, turn_id, message_id, ordinal, role, envelope):
        db.execute("INSERT INTO transcript_messages VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                   (session_id, turn_id, message_id, ordinal, role,
                    json.dumps(envelope, ensure_ascii=False), None, None,
                    "2026-12-15T10:22:32+08:00", None))

    @staticmethod
    def _block(db, session_id, message_id, block_id, ordinal, kind, payload):
        db.execute("INSERT INTO transcript_blocks VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                   (session_id, message_id, block_id, ordinal, kind, "hash", payload, 1, 1))

    def test_transcript_database_blocks_usage_and_steering(self):
        session_id = "202612150001-s2fezgz"
        db, path = self._transcript_db("storage-tr", session_id)
        db.execute("INSERT INTO transcript_turns VALUES (?, ?, ?, ?, ?, ?)",
                   (session_id, 1, "legacy:1", "completed",
                    "2026-12-15T10:22:32.362648+08:00", "2026-12-15T10:22:45.716455+08:00"))
        self._message(db, session_id, "legacy:1", "u1", 0, "user",
                      {"type": "message", "role": "user", "id": "u1",
                       "metadata": {"qwenpaw_tag": "external_user_query"}})
        self._block(db, session_id, "u1", "b1", 0, "text",
                    json.dumps({"text": "开始干活"}, ensure_ascii=False))
        self._block(db, session_id, "u1", "b2", 1, "text",
                    json.dumps({"text": "<system-reminder>hidden</system-reminder>"}, ensure_ascii=False))
        self._message(db, session_id, "legacy:1", "r1", 1, "assistant",
                      {"type": "reasoning", "role": "assistant", "id": "r1"})
        self._block(db, session_id, "r1", "b3", 0, "text", json.dumps({"text": "内部推理"}))
        self._message(db, session_id, "legacy:1", "c1", 2, "assistant",
                      {"type": "plugin_call", "role": "assistant", "id": "c1"})
        self._block(db, session_id, "c1", "b4", 0, "data", json.dumps({"data": {
            "call_id": "call_1", "name": "read_file",
            "arguments": json.dumps({"file_path": "/tmp/a.md"})}}))
        self._message(db, session_id, "legacy:1", "o1", 3, "assistant",
                      {"type": "plugin_call_output", "role": "assistant", "id": "o1"})
        self._block(db, session_id, "o1", "b5", 0, "data", json.dumps({"data": {
            "call_id": "call_1", "name": "read_file", "output": "ok"}}))
        self._message(db, session_id, "legacy:1", "a1", 4, "assistant",
                      {"type": "message", "role": "assistant", "id": "a1"})
        self._block(db, session_id, "a1", "b6", 0, "text", json.dumps({"text": "这是回复"}))
        db.execute("INSERT INTO projection_turn_usage VALUES (?, ?, ?, ?)",
                   (session_id, "legacy:1", json.dumps({"usage": {
                       "prompt_tokens": 1000, "completion_tokens": 50,
                       "cache_read_tokens": 600, "model_name": "deepseek-flash"}}), 1))
        # A second user message inside the same native turn is a steering input.
        self._message(db, session_id, "legacy:1", "u2", 5, "user",
                      {"type": "message", "role": "user", "id": "u2",
                       "metadata": {"qwenpaw_tag": "external_user_query"}})
        self._block(db, session_id, "u2", "b7", 0, "text", json.dumps({"text": "再补一句"}))
        db.commit()
        db.close()
        self._chats([_chat(session_id, "storage-tr")])

        sessions = list(qwenpaw.parse(self.home, {}))
        self.assertEqual(len(sessions), 1)
        session = sessions[0]
        self.assertEqual(session["client"], "qwenpaw")
        self.assertEqual(len(session["turns"]), 2)
        turn = session["turns"][0]
        self.assertEqual(turn["user_text"], "开始干活")
        self.assertEqual(turn["assistant_text"], "这是回复")
        self.assertEqual(len(turn["steps"]), 1)
        step = turn["steps"][0]
        self.assertEqual(step["tool_name"], "read_file")
        self.assertEqual(step["outcome"], "success")
        self.assertEqual(turn["usage"]["input_tokens"], 400)
        self.assertEqual(turn["usage"]["cache_read_tokens"], 600)
        self.assertEqual(turn["model_name"], "deepseek-flash")
        self.assertEqual(turn["native_turn_id"], "legacy:1")
        self.assertEqual(turn["tool_history_status"], "complete")
        self.assertEqual(session["turns"][1]["user_text"], "再补一句")
        self.assertTrue(path.exists())

    def test_non_human_chats_and_synthetic_users_are_skipped(self):
        self._chats([
            _chat("sub-abc123", "s1", source="subagent"),
            _chat("sub-def456", "s2"),
            _chat("a2:to:default:1:2", "s3"),
            _chat("main", "s4"),
            _chat("cron_job", "s5"),
        ])
        audit = {}
        self.assertEqual(list(qwenpaw.parse(self.home, audit)), [])
        self.assertEqual(audit.get("non_human_chats"), 5)

        self._chats([_chat("202611160002", "storage-synth")])
        context = [
            {"name": "user", "role": "user", "id": "u1",
             "created_at": "2026-11-16T14:15:54.371636",
             "metadata": {"qwenpaw_tag": "scroll_memory"},
             "content": [{"type": "text", "text": "注入的滚动记忆"}]},
            {"name": "user", "role": "user", "id": "u2",
             "created_at": "2026-11-16T14:16:54.371636",
             "metadata": {"qwenpaw_tag": "external_user_query"},
             "content": [{"type": "text", "text": "真正的问题"}]},
        ]
        _write(self.workspace / "sessions" / "console" / "default_202611160002.json",
               {"agent": {"state": {"context": context}}})
        sessions = list(qwenpaw.parse(self.home, {}))
        self.assertEqual(len(sessions), 1)
        self.assertEqual([t["user_text"] for t in sessions[0]["turns"]], ["真正的问题"])

    def test_unrecognized_json_is_not_treated_as_a_conversation(self):
        self._chats([_chat("202611160003", "storage-empty")])
        _write(self.workspace / "sessions" / "console" / "default_202611160003.json",
               {"agent": {"state": {"context": []}}})
        self.assertEqual(list(qwenpaw.parse(self.home, {})), [])


if __name__ == "__main__":
    unittest.main()
