"""QwenPaw workspace chats: chats.json index, transcript DBs and legacy session snapshots.

Source layout (qwenpaw 2.3.x, ``src/qwenpaw/app/chats/``):

- ``<workspace>/chats.json`` lists chats: ``session_id``, ``storage_id``, ``user_id``,
  ``channel``, ``source`` (``chat`` / ``cron`` / ``subagent``), ``created_at``.
- ``<workspace>/transcripts/<storage_id>.db`` is the canonical conversation database
  (``transcript_sessions`` / ``transcript_turns`` / ``transcript_messages`` /
  ``transcript_blocks`` / ``projection_turn_usage``).
- ``<workspace>/sessions/<channel>/<user>_<session>.json`` are legacy state snapshots:
  ``agent.memory.content`` (old) or ``agent.state.context`` (newer), see
  ``app/chats/utils.py::session_state_to_messages``.
- ``<workspace>/history.db`` ``conversation_history`` is the scroll archive of the
  same messages, not a separate conversation.
"""
from __future__ import annotations

import json
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from . import _source_io as source_io
from ._journal import add_counts, grouped_sessions
from ._local_sqlite import read_database
from ._transcript import add_text, count, touch
from .common import finish_step, make_step, make_turn, usage

CLIENT = "qwenpaw"
_REMINDER = re.compile(r"^\s*<system-(?:reminder|info)\b", re.S)
_UPLOAD = re.compile(r'^\s*用户上传文件\s+"')
_SKIP_TAGS = {
    "scroll_memory", "auto_continue", "loop_continuation",
    "rubric_evaluation", "task_notification",
}
# Model-only user-role messages: visual compression collapses prior history
# into a ``name="visual_history"`` message without any ``qwenpaw_tag``.
_SKIP_NAMES = {"visual_history"}
_SKIP_IDS = {"main", "cron_job"}
# QwenPaw's built-in Console channel (web console and the local CLI, whose
# requests default to channel="console") is bound to this machine's user.
# Remote channels (feishu, dingtalk, telegram, …) also carry messages written
# by other people, so a chat there does not establish that the local user is
# the speaker.
_LOCAL_CHANNELS = {"console"}
_REMOTE_CHANNEL_REASON = "qwenpaw_remote_channel_actor_not_established"
_CRON_STEM = re.compile(r"(?:^|_)cron--")
_UNSAFE_FILENAME = re.compile(r'[\\/:*?"<>|]')


def _sanitize(name: str) -> str:
    return _UNSAFE_FILENAME.sub("--", name)


def _is_local_channel(channel):
    """True only for channels that cannot carry another person's message."""
    return isinstance(channel, str) and channel.strip().lower() in _LOCAL_CHANNELS


def _legacy_channel(path):
    """The channel directory QwenPaw stores a snapshot under, when present."""
    parent = path.parent
    if parent.parent.name == "sessions":
        return parent.name
    return None


def _iso(value):
    """Return a UTC ISO timestamp for QwenPaw's naive local or offset timestamps."""
    if isinstance(value, (int, float)):
        try:
            stamp = float(value) / (1000 if value > 10**11 else 1)
            return datetime.fromtimestamp(stamp, timezone.utc).isoformat(timespec="microseconds")
        except (OverflowError, OSError, ValueError):
            return None
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
        # QwenPaw writes naive wall times in the recording process's local zone.
        # astimezone uses local rules at this date and honors explicit offsets.
        return parsed.astimezone(timezone.utc).isoformat(timespec="microseconds")
    except (OverflowError, OSError, ValueError):
        return None


def _blocks(content):
    if isinstance(content, str):
        return [{"type": "text", "text": content}] if content else []
    if isinstance(content, list):
        return [block for block in content if isinstance(block, dict)]
    return []


def _user_text(blocks):
    """Human text plus attachment evidence from a user message."""
    texts, files = [], []
    images = 0
    for block in blocks:
        kind = block.get("type")
        if kind == "text":
            text = block.get("text")
            if not isinstance(text, str):
                continue
            if _REMINDER.match(text) or _UPLOAD.match(text):
                continue
            texts.append(text)
        elif kind in ("image", "file", "data"):
            source = block.get("source")
            path = block.get("filename") or block.get("name")
            if isinstance(source, str):
                path = path or source
            elif isinstance(source, dict):
                path = path or source.get("url") or source.get("path")
            if isinstance(path, str) and path.startswith("file://"):
                path = path[len("file://"):]
            if isinstance(path, str) and path:
                files.append(path)
            if kind == "image":
                images += 1
    return "\n".join(texts), images, files


def _usage(usage_raw):
    """Map a QwenPaw usage dict (prompt tokens include cache reads) to the benchmark shape."""
    if not isinstance(usage_raw, dict):
        return None
    payload = usage_raw.get("usage") if isinstance(usage_raw.get("usage"), dict) else usage_raw
    prompt = payload.get("prompt_tokens", payload.get("input_tokens"))
    completion = payload.get("completion_tokens", payload.get("output_tokens"))
    if not (type(prompt) is int and type(completion) is int):
        return None
    cache_read = payload.get("cache_read_tokens", payload.get("cache_input_tokens", 0)) or 0
    cache_write = payload.get("cache_write_tokens", payload.get("cache_creation_input_tokens", 0)) or 0
    if not (type(cache_read) is int and type(cache_write) is int):
        return None
    return usage(max(prompt - cache_read, 0), cache_read, cache_write, completion)


class _Turns:
    """Build benchmark turns from an ordered message stream."""

    def __init__(self, source, audit):
        self.source = source
        self.audit = audit
        self.turns = []
        self.current = None
        self.calls = {}
        self.model = None

    def user(self, text, images, files, ts, message_id=None, native_turn_id=None, status=None):
        turn = make_turn(ts, text)
        turn.update(image_count=images, attached_files=files)
        if message_id:
            turn["user_message_id"] = message_id
        if native_turn_id:
            turn["native_turn_id"] = native_turn_id
        if status:
            turn["tool_history_status"] = status
        if self.model:
            turn["model_name"] = self.model
        self.turns.append(turn)
        self.current = turn
        self.calls = {}
        return turn

    def text(self, text, ts, message_id=None):
        if self.current is None or not text:
            return
        add_text(self.current, text, ts, message_id)
        touch(self.current, ts)

    def call(self, call_id, name, argument, ts):
        if self.current is None:
            return None
        step = make_step(name, argument, ts, None, call_id)
        step["start_observed"] = bool(ts)
        self.current["steps"].append(step)
        if call_id:
            self.calls[call_id] = step
        touch(self.current, ts)
        return step

    def result(self, call_id, output, ts, failed=None):
        step = self.calls.get(call_id) if call_id else None
        if step is None:
            count(self.audit, "unmatched_tool_results")
            return
        finish_step(step, output, failed=failed)
        step["ended_at"] = ts
        touch(self.current, ts)

    def add_usage(self, measured, ts=None, model=None, turn=None):
        target = turn if turn is not None else self.current
        if target is None or measured is None:
            return
        add_counts(target["usage"], measured)
        if model and isinstance(model, str):
            self.model = model
            target["model_name"] = model


# --- legacy session snapshots (agent.state.context / agent.memory.content) ---

def _state_messages(agent):
    state = agent.get("state")
    if isinstance(state, dict):
        context = state.get("context")
        if isinstance(context, list) and context:
            return context
    memory = agent.get("memory")
    if isinstance(memory, dict):
        content = memory.get("content")
        if isinstance(content, list):
            messages = []
            for item in content:
                if isinstance(item, list):
                    messages.extend(part for part in item if isinstance(part, dict))
                elif isinstance(item, dict):
                    messages.append(item)
            return messages
    return []


def _parse_legacy(path, audit, session_id=None):
    try:
        raw = source_io.read_bytes(path)
    except (OSError, ValueError):
        return None
    try:
        state = json.loads(raw.decode("utf-8", "replace"))
    except ValueError:
        count(audit, "invalid_json_snapshots")
        return None
    agent = state.get("agent") if isinstance(state, dict) else None
    if not isinstance(agent, dict):
        return None
    messages = _state_messages(agent)
    if not messages:
        return None
    turns = _Turns(str(path), audit)
    count(audit, "legacy_snapshots")
    for message in messages:
        if not isinstance(message, dict):
            continue
        role = message.get("role")
        ts = _iso(message.get("created_at") or message.get("timestamp"))
        blocks = _blocks(message.get("content"))
        metadata = message.get("metadata") if isinstance(message.get("metadata"), dict) else {}
        tag = metadata.get("qwenpaw_tag")
        if role == "user":
            if tag in _SKIP_TAGS or message.get("name") in _SKIP_NAMES:
                count(audit, "skipped_synthetic_user_messages")
                continue
            text, images, files = _user_text(blocks)
            if not text.strip() and not files:
                continue
            turns.user(text, images, files, ts, message.get("id"),
                       native_turn_id=message.get("id"), status="partial")
            continue
        if role not in ("assistant", "system"):
            continue
        if role == "assistant":
            measured = _usage(message.get("usage"))
            if measured:
                model = None
                turn_usage = metadata.get("qwenpaw_turn_usage")
                if isinstance(turn_usage, dict):
                    inner = turn_usage.get("usage")
                    if isinstance(inner, dict):
                        model = inner.get("model_name")
                        measured = _usage(inner) or measured
                turns.add_usage(measured, ts, model)
        for block in blocks:
            kind = block.get("type")
            if kind == "text" and role == "assistant":
                turns.text(block.get("text"), ts, block.get("id"))
            elif kind in ("tool_call", "tool_use"):
                arguments = block.get("input")
                if isinstance(arguments, str):
                    try:
                        arguments = json.loads(arguments)
                    except ValueError:
                        pass
                step = turns.call(block.get("id"), block.get("name"), arguments, ts)
                if step is not None and isinstance(block.get("state"), str):
                    step["tool_state"] = block["state"]
            elif kind == "tool_result":
                failed = None
                state_flag = block.get("state")
                if isinstance(state_flag, str) and state_flag in ("error", "failed"):
                    failed = True
                turns.result(block.get("id"), block.get("output"), ts, failed=failed)
    if not turns.turns:
        return None
    meta = dict(client=CLIENT, session_id=session_id or path.stem,
                source_path=str(path), workspace_path=None)
    return meta, turns.turns


# --- transcript databases ---

def _transcript_sessions(path, audit, fallback_channel=None):
    """Read one transcript database into benchmark sessions."""
    session_id, channel = "", fallback_channel
    try:
        with read_database(path, audit) as db:
            row = db.execute(
                "SELECT session_id, storage_id, user_id, channel FROM transcript_sessions"
            ).fetchone()
            if row is None:
                return []
            session_id = row["session_id"]
            channel = row["channel"] or fallback_channel
            columns = {col["name"] for col in db.execute("PRAGMA table_info(transcript_turns)")}
            parent_column = "replaces_turn_id" if "replaces_turn_id" in columns else "NULL"
            turns_meta = db.execute(
                f"SELECT turn_id, status, created_at, finished_at, {parent_column} AS replaces_turn_id "
                "FROM transcript_turns WHERE session_id = ? ORDER BY turn_seq", (session_id,)
            ).fetchall()
            messages = db.execute(
                "SELECT m.turn_id, m.message_id, m.ordinal, m.role, m.envelope_json, m.created_at,"
                " m.superseded_at FROM transcript_messages m JOIN transcript_turns t"
                " ON t.session_id = m.session_id AND t.turn_id = m.turn_id"
                " WHERE m.session_id = ? ORDER BY t.turn_seq, m.ordinal", (session_id,)
            ).fetchall()
            blocks = {}
            for block in db.execute(
                "SELECT message_id, ordinal, kind, payload_json FROM transcript_blocks"
                " WHERE session_id = ? ORDER BY message_id, ordinal", (session_id,)
            ):
                blocks.setdefault(block["message_id"], []).append(block)
            usage_by_turn = {}
            for item in db.execute("SELECT turn_id, usage_json FROM projection_turn_usage WHERE session_id = ?",
                                   (session_id,)):
                usage_by_turn[item["turn_id"]] = item["usage_json"]
    except (sqlite3.Error, OSError, ValueError):
        count(audit, "transcript_read_failures")
        return []

    by_turn = {}
    for message in messages:
        by_turn.setdefault(message["turn_id"], []).append(message)

    turns = _Turns(str(path), audit)
    count(audit, "transcript_databases")
    controls = []
    retired_inputs = {}
    unallocated = usage()
    for meta_row in turns_meta:
        turn_id = meta_row["turn_id"]
        before = len(turns.turns)
        turns.current = None
        turns.calls = {}
        parent = meta_row["replaces_turn_id"]
        retry = bool(parent) or str(turn_id).startswith("regenerate:")
        if retry:
            controls.append(dict(kind="regenerate", native_turn_id=turn_id,
                                 timestamp=_iso(meta_row["created_at"]), status=meta_row["status"]))
        replay_pending = retry
        superseded = False
        for message in by_turn.get(turn_id, []):
            retired_at = message["superseded_at"]
            if retired_at is not None:
                superseded = True
                turns.current = None
                turns.calls = {}
                if message["role"] != "user":
                    continue
            envelope = {}
            try:
                envelope = json.loads(message["envelope_json"])
            except (ValueError, TypeError):
                pass
            if not isinstance(envelope, dict):
                continue
            metadata = envelope.get("metadata")
            if not isinstance(metadata, dict):
                metadata = {}
            inner_meta = metadata.get("metadata") if isinstance(metadata.get("metadata"), dict) else {}
            tag = metadata.get("qwenpaw_tag") or inner_meta.get("qwenpaw_tag")
            name = envelope.get("name") or metadata.get("original_name") or inner_meta.get("original_name")
            created = metadata.get("timestamp") or message["created_at"]
            ts = _iso(created)
            role = message["role"]
            kind = envelope.get("type")
            message_blocks = blocks.get(message["message_id"], [])
            if role == "user":
                if tag in _SKIP_TAGS or name in _SKIP_NAMES:
                    count(audit, "skipped_synthetic_user_messages")
                    continue
                # A retry replays one input. Only a committed replacement retires
                # the old suffix. Its first user message supplies the original
                # submission time, even across successive regenerations.
                if replay_pending:
                    replay_pending = False
                    target = (parent, meta_row["finished_at"])
                    if meta_row["status"] != "completed" or target not in retired_inputs:
                        count(audit, "skipped_regeneration_echoes")
                        continue
                    ts = retired_inputs[target]
                if retired_at is not None:
                    retired_inputs.setdefault((turn_id, retired_at), ts)
                    continue
                content = []
                for block in message_blocks:
                    try:
                        payload = json.loads(block["payload_json"])
                    except (ValueError, TypeError):
                        continue
                    if not isinstance(payload, dict):
                        continue
                    if block["kind"] == "text" and isinstance(payload.get("text"), str):
                        content.append({"type": "text", "text": payload["text"]})
                    elif block["kind"] in ("image", "file"):
                        content.append({"type": block["kind"], **payload})
                text, images, files = _user_text(content)
                if not text.strip() and not files:
                    continue
                turns.user(text, images, files, ts, message["message_id"],
                           native_turn_id=turn_id,
                           status="complete" if meta_row["status"] == "completed" else "partial")
                continue
            if role not in ("assistant", "tool"):
                continue
            if kind == "reasoning":
                continue
            for block in message_blocks:
                try:
                    payload = json.loads(block["payload_json"])
                except (ValueError, TypeError):
                    continue
                if not isinstance(payload, dict):
                    continue
                if block["kind"] == "text":
                    if kind == "message":
                        turns.text(payload.get("text"), ts, message["message_id"])
                elif block["kind"] == "data":
                    data = payload.get("data")
                    if not isinstance(data, dict):
                        continue
                    if kind == "plugin_call":
                        arguments = data.get("arguments")
                        if isinstance(arguments, str):
                            try:
                                arguments = json.loads(arguments)
                            except ValueError:
                                pass
                        turns.call(data.get("call_id"), data.get("name"), arguments, ts)
                    elif kind == "plugin_call_output":
                        turns.result(data.get("call_id"), data.get("output"), ts)
        raw = usage_by_turn.get(turn_id)
        if raw:
            try:
                parsed_usage = json.loads(raw) if isinstance(raw, str) else raw
            except (ValueError, TypeError):
                parsed_usage = None
            measured = _usage(parsed_usage)
            if measured is not None and len(turns.turns) > before:
                inner = parsed_usage.get("usage") if isinstance(parsed_usage.get("usage"), dict) else parsed_usage
                model = inner.get("model_name") if isinstance(inner, dict) else None
                # Usage belongs to the native turn and covers its steering inputs.
                turns.add_usage(measured, None, model if isinstance(model, str) else None,
                                turn=turns.turns[before])
            elif measured is not None and (retry or superseded):
                # The request still consumed tokens, but has no separate human input.
                add_counts(unallocated, measured)

    if not turns.turns:
        return []
    meta = dict(client=CLIENT, session_id=session_id, source_path=str(path), workspace_path=None)
    if controls:
        meta["control_events"] = controls
    if unallocated["total_tokens"]:
        meta["unallocated_usage"] = unallocated
    if not (_is_local_channel(channel) and (fallback_channel is None or _is_local_channel(fallback_channel))):
        count(audit, "unverified_owner_chats")
        meta.update(ownership_status="unverified", ownership_reason=_REMOTE_CHANNEL_REASON)
    return grouped_sessions(meta, turns.turns, audit)


# --- workspace discovery ---

def _workspace_dirs(home):
    root = Path(home) / ".qwenpaw" / "workspaces"
    if not source_io.is_dir(root):
        return []
    out = []
    for child, is_dir in source_io.children(root):
        if is_dir:
            out.append(child)
    return out


def _chat_list(workspace):
    path = workspace / "chats.json"
    if not source_io.is_file(path):
        return []
    try:
        data = json.loads(source_io.read_bytes(path).decode("utf-8", "replace"))
    except (OSError, ValueError):
        return []
    chats = data.get("chats") if isinstance(data, dict) else None
    return [c for c in chats if isinstance(c, dict)] if isinstance(chats, list) else []


def _is_human_chat(chat):
    session_id = chat.get("session_id")
    if not isinstance(session_id, str) or not session_id:
        return False
    # Scheduled runs get their own chat: ``source="cron"`` and a session id
    # like ``cron:<target>:job:<job>`` (older files keep just the prefix).
    if chat.get("source") in ("subagent", "cron"):
        return False
    if chat.get("user_id") == "cron":
        return False
    if session_id.startswith("cron:"):
        return False
    if session_id.startswith("sub-") or session_id in _SKIP_IDS:
        return False
    if ":" in session_id and ":to:" in session_id:
        return False
    if session_id.startswith(("dream-retry", "reme-status-test")):
        return False
    return True


def _legacy_paths(workspace, chat):
    session_id = chat.get("session_id") or ""
    user_id = chat.get("user_id") or ""
    channel = chat.get("channel") or ""
    names = {_sanitize(session_id) + ".json"}
    if user_id and user_id != session_id:
        names.add(_sanitize(user_id) + "_" + _sanitize(session_id) + ".json")
    bases = [workspace / "sessions"]
    if channel:
        bases.insert(0, workspace / "sessions" / _sanitize(channel))
    for base in bases:
        for name in sorted(names):
            candidate = base / name
            if source_io.is_file(candidate):
                return candidate
    return None


def parse(home, audit):
    workspaces = _workspace_dirs(home)
    audit["available"] = bool(workspaces)
    audit.setdefault("claimed_paths", [])
    for workspace in workspaces:
        chats = _chat_list(workspace)
        transcripts = workspace / "transcripts"
        for chat in chats:
            if not _is_human_chat(chat):
                count(audit, "non_human_chats")
                continue
            session_id = chat.get("session_id")
            # ChatSpec defaults an absent channel to QwenPaw's Console channel.
            channel = chat.get("channel") or "console"
            storage_id = chat.get("storage_id")
            if (isinstance(storage_id, str) and storage_id and "/" not in storage_id
                    and "\\" not in storage_id and ":" not in storage_id):
                db_path = transcripts / (storage_id + ".db")
                if source_io.is_file(db_path):
                    audit["claimed_paths"].append(str(db_path))
                    for session in _transcript_sessions(db_path, audit, channel):
                        session["workspace_path"] = str(workspace)
                        yield session
                    continue
            legacy = _legacy_paths(workspace, chat)
            if legacy is None:
                count(audit, "chats_without_local_store")
                continue
            audit["claimed_paths"].append(str(legacy))
            parsed = _parse_legacy(legacy, audit, session_id=session_id)
            if parsed:
                meta, turns = parsed
                meta["workspace_path"] = str(workspace)
                path_channel = _legacy_channel(legacy)
                if not (_is_local_channel(channel) and (path_channel is None or _is_local_channel(path_channel))):
                    count(audit, "unverified_owner_chats")
                    meta.update(ownership_status="unverified", ownership_reason=_REMOTE_CHANNEL_REASON)
                yield from grouped_sessions(meta, turns, audit)
            else:
                count(audit, "chats_without_readable_turns")


def matches_discovered(path, head):
    """An explicitly supplied QwenPaw session snapshot."""
    if path.suffix.lower() != ".json":
        return False
    try:
        text = head.decode("utf-8", "replace").lstrip()
    except Exception:
        return False
    if not text.startswith("{"):
        return False
    return '"agent"' in text and ('"memory"' in text or '"state"' in text)


def read_discovered(path, audit):
    # ``sanitize_filename`` turns ``cron:<target>:job:<job>`` into a file name
    # that still marks the snapshot as a scheduled run.
    if _CRON_STEM.search(path.stem):
        count(audit, "non_human_chats")
        return
    parsed = _parse_legacy(path, audit)
    if not parsed:
        return
    meta, turns = parsed
    if not _is_local_channel(_legacy_channel(path)):
        count(audit, "unverified_owner_chats")
        meta.update(ownership_status="unverified", ownership_reason=_REMOTE_CHANNEL_REASON)
    yield from grouped_sessions(meta, turns, audit)
