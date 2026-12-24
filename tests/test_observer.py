#!/usr/bin/env python3
"""Tests for integrated aipc observer request parsing."""

import http.server
import io
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

import aipc_observer
import honcho_health


class _Completed:
    def __init__(self, returncode=0, stdout="", stderr=""):
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


class HonchoHealthTests(unittest.TestCase):
    def test_embedding_health_reports_model_and_dimensions(self):
        def runner(cmd, **kwargs):
            self.assertEqual(cmd[:4], ["curl", "-sfS", "-X", "POST"])
            return _Completed(
                stdout=json.dumps(
                    {
                        "model": "BAAI/bge-m3",
                        "data": [{"embedding": [0.1, 0.2, 0.3]}],
                    }
                )
            )

        health = honcho_health._embedding_health(runner)

        self.assertEqual(health["embedding"], "up")
        self.assertEqual(health["embedding_model"], "BAAI/bge-m3")
        self.assertEqual(health["embedding_dims"], 3)

    def test_embedding_health_reports_down_on_endpoint_failure(self):
        def runner(cmd, **kwargs):
            return _Completed(returncode=7, stderr="connection refused")

        health = honcho_health._embedding_health(runner)

        self.assertEqual(health["embedding"], "down")

    def test_parse_deriver_logs_reports_batch_progress_and_caught_up(self):
        logs = (
            "2026-07-02 01:02:03 INFO PERFORMANCE ending_message_id=42\n"
            "age flush tokens=120 < 500\n"
        )

        health = honcho_health._parse_deriver_logs(logs, queue_pending=0)

        self.assertEqual(health["deriver_status"], "caught up")
        self.assertEqual(health["deriver_last"], "2026-07-02 01:02:03")
        self.assertEqual(health["deriver_last_id"], 42)
        self.assertEqual(health["batch_tokens"], 120)
        self.assertEqual(health["batch_max"], 500)

    def test_parse_deriver_logs_reports_active_when_queue_pending(self):
        health = honcho_health._parse_deriver_logs("", queue_pending=3)

        self.assertEqual(health["deriver_status"], "active")

    def test_collect_honcho_health_combines_api_db_and_deriver(self):
        calls = []

        def runner(cmd, **kwargs):
            calls.append(cmd)
            if cmd[:2] == ["curl", "-sf"]:
                return _Completed(returncode=0)
            if cmd[:4] == ["curl", "-sfS", "-X", "POST"]:
                return _Completed(
                    stdout=json.dumps(
                        {
                            "model": "BAAI/bge-m3",
                            "data": [{"embedding": [0.1] * 1024}],
                        }
                    )
                )
            if cmd[:3] == ["docker", "exec", "honcho-database-1"]:
                query = cmd[-1]
                if "id > 42" in query:
                    return _Completed(stdout="0\n")
                return _Completed(
                    stdout="223|106|0|2026-07-01 16:34:41|2026-07-01 16:59:58\n"
                )
            if cmd[:3] == ["docker", "logs", "honcho-deriver-1"]:
                return _Completed(
                    stdout="2026-07-02 01:02:03 INFO PERFORMANCE ending_message_id=42\n"
                )
            raise AssertionError(cmd)

        health = honcho_health.collect_honcho_health(runner=runner)

        self.assertEqual(health["api"], "up")
        self.assertEqual(health["messages"], 223)
        self.assertEqual(health["documents"], 106)
        self.assertEqual(health["queue_pending"], 0)
        self.assertEqual(health["embedding"], "up")
        self.assertEqual(health["embedding_dims"], 1024)
        self.assertEqual(health["deriver_status"], "caught up")
        self.assertEqual(health["pending_msgs"], 0)
        self.assertGreaterEqual(len(calls), 4)


class RequestTrackerTests(unittest.TestCase):
    def setUp(self):
        self.state = aipc_observer.ObserverState()
        self.tracker = aipc_observer.RequestTracker(self.state)

    # --- b9967 streamed-chunk response parsing (regression: the b9246->b9967
    # engine-pin bump changed the response log format; RequestTracker's
    # request:/response: matchers stopped matching, so the Recent Requests card
    # showed metric-only rows with empty output on every llama.cpp model). ---

    # A real b9967 streamed-chunk line (captured live on Deckard-40B). Timings
    # are cumulative; the terminal chunk (finish_reason != null) carries finals.
    @staticmethod
    def _chunk(content, finish=None, predicted_n=1, cache_n=601, prompt_n=779):
        payload = {
            "choices": [{"finish_reason": finish, "index": 0,
                         "delta": {"content": content}}],
            "created": 1785795184, "id": "chatcmpl-STREAMTEST01",
            "model": "deckard-40b", "object": "chat.completion.chunk",
            "timings": {"cache_n": cache_n, "prompt_n": prompt_n,
                        "prompt_ms": 1456.4, "prompt_per_second": 534.9,
                        "predicted_n": predicted_n, "predicted_ms": 22569.5,
                        "predicted_per_second": 30.79,
                        "draft_n": 714, "draft_n_accepted": 338},
        }
        return ("8.04.745.959 D srv    operator(): http: streamed chunk: data: "
                + json.dumps(payload, ensure_ascii=False))

    def test_streamed_chunks_accumulate_output_onto_active_row(self):
        # Deltas accumulate onto the single active row (np=1); the detail modal
        # reads response_output, which was empty on b9967 before this parser.
        self.tracker.process_line(
            "I slot launch_slot_: id 0 | task 100 | processing task")
        self.tracker.process_line(self._chunk("Hello"))
        self.tracker.process_line(self._chunk(", world"))
        self.tracker.process_line(self._chunk("!", finish="stop"))

        row = self.tracker.active[100]
        self.assertEqual(row["response_output"], "Hello, world!")
        self.assertEqual(row["finish_reason"], "stop")
        # cache% is opportunistic (client asked for timings): cache_n / prompt_n.
        self.assertAlmostEqual(row["cache_hit_pct"], 601 / 779 * 100, places=0)

    def test_streamed_output_survives_release_finalization(self):
        # RE_RELEASE (not the chunk handler) finalizes; the accumulated output
        # must ride the same req dict into the completed record.
        self.tracker.process_line(
            "I slot launch_slot_: id 0 | task 100 | processing task")
        self.tracker.process_line(self._chunk("answer text", finish="stop"))
        self.tracker.process_line(
            "I slot release: id 0 | task 100 | stop processing: n_tokens = 42")

        recent = list(self.state.requests)
        self.assertEqual(len(recent), 1, "release should finalize exactly once")
        self.assertEqual(recent[0]["response_output"], "answer text")
        self.assertEqual(recent[0]["status"], "completed")
        self.assertNotIn(100, self.tracker.active)

    def test_streamed_chunk_without_timings_still_captures_output(self):
        # b9967 omits the timings block unless the client requests usage; output
        # must still be captured (this is the common Hermes/agent case).
        self.tracker.process_line(
            "I slot launch_slot_: id 0 | task 100 | processing task")
        no_timings = json.dumps({"choices": [{"finish_reason": None, "index": 0,
                                              "delta": {"content": "hi"}}],
                                 "id": "chatcmpl-x", "object": "chat.completion.chunk"})
        self.tracker.process_line(
            "D srv operator(): http: streamed chunk: data: " + no_timings)
        self.assertEqual(self.tracker.active[100]["response_output"], "hi")

    def test_streamed_chunk_ignored_when_no_active_request(self):
        # Observer started mid-stream: no launch_slot seen -> do not fabricate.
        self.tracker.process_line(self._chunk("orphan", finish="stop"))
        self.assertEqual(len(self.state.requests), 0)
        self.assertEqual(len(self.tracker.active), 0)

    # --- b9967 --log-prompts-dir: request messages come from per-request files
    # (upstream disabled the request-body stdout log). ---

    RENDERED = ("<|im_start|>system\nYou watch RTX prices and alert on drops."
                "<|im_end|>\n<|im_start|>user\nAny drops today?<|im_end|>\n"
                "<|im_start|>assistant\n")

    def _write_prompt_file(self, dirpath, name, text):
        with open(os.path.join(dirpath, name), "w") as fp:
            fp.write(text)

    def test_consume_prompt_file_parses_and_deletes(self):
        with tempfile.TemporaryDirectory() as d:
            self._write_prompt_file(d, "000000000001.txt", self.RENDERED)
            meta = aipc_observer._consume_oldest_prompt_file(d)
            self.assertIn("watch RTX prices", meta["request_session_summary"])
            self.assertEqual([m["role"] for m in meta["request_messages"]], ["user"])
            self.assertEqual(meta["request_messages"][0]["content"], "Any drops today?")
            self.assertEqual(os.listdir(d), [], "consumed file must be deleted")

    def test_consume_returns_empty_when_absent_or_empty(self):
        self.assertEqual(aipc_observer._consume_oldest_prompt_file("/no/such/dir"), {})
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(aipc_observer._consume_oldest_prompt_file(d), {})

    def test_consume_takes_oldest_first(self):
        with tempfile.TemporaryDirectory() as d:
            self._write_prompt_file(d, "a.txt",
                "<|im_start|>user\nFIRST<|im_end|>\n<|im_start|>assistant\n")
            os.utime(os.path.join(d, "a.txt"), (1000, 1000))
            self._write_prompt_file(d, "b.txt",
                "<|im_start|>user\nSECOND<|im_end|>\n<|im_start|>assistant\n")
            os.utime(os.path.join(d, "b.txt"), (2000, 2000))
            first = aipc_observer._consume_oldest_prompt_file(d)
            self.assertEqual(first["request_messages"][0]["content"], "FIRST")
            second = aipc_observer._consume_oldest_prompt_file(d)
            self.assertEqual(second["request_messages"][0]["content"], "SECOND")

    def test_consume_orphan_cap_prunes_oldest(self):
        with tempfile.TemporaryDirectory() as d:
            for i in range(5):
                self._write_prompt_file(d, f"{i:03d}.txt",
                    f"<|im_start|>user\nq{i}<|im_end|>\n<|im_start|>assistant\n")
                os.utime(os.path.join(d, f"{i:03d}.txt"), (1000 + i, 1000 + i))
            aipc_observer._consume_oldest_prompt_file(d, keep=2)
            # kept<=2 before consuming the newest-of-kept: orphans 0..2 pruned,
            # the consumed one deleted; only the newest remains.
            left = sorted(os.listdir(d))
            self.assertEqual(left, ["004.txt"])

    def test_launch_slot_attaches_prompt_from_dir(self):
        with tempfile.TemporaryDirectory() as d:
            self._write_prompt_file(d, "000000000001.txt", self.RENDERED)
            with mock.patch.object(aipc_observer, "HOST_PROMPT_DIR", d):
                self.tracker.process_line(
                    "I slot launch_slot_: id 0 | task 100 | processing task")
            row = self.tracker.active[100]
            self.assertIn("watch RTX prices", row["request_session_summary"])
            self.assertEqual(row["request_messages"][0]["content"], "Any drops today?")
            self.assertEqual(os.listdir(d), [], "file consumed on launch")

    def test_timing_lines_are_applied_to_matching_task_only(self):
        self.tracker.process_line("I slot launch_slot_: id 0 | task 100 | processing task")
        self.tracker.process_line("I slot launch_slot_: id 1 | task 200 | processing task")

        self.tracker.process_line("I slot print_timing: id 0 | task 100 |")
        self.tracker.process_line(
            "prompt eval time = 100.0 ms / 10 tokens ( 10.0 ms per token, 100.0 tokens per second)"
        )
        self.tracker.process_line(
            "eval time = 200.0 ms / 20 tokens ( 10.0 ms per token, 100.0 tokens per second)"
        )
        self.tracker.process_line("total time = 300.0 ms / 30 tokens")

        self.tracker.process_line("I slot print_timing: id 1 | task 200 |")
        self.tracker.process_line(
            "prompt eval time = 400.0 ms / 40 tokens ( 10.0 ms per token, 100.0 tokens per second)"
        )
        self.tracker.process_line(
            "eval time = 500.0 ms / 50 tokens ( 10.0 ms per token, 100.0 tokens per second)"
        )
        self.tracker.process_line("total time = 900.0 ms / 90 tokens")

        task_100 = self.tracker.active[100]
        task_200 = self.tracker.active[200]

        self.assertEqual(task_100["prompt_tokens"], 10)
        self.assertEqual(task_100["completion_tokens"], 20)
        self.assertEqual(task_100["total_tokens"], 30)
        self.assertEqual(task_200["prompt_tokens"], 40)
        self.assertEqual(task_200["completion_tokens"], 50)
        self.assertEqual(task_200["total_tokens"], 90)

    def test_decoded_line_with_task_id_updates_that_task(self):
        self.tracker.process_line("I slot launch_slot_: id 0 | task 100 | processing task")
        self.tracker.process_line("I slot launch_slot_: id 1 | task 200 | processing task")

        self.tracker.process_line("I slot update_slots: id 1 | task 200 | n_decoded = 12, tg = 8.5 t/s")

        self.assertEqual(self.tracker.active[100]["completion_tokens"], 0)
        self.assertEqual(self.tracker.active[100]["gen_tps"], 0)
        self.assertEqual(self.tracker.active[200]["completion_tokens"], 12)
        self.assertEqual(self.tracker.active[200]["gen_tps"], 8.5)

    def test_newer_llama_cpp_live_speed_reaches_the_active_row(self):
        self.tracker.process_line(
            "0.10.066.046 I slot launch_slot_: id  0 | task 9 | processing task, is_child = 0"
        )
        self.tracker.process_line(
            "0.13.140.342 I slot print_timing: id  0 | task 9 | n_gen =    579, tg = 191.65 t/s, tg_3s = 191.98 t/s"
        )

        self.assertEqual(self.tracker.active[9]["completion_tokens"], 579)
        self.assertEqual(self.state.active_requests[9]["gen_tps"], 191.65)

    def test_prefixed_live_timing_lines_update_throughput(self):
        self.tracker.process_line(
            "8487.39.425.108 I slot launch_slot_: id  0 | task 380639 | processing task, is_child = 0"
        )
        self.tracker.process_line(
            "8487.39.817.791 I slot print_timing: id  0 | task 380639 | prompt eval time =     328.55 ms /   267 tokens (    1.23 ms per token,   812.65 tokens per second)"
        )
        self.tracker.process_line(
            "8487.39.817.793 I slot print_timing: id  0 | task 380639 |        eval time =      62.08 ms /     4 tokens (   15.52 ms per token,    64.43 tokens per second)"
        )
        self.tracker.process_line(
            "8487.39.817.794 I slot print_timing: id  0 | task 380639 |       total time =     390.63 ms /   271 tokens"
        )
        self.tracker.process_line(
            "8487.39.817.829 I slot      release: id  0 | task 380639 | stop processing: n_tokens = 272, truncated = 0"
        )

        request = list(self.state.requests)[0]
        self.assertEqual(request["prompt_tokens"], 267)
        self.assertEqual(request["completion_tokens"], 4)
        self.assertEqual(request["total_tokens"], 272)
        self.assertEqual(request["prompt_tps"], 812.65)
        self.assertEqual(request["gen_tps"], 64.43)

    def test_ambiguous_decoded_line_is_ignored_when_multiple_tasks_are_active(self):
        self.tracker.process_line("I slot launch_slot_: id 0 | task 100 | processing task")
        self.tracker.process_line("I slot launch_slot_: id 1 | task 200 | processing task")

        self.tracker.process_line("n_decoded = 12, tg = 8.5 t/s")

        self.assertEqual(self.tracker.active[100]["completion_tokens"], 0)
        self.assertEqual(self.tracker.active[200]["completion_tokens"], 0)

    def test_completion_records_only_the_released_task(self):
        self.tracker.process_line("I slot launch_slot_: id 0 | task 100 | processing task")
        self.tracker.process_line("I slot launch_slot_: id 1 | task 200 | processing task")
        self.tracker.process_line("I slot print_timing: id 0 | task 100 |")
        self.tracker.process_line("total time = 300.0 ms / 30 tokens")

        self.tracker.process_line("I slot release: id 0 | task 100 | stop processing: n_tokens = 30")

        requests = list(self.state.requests)

        self.assertEqual(len(requests), 1)
        self.assertEqual(requests[0]["task_id"], 100)
        self.assertEqual(requests[0]["total_tokens"], 30)
        self.assertIn(200, self.tracker.active)


    def test_truncated_release_sets_finish_reason(self):
        self.tracker.process_line("I slot launch_slot_: id 0 | task 100 | processing task")
        self.tracker.process_line(
            "I slot release: id 0 | task 100 | stop processing: n_tokens = 4096, truncated = 1"
        )
        request = list(self.state.requests)[0]
        self.assertTrue(request["truncated"])
        self.assertEqual(request["finish_reason"], "length")

    def test_untruncated_release_finish_reason_is_stop(self):
        self.tracker.process_line("I slot launch_slot_: id 0 | task 100 | processing task")
        self.tracker.process_line(
            "I slot release: id 0 | task 100 | stop processing: n_tokens = 50, truncated = 0"
        )
        request = list(self.state.requests)[0]
        self.assertFalse(request["truncated"])
        self.assertEqual(request["finish_reason"], "stop")

    def test_cancel_marks_active_request_and_counts(self):
        self.tracker.process_line("I slot launch_slot_: id 0 | task 100 | processing task")
        self.tracker.process_line("W srv stop: cancel task, id_task = 100")

        request = list(self.state.requests)[0]
        self.assertEqual(request["status"], "cancelled")
        self.assertEqual(request["finish_reason"], "cancelled")
        self.assertEqual(self.state.cancelled_count, 1)
        self.assertNotIn(100, self.tracker.active)

    def test_cancel_of_unknown_task_only_increments_counter(self):
        self.tracker.process_line("W srv stop: cancel task, id_task = 999")
        self.assertEqual(self.state.cancelled_count, 1)
        self.assertEqual(len(self.state.requests), 0)

    def test_draft_acceptance_is_parsed(self):
        self.tracker.process_line("I slot launch_slot_: id 0 | task 100 | processing task")
        self.tracker.process_line(
            "I slot print_timing: id 0 | task 100 | draft acceptance = 0.20312 (  195 accepted /   960 generated)"
        )
        request = self.tracker.active[100]
        self.assertAlmostEqual(request["draft_acceptance"], 0.20312)
        self.assertEqual(request["draft_accepted"], 195)
        self.assertEqual(request["draft_generated"], 960)

    def test_ttft_is_set_from_prompt_eval_time(self):
        self.tracker.process_line("I slot launch_slot_: id 0 | task 100 | processing task")
        self.tracker.process_line("I slot print_timing: id 0 | task 100 |")
        self.tracker.process_line(
            "prompt eval time = 250.0 ms / 10 tokens ( 25.0 ms per token, 40.0 tokens per second)"
        )
        self.assertEqual(self.tracker.active[100]["ttft_ms"], 250.0)

    def test_finalize_preserves_slot_enrichment(self):
        self.tracker.process_line("I slot launch_slot_: id 0 | task 100 | processing task")
        self.state.enrich_active_from_slots([{
            "id_task": 100, "is_processing": True, "prompt_tokens": 8000,
            "processed_tokens": 2000, "cache_tokens": 6000, "decoded": 5,
            "kv_pct": 48.9, "cache_hit_pct": 75.0,
        }])
        self.tracker.process_line(
            "I slot release: id 0 | task 100 | stop processing: n_tokens = 8005, truncated = 0"
        )
        request = list(self.state.requests)[0]
        self.assertEqual(request["cache_hit_pct"], 75.0)
        self.assertEqual(request["kv_pct"], 48.9)
        self.assertEqual(request["cached_tokens"], 6000)
        self.assertEqual(request["recomputed_tokens"], 2000)

    def test_ttft_fallback_survives_finalize_without_timing_lines(self):
        self.tracker.process_line("I slot launch_slot_: id 0 | task 100 | processing task")
        self.state.active_requests[100]["start_time"] -= 1.5
        self.state.enrich_active_from_slots([{
            "id_task": 100, "is_processing": True, "prompt_tokens": 100, "decoded": 3,
        }])
        self.assertGreater(self.state.active_requests[100]["ttft_ms"], 0)
        self.tracker.process_line(
            "I slot release: id 0 | task 100 | stop processing: n_tokens = 103, truncated = 0"
        )
        request = list(self.state.requests)[0]
        self.assertGreater(request["ttft_ms"], 1000)

    def test_accurate_ttft_wins_over_fallback_estimate(self):
        self.tracker.process_line("I slot launch_slot_: id 0 | task 100 | processing task")
        self.state.enrich_active_from_slots([{
            "id_task": 100, "is_processing": True, "prompt_tokens": 100, "decoded": 3,
        }])
        self.tracker.process_line("I slot print_timing: id 0 | task 100 |")
        self.tracker.process_line(
            "prompt eval time = 250.0 ms / 100 tokens ( 2.5 ms per token, 400.0 tokens per second)"
        )
        self.tracker.process_line(
            "I slot release: id 0 | task 100 | stop processing: n_tokens = 103, truncated = 0"
        )
        request = list(self.state.requests)[0]
        self.assertEqual(request["ttft_ms"], 250.0)

    def test_full_reprocess_marks_cache_defeated(self):
        self.tracker.process_line("I slot launch_slot_: id 0 | task 100 | processing task")
        self.tracker.process_line(
            "W slot update_slots: id 0 | task 100 | forcing full prompt re-processing due to lack of cache data"
        )
        self.assertTrue(self.tracker.active[100]["cache_defeated"])
        self.assertEqual(self.state.cache_defeated_count, 1)

    def test_debug_request_body_groups_next_launched_task(self):
        payload = {
            "model": "qwen",
            "messages": [
                {"role": "system", "content": "Hermes Agent Persona"},
                {"role": "user", "content": "Find MacBook Air M5 deals"},
                {"role": "assistant", "content": "I will check."},
            ],
            "tools": [{"type": "function"}],
            "response_format": {"type": "json_object"},
        }
        self.tracker.process_line(
            "D srv log_server_r: request: " + json.dumps(payload)
        )
        self.tracker.process_line("I slot launch_slot_: id 0 | task 100 | processing task")

        req = self.tracker.active[100]
        self.assertEqual(req["request_group_label"], "Find MacBook Air M5 deals")
        self.assertEqual(req["request_message_count"], 3)
        # New "meaningful only" policy: system + assistant fold into the session
        # summary; only the user turn is shown per-message.
        self.assertEqual([m["role"] for m in req["request_messages"]], ["user"])
        self.assertEqual(
            req["request_messages"][0]["content"], "Find MacBook Air M5 deals"
        )
        self.assertIn("Hermes Agent Persona", req["request_session_summary"])
        self.assertIn("1 prior reply", req["request_session_summary"])
        self.assertIn("Hermes Agent Persona", req["request_detail_json"])
        self.assertTrue(req["request_has_tools"])
        self.assertTrue(req["request_has_response_format"])
        self.assertIn("request_group_id", req)
        self.assertEqual(
            self.state.active_requests[100]["request_group_id"],
            req["request_group_id"],
        )

    def test_debug_request_group_survives_completion(self):
        payload = {
            "messages": [
                {"role": "system", "content": "Hermes Agent Persona"},
                {"role": "user", "content": "Summarize this page"},
            ],
        }
        self.tracker.process_line(
            "D srv log_server_r: request: " + json.dumps(payload)
        )
        self.tracker.process_line("I slot launch_slot_: id 0 | task 100 | processing task")
        self.tracker.process_line(
            "I slot release: id 0 | task 100 | stop processing: n_tokens = 50, truncated = 0"
        )

        request = list(self.state.requests)[0]
        self.assertEqual(request["request_group_label"], "Summarize this page")
        self.assertEqual(request["request_message_count"], 2)
        self.assertIn("request_group_id", request)

    def test_debug_response_body_updates_active_request_output(self):
        self.tracker.process_line("I slot launch_slot_: id 0 | task 100 | processing task")
        payload = {
            "choices": [{
                "message": {"role": "assistant", "content": "The answer is 42."},
                "finish_reason": "stop",
            }]
        }
        self.tracker.process_line(
            "D srv log_server_r: response: " + json.dumps(payload)
        )

        req = self.tracker.active[100]
        self.assertEqual(req["response_output"], "The answer is 42.")
        self.assertEqual(req["response_finish_reason"], "stop")
        self.assertEqual(
            self.state.active_requests[100]["response_output"],
            "The answer is 42.",
        )

    def test_debug_response_body_updates_recent_completed_request(self):
        self.tracker.process_line("I slot launch_slot_: id 0 | task 100 | processing task")
        self.tracker.process_line(
            "I slot release: id 0 | task 100 | stop processing: n_tokens = 50, truncated = 0"
        )
        self.tracker.process_line(
            "D srv log_server_r: response: "
            + json.dumps({"choices": [{"message": {"content": "Done."}}]})
        )

        request = list(self.state.requests)[0]
        self.assertEqual(request["response_output"], "Done.")


class RequestGroupingTests(unittest.TestCase):
    def test_same_initial_conversation_prefix_gets_same_group_id(self):
        base = [
            {"role": "system", "content": "Hermes Agent Persona"},
            {"role": "user", "content": "Find MacBook Air M5 deals"},
        ]
        first = aipc_observer.request_group_metadata({
            "model": "qwen",
            "messages": base + [{"role": "assistant", "content": "Checking."}],
        })
        second = aipc_observer.request_group_metadata({
            "model": "qwen",
            "messages": base + [
                {"role": "assistant", "content": "Checking."},
                {"role": "user", "content": "Anything under 900?"},
            ],
        })

        self.assertEqual(first["request_group_id"], second["request_group_id"])
        self.assertEqual(
            first["request_group_label"], "Find MacBook Air M5 deals"
        )

    def test_different_first_user_message_gets_different_group_id(self):
        first = aipc_observer.request_group_metadata({
            "messages": [
                {"role": "system", "content": "Hermes Agent Persona"},
                {"role": "user", "content": "Find MacBook Air M5 deals"},
            ],
        })
        second = aipc_observer.request_group_metadata({
            "messages": [
                {"role": "system", "content": "Hermes Agent Persona"},
                {"role": "user", "content": "Watch RTX 5090 prices"},
            ],
        })

        self.assertNotEqual(first["request_group_id"], second["request_group_id"])

    def test_message_content_parts_are_used_for_label(self):
        meta = aipc_observer.request_group_metadata({
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Evaluate deal"},
                        {"type": "text", "text": "MacBook Air"},
                    ],
                }
            ]
        })

        self.assertEqual(meta["request_group_label"], "Evaluate deal MacBook Air")

    # --- Deterministic "meaningful only" request-detail policy ---------------
    # Row/detail keeps: a session summary (system first-line + folded assistant
    # history), user turns verbatim, tool results as sized previews. System and
    # assistant messages are NOT shown per-turn (folded into the summary); images
    # inside a user turn are stubbed. Non-message parts are not rendered.

    def _agentic_payload(self):
        return {"messages": [
            {"role": "system", "content": "You are monitoring a product/deal web "
                                          "page.\nRules: be terse.\nMore rules…"},
            {"role": "user", "content": "Is the MacBook Air deal live?"},
            {"role": "assistant", "content": "Checking the page now."},
            {"role": "tool", "content": "X" * 5000},
            {"role": "assistant", "content": "Yes — the deal is live at $51."},
            {"role": "user", "content": "Great, what's the discount?"},
        ]}

    def test_session_summary_uses_system_first_line_and_folds_history(self):
        d = aipc_observer.request_detail_metadata(self._agentic_payload())
        s = d["request_session_summary"]
        # system's first meaningful line only (not the whole persona)
        self.assertIn("monitoring a product/deal web page", s)
        self.assertNotIn("More rules", s)
        # assistant history folded in: count + tail of the last assistant reply
        self.assertIn("2 prior repl", s)
        self.assertIn("deal is live at $51", s)

    def test_only_user_and_tool_messages_are_shown(self):
        d = aipc_observer.request_detail_metadata(self._agentic_payload())
        roles = [m["role"] for m in d["request_messages"]]
        self.assertEqual(roles, ["user", "tool", "user"],
                         "system+assistant folded into summary, not shown")
        # user turns verbatim
        self.assertEqual(d["request_messages"][0]["content"],
                         "Is the MacBook Air deal live?")

    def test_tool_result_is_summarized_with_size(self):
        d = aipc_observer.request_detail_metadata(self._agentic_payload())
        tool = next(m for m in d["request_messages"] if m["role"] == "tool")
        self.assertIn("5000 chars", tool["content"])       # size annotation
        self.assertLess(len(tool["content"]), 400,          # not the full 5000
                        "tool result must be a bounded preview")

    def test_user_message_image_parts_are_stubbed(self):
        d = aipc_observer.request_detail_metadata({"messages": [
            {"role": "user", "content": [
                {"type": "text", "text": "What is in this picture?"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA…"}},
            ]},
        ]})
        c = d["request_messages"][0]["content"]
        self.assertIn("What is in this picture?", c)
        self.assertIn("[image]", c)
        self.assertNotIn("base64", c)

    def test_summary_skips_markdown_header_boilerplate(self):
        # Agent system prompts often open with "# Tools" / a <tools> block; the
        # summary should reach the first line that actually describes the task.
        d = aipc_observer.request_detail_metadata({"messages": [
            {"role": "system", "content": "# Tools\n<tools>…</tools>\n"
                                          "You watch RTX prices and alert on drops."},
            {"role": "user", "content": "status?"}]})
        s = d["request_session_summary"]
        self.assertIn("watch RTX prices", s)
        self.assertNotIn("# Tools", s)

    def test_summary_without_system_falls_back_to_first_user(self):
        d = aipc_observer.request_detail_metadata({"messages": [
            {"role": "user", "content": "Just a bare question"}]})
        self.assertIn("Just a bare question", d["request_session_summary"])
        self.assertEqual([m["role"] for m in d["request_messages"]], ["user"])

    def test_response_detail_extracts_tool_calls(self):
        detail = aipc_observer.response_detail_metadata({
            "choices": [{
                "message": {
                    "tool_calls": [{
                        "type": "function",
                        "function": {"name": "search", "arguments": "{}"},
                    }]
                }
            }]
        })

        self.assertIn("search", detail["response_output"])


class LogSignalTests(unittest.TestCase):
    def setUp(self):
        self.state = aipc_observer.ObserverState()
        self.tracker = aipc_observer.RequestTracker(self.state)

    def test_warm_route_is_attached_to_next_launch_on_that_slot(self):
        self.tracker.process_line(
            "I slot get_available_slot: id  0 | task -1 | selected slot by LCP similarity, sim_best = 0.873 (> 0.100 thold), f_keep = 0.950"
        )
        self.tracker.process_line("I slot launch_slot_: id 0 | task 100 | processing task")
        req = self.tracker.active[100]
        self.assertEqual(req["slot_route"], "warm")
        self.assertAlmostEqual(req["route_similarity"], 0.873)

    def test_newer_llama_cpp_similarity_name_is_warm(self):
        self.tracker.process_line(
            "0.10.065.851 I slot       select: id  0 | task -1 | selected slot by LCP similarity, f_sim_best = 0.823 (> 0.100 thold), f_keep = 0.856"
        )
        self.tracker.process_line("I slot launch_slot_: id 0 | task 9 | processing task")
        req = self.tracker.active[9]
        self.assertEqual(req["slot_route"], "warm")
        self.assertAlmostEqual(req["route_similarity"], 0.823)

    def test_lru_route_is_cold(self):
        self.tracker.process_line(
            "I slot get_available_slot: id  1 | task 42 | selected slot by LRU, t_last = 1781130901"
        )
        self.tracker.process_line("I slot launch_slot_: id 1 | task 200 | processing task")
        req = self.tracker.active[200]
        self.assertEqual(req["slot_route"], "cold")
        self.assertIsNone(req["route_similarity"])

    def test_route_is_consumed_only_once(self):
        self.tracker.process_line(
            "I slot get_available_slot: id  0 | task -1 | selected slot by LCP similarity, sim_best = 0.873 (> 0.100 thold), f_keep = 0.950"
        )
        self.tracker.process_line("I slot launch_slot_: id 0 | task 100 | processing task")
        self.tracker.process_line("I slot launch_slot_: id 0 | task 101 | processing task")
        self.assertIsNone(self.tracker.active[101]["slot_route"])

    def test_route_for_one_slot_does_not_leak_to_another(self):
        self.tracker.process_line(
            "I slot get_available_slot: id  0 | task -1 | selected slot by LCP similarity, sim_best = 0.873 (> 0.100 thold), f_keep = 0.950"
        )
        self.tracker.process_line("I slot launch_slot_: id 1 | task 200 | processing task")
        self.assertIsNone(self.tracker.active[200]["slot_route"])

    def test_context_shift_counts_and_persists_to_completed_row(self):
        self.tracker.process_line("I slot launch_slot_: id 0 | task 100 | processing task")
        self.tracker.process_line(
            "W slot update_slots: id 0 | task 100 | slot context shift, n_keep = 1, n_left = 4094, n_discard = 2047"
        )
        self.tracker.process_line(
            "W slot update_slots: id 0 | task 100 | slot context shift, n_keep = 1, n_left = 4094, n_discard = 2047"
        )
        self.assertEqual(self.state.context_shift_count, 2)
        self.assertEqual(self.state.active_requests[100]["context_shifts"], 2)
        self.tracker.process_line(
            "I slot release: id 0 | task 100 | stop processing: n_tokens = 8192, truncated = 0"
        )
        self.assertEqual(list(self.state.requests)[0]["context_shifts"], 2)

    def test_context_shift_without_known_task_still_counts_globally(self):
        self.tracker.process_line(
            "W slot update_slots: id 0 | task 999 | slot context shift, n_keep = 1, n_left = 4094, n_discard = 2047"
        )
        self.assertEqual(self.state.context_shift_count, 1)

    def test_prefill_progress_updates_live_prompt_tps(self):
        self.tracker.process_line("I slot launch_slot_: id 0 | task 100 | processing task")
        self.state.enrich_active_from_slots([{
            "id_task": 100, "is_processing": True, "prompt_tokens": 10000,
            "processed_tokens": 4500, "cache_tokens": 0, "decoded": 0,
            "cache_hit_pct": 0.0,
        }])
        self.tracker.process_line(
            "I slot update_slots: id 0 | task 100 | prompt processing, n_tokens =   4680, progress = 0.45, t =   3.50 s / 1337.14 tokens per second"
        )
        live = self.state.active_requests[100]
        self.assertAlmostEqual(live["prompt_tps"], 1337.14)
        self.assertEqual(live["prefill_pct"], 45)
        self.assertEqual(live["phase"], "prefill")
        # Slot enrichment must survive the merge.
        self.assertEqual(live["cache_hit_pct"], 0.0)

    def test_update_active_request_ignores_unknown_task(self):
        self.state.update_active_request(123, {"prompt_tps": 1.0})
        self.assertNotIn(123, self.state.active_requests)


class InFlightRequestTests(unittest.TestCase):
    def setUp(self):
        self.state = aipc_observer.ObserverState()
        self.tracker = aipc_observer.RequestTracker(self.state)

    def test_launch_registers_active_request(self):
        self.tracker.process_line("I slot launch_slot_: id 0 | task 100 | processing task")
        self.assertIn(100, self.state.active_requests)
        self.assertEqual(self.state.active_requests[100]["status"], "processing")

    def test_finalize_removes_active_request(self):
        self.tracker.process_line("I slot launch_slot_: id 0 | task 100 | processing task")
        self.tracker.process_line(
            "I slot release: id 0 | task 100 | stop processing: n_tokens = 30, truncated = 0"
        )
        self.assertNotIn(100, self.state.active_requests)
        self.assertEqual(len(self.state.requests), 1)

    def test_cancel_removes_active_request(self):
        self.tracker.process_line("I slot launch_slot_: id 0 | task 100 | processing task")
        self.tracker.process_line("W srv stop: cancel task, id_task = 100")
        self.assertNotIn(100, self.state.active_requests)

    def test_enrich_updates_live_decode_progress(self):
        self.tracker.process_line("I slot launch_slot_: id 0 | task 100 | processing task")
        slots = [{
            "id_task": 100, "is_processing": True,
            "prompt_tokens": 6000, "decoded": 42, "kv_pct": 5.9, "cache_hit_pct": 0.0,
        }]
        self.state.enrich_active_from_slots(slots)
        req = self.state.active_requests[100]
        self.assertEqual(req["completion_tokens"], 42)
        self.assertEqual(req["prompt_tokens"], 6000)
        self.assertEqual(req["kv_pct"], 5.9)

    def test_enrich_drops_ghost_request_when_no_slot_processing(self):
        self.tracker.process_line("I slot launch_slot_: id 0 | task 100 | processing task")
        # Simulate a missed release: age the request past the prune window.
        self.state.active_requests[100]["start_time"] -= 100
        self.state.enrich_active_from_slots([{"id_task": 100, "is_processing": False}])
        self.assertNotIn(100, self.state.active_requests)

    def test_enrich_reports_prefill_phase_and_progress(self):
        self.tracker.process_line("I slot launch_slot_: id 0 | task 100 | processing task")
        slots = [{
            "id_task": 100, "is_processing": True, "prompt_tokens": 10000,
            "processed_tokens": 2500, "cache_tokens": 0, "decoded": 0,
        }]
        self.state.enrich_active_from_slots(slots)
        req = self.state.active_requests[100]
        self.assertEqual(req["phase"], "prefill")
        self.assertEqual(req["prefill_pct"], 25)
        self.assertEqual(req["completion_tokens"], 0)

    def test_prefill_progress_counts_cached_tokens(self):
        self.tracker.process_line("I slot launch_slot_: id 0 | task 100 | processing task")
        slots = [{
            "id_task": 100, "is_processing": True, "prompt_tokens": 10000,
            "processed_tokens": 1000, "cache_tokens": 4000, "decoded": 0,
        }]
        self.state.enrich_active_from_slots(slots)
        self.assertEqual(self.state.active_requests[100]["prefill_pct"], 50)

    def test_enrich_switches_to_generating_once_decoding(self):
        self.tracker.process_line("I slot launch_slot_: id 0 | task 100 | processing task")
        slots = [{
            "id_task": 100, "is_processing": True, "prompt_tokens": 10000,
            "processed_tokens": 10000, "cache_tokens": 0, "decoded": 7,
        }]
        self.state.enrich_active_from_slots(slots)
        req = self.state.active_requests[100]
        self.assertEqual(req["phase"], "generating")
        self.assertEqual(req["prefill_pct"], 100)
        self.assertEqual(req["completion_tokens"], 7)

    def test_enrich_keeps_brand_new_request_not_yet_in_slots(self):
        self.tracker.process_line("I slot launch_slot_: id 0 | task 100 | processing task")
        # Just launched; /slots hasn't picked it up yet -> must not be pruned.
        self.state.enrich_active_from_slots([])
        self.assertIn(100, self.state.active_requests)

    def test_prune_inactive_requests_drops_idle_slot_ghost(self):
        self.tracker.process_line("I slot launch_slot_: id 0 | task 100 | processing task")
        self.state.active_requests[100]["start_time"] -= 100
        self.state.set_slots([{"id_task": 100, "is_processing": False}])
        self.state.prune_inactive_requests()
        self.assertNotIn(100, self.state.active_requests)

    def test_prune_inactive_requests_keeps_processing_slot(self):
        self.tracker.process_line("I slot launch_slot_: id 0 | task 100 | processing task")
        self.state.active_requests[100]["start_time"] -= 100
        self.state.set_slots([{"id_task": 100, "is_processing": True}])
        self.state.prune_inactive_requests()
        self.assertIn(100, self.state.active_requests)


class VramOverlayTests(unittest.TestCase):
    def test_overlay_replaces_na_with_gddr6_temp(self):
        gpus = [
            {"index": 0, "mem_temp_c": -1},
            {"index": 1, "mem_temp_c": -1},
        ]
        aipc_observer.overlay_vram_temps(gpus, {0: 30, 1: 42})
        self.assertEqual(gpus[0]["mem_temp_c"], 30.0)
        self.assertEqual(gpus[1]["mem_temp_c"], 42.0)

    def test_overlay_leaves_gpus_without_a_reading_untouched(self):
        gpus = [{"index": 0, "mem_temp_c": -1}, {"index": 1, "mem_temp_c": -1}]
        aipc_observer.overlay_vram_temps(gpus, {0: 30})
        self.assertEqual(gpus[0]["mem_temp_c"], 30.0)
        self.assertEqual(gpus[1]["mem_temp_c"], -1)

    def test_set_vram_temps_copies_mapping(self):
        state = aipc_observer.ObserverState()
        src = {0: 31}
        state.set_vram_temps(src)
        src[0] = 99
        self.assertEqual(state.vram_temps, {0: 31})


class ModelInfoTests(unittest.TestCase):
    def test_variant_from_compose_path(self):
        path = (
            "/home/u/projects/club-3090/models/qwen3.6-27b/beellama/compose/"
            "single/beellama-q5ks-dflash/dflash.yml"
        )
        self.assertEqual(
            aipc_observer.variant_from_compose_path(path),
            "qwen3.6-27b/beellama/single/beellama-q5ks-dflash/dflash",
        )

    def test_variant_uses_first_of_multiple_config_files(self):
        path = (
            "/r/models/m/eng/compose/single/v/base.yml,"
            "/r/models/m/eng/compose/single/v/override.yml"
        )
        self.assertEqual(
            aipc_observer.variant_from_compose_path(path), "m/eng/single/v/base"
        )

    def test_variant_of_empty_path_is_none(self):
        self.assertIsNone(aipc_observer.variant_from_compose_path(""))

    def test_summarize_command_extracts_notable_flags(self):
        cmd = [
            "--host", "0.0.0.0", "--port", "8080", "-m", "/models/x.gguf",
            "--spec-type", "dflash", "--ctx-size", "102400", "-np", "1",
            "--cache-type-k", "q5_0", "--cache-type-v", "q4_1",
            "--flash-attn", "on", "--cache-ram", "0", "--reasoning", "off",
        ]
        flags = aipc_observer.summarize_command(cmd)
        self.assertEqual(flags["ctx_size"], "102400")
        self.assertEqual(flags["parallel"], "1")
        self.assertEqual(flags["cache_ram_mib"], "0")
        self.assertEqual(flags["kv_type_k"], "q5_0")
        self.assertEqual(flags["kv_type_v"], "q4_1")
        self.assertEqual(flags["spec_type"], "dflash")
        self.assertEqual(flags["flash_attn"], "on")
        self.assertEqual(flags["reasoning"], "off")

    def test_summarize_command_handles_empty(self):
        self.assertEqual(aipc_observer.summarize_command([]), {})
        self.assertEqual(aipc_observer.summarize_command(None), {})

    def test_parse_help_flags_extracts_aliases_and_continuations(self):
        help_text = """
usage: llama-server [options]

  -m, --model FNAME              model path
                                 loaded from disk
  -h,    --help, --usage                  print usage and exit
      --ctx-size N               size of the prompt context
      --metrics                  enable prometheus endpoint
"""
        flags = aipc_observer.parse_help_flags(help_text)
        self.assertEqual(flags["--model"]["description"],
                         "model path loaded from disk")
        self.assertEqual(flags["-m"]["aliases"], ["-m", "--model"])
        self.assertEqual(flags["--usage"]["description"],
                         "print usage and exit")
        self.assertEqual(flags["--ctx-size"]["description"],
                         "size of the prompt context")
        self.assertEqual(flags["--metrics"]["description"],
                         "enable prometheus endpoint")

    def test_command_guide_uses_help_and_marks_unknown_flags(self):
        help_index = aipc_observer.parse_help_flags(
            "  --ctx-size N    size of the prompt context\n"
            "  --metrics       enable prometheus endpoint\n"
        )
        guide = aipc_observer.command_guide(
            ["--ctx-size", "102400", "--metrics", "--fork-only", "x"],
            help_index,
        )
        self.assertEqual(guide[0]["flag"], "--ctx-size")
        self.assertEqual(guide[0]["value"], "102400")
        self.assertTrue(guide[0]["known"])
        self.assertEqual(guide[0]["description"], "size of the prompt context")
        self.assertIsNone(guide[1]["value"])
        self.assertTrue(guide[1]["known"])
        self.assertEqual(guide[2]["flag"], "--fork-only")
        self.assertEqual(guide[2]["value"], "x")
        self.assertFalse(guide[2]["known"])

    def test_command_guide_handles_equals_values(self):
        help_index = aipc_observer.parse_help_flags(
            "  --host HOST    ip address to listen on\n"
        )
        guide = aipc_observer.command_guide(["--host=0.0.0.0"], help_index)
        self.assertEqual(guide[0]["flag"], "--host")
        self.assertEqual(guide[0]["value"], "0.0.0.0")
        self.assertTrue(guide[0]["known"])

    def test_entrypoint_argv_handles_strings_and_lists(self):
        self.assertEqual(
            aipc_observer._entrypoint_argv('/app/server --mode serve'),
            ["/app/server", "--mode", "serve"],
        )
        self.assertEqual(
            aipc_observer._entrypoint_argv(["/app/server"]),
            ["/app/server"],
        )

    def test_snapshot_includes_model_and_repo_info(self):
        state = aipc_observer.ObserverState()
        state.set_model_info({"image": "img", "flags": {"ctx_size": "1"}})
        state.set_repo_info({"head": "abc", "behind": 2})
        snap = state.snapshot()
        self.assertEqual(snap["model_info"]["image"], "img")
        self.assertEqual(snap["repo_info"]["behind"], 2)

    def test_snapshot_includes_catalog_and_diff(self):
        state = aipc_observer.ObserverState()
        state.set_catalog({"variants": {"e/v": {"status": "production"}}})
        state.set_catalog_diff({"added": ["e/w"]})
        snap = state.snapshot()
        self.assertEqual(snap["catalog"]["variants"]["e/v"]["status"], "production")
        self.assertEqual(snap["catalog_diff"]["added"], ["e/w"])

    def test_snapshot_includes_installed_assets(self):
        state = aipc_observer.ObserverState()
        state.mark_assets_installed("eng/prod", {"weight_key": "m1:aq4"})
        snap = state.snapshot()
        self.assertEqual(
            snap["installed_assets"]["eng/prod"]["weight_key"],
            "m1:aq4",
        )


class CatalogDiffTests(unittest.TestCase):
    def _catalog(self, variants, defaults=None):
        return {"variants": variants, "defaults": defaults or {}}

    def test_identical_catalogs_have_no_changes(self):
        cat = self._catalog({"e/v": {"status": "production", "max_ctx": 1000}})
        diff = aipc_observer.diff_catalogs(cat, cat)
        self.assertFalse(aipc_observer.catalog_has_changes(diff))

    def test_added_and_removed_variants(self):
        local = self._catalog({"e/old": {"status": "production"}})
        upstream = self._catalog({"e/new": {"status": "caveats"}})
        diff = aipc_observer.diff_catalogs(local, upstream)
        self.assertEqual(diff["added"], ["e/new"])
        self.assertEqual(diff["removed"], ["e/old"])
        self.assertTrue(aipc_observer.catalog_has_changes(diff))

    def test_status_and_ctx_changes_are_reported_per_field(self):
        local = self._catalog({"e/v": {"status": "caveats", "max_ctx": 1000}})
        upstream = self._catalog({"e/v": {"status": "production", "max_ctx": 2000}})
        diff = aipc_observer.diff_catalogs(local, upstream)
        self.assertEqual(len(diff["changed"]), 1)
        fields = diff["changed"][0]["fields"]
        self.assertEqual(fields["status"], ["caveats", "production"])
        self.assertEqual(fields["max_ctx"], [1000, 2000])

    def test_status_note_change_alone_is_not_a_recommendation_change(self):
        local = self._catalog({"e/v": {"status": "production", "status_note": "a"}})
        upstream = self._catalog({"e/v": {"status": "production", "status_note": "b"}})
        diff = aipc_observer.diff_catalogs(local, upstream)
        self.assertFalse(aipc_observer.catalog_has_changes(diff))

    def test_default_changes_are_reported(self):
        local = self._catalog({}, {"m/e/single": "e/old"})
        upstream = self._catalog({}, {"m/e/single": "e/new"})
        diff = aipc_observer.diff_catalogs(local, upstream)
        self.assertEqual(diff["default_changes"]["m/e/single"], ["e/old", "e/new"])
        self.assertTrue(aipc_observer.catalog_has_changes(diff))


class AdhocVariantTests(unittest.TestCase):
    def _write(self, payload):
        fd, path = tempfile.mkstemp(suffix=".json")
        with os.fdopen(fd, "w") as f:
            f.write(payload if isinstance(payload, str) else json.dumps(payload))
        self.addCleanup(os.unlink, path)
        return path

    def _entry(self, **over):
        entry = {
            "model": "qwen3.8-27b", "engine": "vllm",
            "workload": "long-ctx-single", "status": "experimental",
            "status_note": "ad-hoc", "max_ctx": 262144,
            "compose_path": "/etc/aipc-observer-adhoc/q38.yml",
            "default_port": 8020, "kv_format": "int8_per_token_head", "tp": 2,
            "weights_path": "/home/graywzc/models/hf/qwen3.8-27b-fp8",
        }
        entry.update(over)
        return entry

    def test_missing_file_yields_no_variants(self):
        got = aipc_observer.load_adhoc_variants("/nonexistent/adhoc.json")
        self.assertEqual(got, {})

    def test_malformed_json_yields_no_variants(self):
        path = self._write("{not json")
        self.assertEqual(aipc_observer.load_adhoc_variants(path), {})

    def test_valid_entry_is_loaded_and_marked_adhoc(self):
        path = self._write({"variants": {"vllm/q38": self._entry()}})
        got = aipc_observer.load_adhoc_variants(path)
        self.assertIn("vllm/q38", got)
        entry = got["vllm/q38"]
        self.assertTrue(entry["adhoc"])
        self.assertEqual(entry["model"], "qwen3.8-27b")
        self.assertEqual(entry["default_port"], 8020)
        self.assertEqual(entry["compose_path"],
                         "/etc/aipc-observer-adhoc/q38.yml")
        self.assertEqual(entry["weights_path"],
                         "/home/graywzc/models/hf/qwen3.8-27b-fp8")

    def test_relative_compose_path_is_rejected(self):
        path = self._write({"variants": {
            "vllm/q38": self._entry(compose_path="models/q38/compose.yml")}})
        self.assertEqual(aipc_observer.load_adhoc_variants(path), {})

    def test_status_is_forced_to_experimental(self):
        path = self._write({"variants": {
            "vllm/q38": self._entry(status="production")}})
        got = aipc_observer.load_adhoc_variants(path)
        self.assertEqual(got["vllm/q38"]["status"], "experimental")

    def test_topology_derived_from_tp_when_absent(self):
        path = self._write({"variants": {
            "a": self._entry(tp=1), "b": self._entry(tp=2),
            "c": self._entry(tp=4)}})
        got = aipc_observer.load_adhoc_variants(path)
        self.assertEqual(got["a"]["topology"], "single")
        self.assertEqual(got["b"]["topology"], "dual")
        self.assertEqual(got["c"]["topology"], "multi4")

    def test_explicit_topology_wins_over_tp(self):
        path = self._write({"variants": {
            "a": self._entry(tp=2, topology="single")}})
        got = aipc_observer.load_adhoc_variants(path)
        self.assertEqual(got["a"]["topology"], "single")

    def test_relative_weights_path_is_dropped_not_the_entry(self):
        path = self._write({"variants": {
            "vllm/q38": self._entry(weights_path="models/hf/q38")}})
        with mock.patch("sys.stderr", new_callable=io.StringIO) as err:
            got = aipc_observer.load_adhoc_variants(path)
        self.assertIn("vllm/q38", got)
        self.assertIsNone(got["vllm/q38"]["weights_path"])
        self.assertIn("weights_path", err.getvalue())
        self.assertIn("vllm/q38", err.getvalue())

    def test_missing_weights_path_stays_none_without_warning(self):
        path = self._write({"variants": {
            "vllm/q38": self._entry(weights_path=None)}})
        with mock.patch("sys.stderr", new_callable=io.StringIO) as err:
            got = aipc_observer.load_adhoc_variants(path)
        self.assertIsNone(got["vllm/q38"]["weights_path"])
        self.assertEqual(err.getvalue(), "")

    def test_unrecognized_key_is_warned_about(self):
        path = self._write({"variants": {
            "vllm/q38": self._entry(typoed_field="oops")}})
        with mock.patch("sys.stderr", new_callable=io.StringIO) as err:
            got = aipc_observer.load_adhoc_variants(path)
        self.assertIn("vllm/q38", got)
        self.assertIn("typoed_field", err.getvalue())
        self.assertIn("vllm/q38", err.getvalue())

    def test_known_keys_produce_no_warning(self):
        path = self._write({"variants": {"vllm/q38": self._entry()}})
        with mock.patch("sys.stderr", new_callable=io.StringIO) as err:
            aipc_observer.load_adhoc_variants(path)
        self.assertEqual(err.getvalue(), "")

    def test_invalid_topology_warns_and_falls_back_to_tp(self):
        path = self._write({"variants": {
            "vllm/q38": self._entry(tp=2, topology="Dual")}})
        with mock.patch("sys.stderr", new_callable=io.StringIO) as err:
            got = aipc_observer.load_adhoc_variants(path)
        self.assertEqual(got["vllm/q38"]["topology"], "dual")
        self.assertIn("topology", err.getvalue())
        self.assertIn("vllm/q38", err.getvalue())

    def test_merge_adds_new_key(self):
        catalog = {"variants": {"vllm/dual": {"status": "production"}}}
        aipc_observer.merge_adhoc_variants(
            catalog, {"vllm/q38": {"adhoc": True, "model": "qwen3.8-27b"}})
        self.assertIn("vllm/q38", catalog["variants"])
        self.assertIn("vllm/dual", catalog["variants"])

    def test_registry_key_is_never_shadowed(self):
        catalog = {"variants": {"vllm/q38": {"status": "production",
                                             "model": "from-registry"}}}
        aipc_observer.merge_adhoc_variants(
            catalog, {"vllm/q38": {"adhoc": True, "model": "from-sidecar"}})
        self.assertEqual(catalog["variants"]["vllm/q38"]["model"],
                         "from-registry")
        self.assertNotIn("adhoc", catalog["variants"]["vllm/q38"])

    def test_merge_skips_errored_catalog(self):
        catalog = {"error": "boom"}
        aipc_observer.merge_adhoc_variants(catalog, {"vllm/q38": {"adhoc": True}})
        self.assertNotIn("variants", catalog)


class AdhocRefreshCatalogTests(unittest.TestCase):
    def setUp(self):
        self.state = aipc_observer.ObserverState()
        self.adhoc = {"vllm/q38": {
            "model": "qwen3.8-27b", "status": "experimental", "adhoc": True,
            "compose_path": "/etc/aipc-observer-adhoc/q38.yml", "tp": 2,
            "topology": "dual", "weights_path": None}}

    def _refresh(self, local, upstream=None, info=None):
        cache = {}
        calls = []

        def fake_extract(repo, ref="HEAD"):
            calls.append(ref)
            return local if ref == "HEAD" else (upstream or {"variants": {}})

        info = info or {"head": "sha1"}
        with mock.patch.object(aipc_observer, "extract_catalog", fake_extract), \
             mock.patch.object(aipc_observer, "detect_installed_assets",
                               lambda *a, **k: {}):
            aipc_observer.refresh_catalog(
                "/repo", info, cache, observer_state=self.state,
                adhoc_loader=lambda: dict(self.adhoc))
        return cache

    def test_adhoc_entry_appears_in_catalog(self):
        self._refresh({"variants": {"vllm/dual": {"status": "production"}}})
        variants = self.state.catalog["variants"]
        self.assertIn("vllm/q38", variants)
        self.assertIn("vllm/dual", variants)

    def test_adhoc_entry_is_not_written_into_the_sha_cache(self):
        cache = self._refresh(
            {"variants": {"vllm/dual": {"status": "production"}}})
        self.assertNotIn("vllm/q38", cache["sha1"]["variants"])

    def test_adhoc_entry_is_absent_from_the_upstream_diff(self):
        self._refresh(
            {"variants": {"vllm/dual": {"status": "production"}}},
            upstream={"variants": {"vllm/dual": {"status": "production"}}},
            info={"head": "sha1", "behind": 1, "upstream_sha": "sha2"},
        )
        diff = self.state.catalog_diff
        self.assertFalse(aipc_observer.catalog_has_changes(diff))

    def test_errored_catalog_is_passed_through_untouched(self):
        self._refresh({"error": "git show failed"})
        self.assertEqual(self.state.catalog.get("error"), "git show failed")
        self.assertNotIn("variants", self.state.catalog)


class AdhocInstalledAssetsTests(unittest.TestCase):
    def _catalog(self, weights_path):
        return {"variants": {"vllm/q38": {
            "model": "qwen3.8-27b", "adhoc": True, "weights_path": weights_path,
            "compose_path": "/etc/aipc-observer-adhoc/q38.yml"}}}

    def test_adhoc_weights_on_disk_report_installed(self):
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "model.safetensors"), "w") as f:
                f.write("x")
            got = aipc_observer.detect_installed_assets(
                "/repo", self._catalog(d), {})
        self.assertIn("vllm/q38", got)
        self.assertEqual(got["vllm/q38"]["source"], "adhoc")

    def test_adhoc_weights_missing_report_not_installed(self):
        got = aipc_observer.detect_installed_assets(
            "/repo", self._catalog("/nonexistent/weights"), {})
        self.assertNotIn("vllm/q38", got)

    def test_adhoc_without_weights_path_is_skipped(self):
        got = aipc_observer.detect_installed_assets(
            "/repo", self._catalog(None), {})
        self.assertNotIn("vllm/q38", got)


class AssertInstallableTests(unittest.TestCase):
    def test_registry_variant_is_installable(self):
        catalog = {"variants": {"vllm/dual": {"status": "production"}}}
        entry = aipc_observer.assert_installable("vllm/dual", catalog)
        self.assertEqual(entry["status"], "production")

    def test_adhoc_variant_is_refused(self):
        catalog = {"variants": {"vllm/q38": {"adhoc": True,
                                             "status": "experimental"}}}
        with self.assertRaises(ValueError) as ctx:
            aipc_observer.assert_installable("vllm/q38", catalog)
        self.assertIn("ad-hoc", str(ctx.exception))

    def test_unknown_variant_is_refused(self):
        with self.assertRaises(ValueError):
            aipc_observer.assert_installable("vllm/nope", {"variants": {}})


class RepoInfoTests(unittest.TestCase):
    """collect_repo_info against real temporary git repos."""

    def setUp(self):
        import tempfile

        self.tmp = tempfile.TemporaryDirectory()
        self.origin = f"{self.tmp.name}/origin"
        self.clone = f"{self.tmp.name}/clone"
        self._git_in(self.tmp.name, "init", "-q", "-b", "main", self.origin)
        self._commit(self.origin, "first commit")
        self._git_in(self.tmp.name, "clone", "-q", self.origin, self.clone)

    def tearDown(self):
        self.tmp.cleanup()

    def _git_in(self, cwd, *args):
        import subprocess

        subprocess.run(
            ["git", *args], cwd=cwd, check=True, capture_output=True, text=True
        )

    def _commit(self, repo, message):
        self._git_in(repo, "-c", "user.email=t@t", "-c", "user.name=t",
                     "commit", "-q", "--allow-empty", "-m", message)

    def test_up_to_date_clone_reports_zero_behind(self):
        info = aipc_observer.collect_repo_info(self.clone, fetch=True)
        self.assertNotIn("error", info)
        self.assertEqual(info["branch"], "main")
        self.assertEqual(info["behind"], 0)
        self.assertEqual(info["head_subject"], "first commit")

    def test_behind_clone_reports_count_and_subjects(self):
        self._commit(self.origin, "upstream change A")
        self._commit(self.origin, "upstream change B")
        info = aipc_observer.collect_repo_info(self.clone, fetch=True)
        self.assertEqual(info["behind"], 2)
        self.assertEqual(len(info["upstream_commits"]), 2)
        self.assertIn("upstream change B", info["upstream_commits"][0])

    def test_missing_repo_reports_error(self):
        info = aipc_observer.collect_repo_info(f"{self.tmp.name}/nope", fetch=False)
        self.assertIn("error", info)
        self.assertNotIn("head", info)


REGISTRY_V1 = '''
COMPOSE_REGISTRY = {
    "eng/var-a": {
        "model": "m1", "engine": "eng-local", "workload": "fast-chat",
        "status": "caveats", "status_note": "works with limits",
        "max_ctx": 1000, "compose_path": "models/m1/eng/compose/single/q/a.yml",
        "default_port": 8060, "kv_format": "q5_0", "tp": 1,
    },
}
DEFAULTS = {("m1", "eng", "single"): "eng/var-a"}
'''

REGISTRY_V2 = '''
COMPOSE_REGISTRY = {
    "eng/var-a": {
        "model": "m1", "engine": "eng-local", "workload": "fast-chat",
        "status": "production", "status_note": "now validated",
        "max_ctx": 2000, "compose_path": "models/m1/eng/compose/single/q/a.yml",
        "default_port": 8060, "kv_format": "q5_0", "tp": 1,
    },
    "eng/var-b": {
        "model": "m1", "engine": "eng-local", "workload": "tool-heavy",
        "status": "caveats", "status_note": "new variant",
        "max_ctx": 4000, "compose_path": "models/m1/eng/compose/single/q/b.yml",
        "default_port": 8060, "kv_format": "q8_0", "tp": 1,
    },
}
DEFAULTS = {("m1", "eng", "single"): "eng/var-b"}
'''

# The shape club-3090's registry took on 2026-08-23: a loader module whose rows
# live in a sibling data file, resolved through __file__ at import time.
REGISTRY_DATA_MODULE = '''
import json
from pathlib import Path

_HERE = Path(__file__).resolve().parent
# parents[3] is the repo root — the module derives it, so the extraction has to
# preserve the scripts/lib/profiles nesting, not just drop the file somewhere.
REPO_ROOT = Path(__file__).resolve().parents[3]
_DATA = json.loads((_HERE / "registry.json").read_text())
COMPOSE_REGISTRY = _DATA["entries"]
DEFAULTS = {tuple(k.split("/")): v for k, v in _DATA["defaults"].items()}
'''

REGISTRY_DATA_FILE = '''
{"entries": {"eng/var-a": {"model": "m1", "engine": "eng-local",
  "workload": "fast-chat", "status": "production", "status_note": "from yaml",
  "max_ctx": 1000, "compose_path": "models/m1/eng/compose/single/q/a.yml",
  "default_port": 8060, "kv_format": "q5_0", "tp": 1}},
 "defaults": {"m1/eng/single": "eng/var-a"}}
'''

DUAL_CARD_DOC = '''
| What you're doing | Compose | Max ctx | Narr / Code TPS | VRAM per card | Why |
|---|---|---|---|---|---|
| General default | [`a.yml`](../models/m1/eng/compose/single/q/a.yml) (`eng/var-a`) | **1K** | **10 / 20** | ~1 / 2 GB | Good default for tests. |
'''


# The shape club-3090's docs/DUAL_CARD.md ships today: a per-topology table
# that leads with Slug/Weights/KV, and a per-model table with different columns
# again. Neither puts "Max ctx" where the old "What you're doing | Compose"
# table did.
DUAL_CARD_DOC_CURRENT = '''
## Dual-3090

| Slug | Weights | KV | Max ctx | Narr / Code TPS | Port | State |
|---|---|---|--:|---|--:|---|
| `eng/var-a` ⭐ | official FP8 | fp8 e4m3 | 262144 | **67.4 / 85.8** | 8091 | 🧪 needs `--force` |
| `eng/var-b` | unsloth Q8_K_XL | q8_0 | 131072 | — | 8087 | 🐣 `--force` |

## Other models

| Model | Slug | Max ctx | Port | Notes |
|---|---|--:|--:|---|
| **M2** | `eng/var-c` | 224K | 8032 | Dual-only on 24 GB. |
'''


class DualCardDocTests(unittest.TestCase):
    """Doc cells are located by header name, not column position."""

    def rows_by_compose(self, markdown):
        return {
            r["compose"]: r for r in aipc_observer._dual_card_rows(markdown)
        }

    def test_current_upstream_table_shape(self):
        rows = self.rows_by_compose(DUAL_CARD_DOC_CURRENT)
        a = rows["eng/var-a ⭐"]
        self.assertEqual(a["max_ctx_doc"], "262144")
        self.assertEqual(a["tps"], "67.4 / 85.8")
        # No "What you're doing"/"Why" column in this table: empty, so the UI
        # falls back to the registry's workload and status_note.
        self.assertEqual(a["workload_label"], "")
        self.assertEqual(a["why"], "")
        self.assertEqual(rows["eng/var-b"]["max_ctx_doc"], "131072")

    def test_second_table_remaps_columns(self):
        rows = self.rows_by_compose(DUAL_CARD_DOC_CURRENT)
        c = rows["eng/var-c"]
        self.assertEqual(c["max_ctx_doc"], "224K")
        self.assertEqual(c["why"], "Dual-only on 24 GB.")

    def test_legacy_table_shape_still_parses(self):
        rows = aipc_observer._dual_card_rows(DUAL_CARD_DOC)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["max_ctx_doc"], "1K")
        self.assertEqual(rows[0]["tps"], "10 / 20")
        self.assertEqual(rows[0]["workload_label"], "General default")

    def test_header_rows_are_never_emitted_as_data(self):
        for row in aipc_observer._dual_card_rows(DUAL_CARD_DOC_CURRENT):
            self.assertNotEqual(row["max_ctx_doc"].lower(), "max ctx")

    def test_unrecognized_table_is_skipped_not_misread(self):
        doc = DUAL_CARD_DOC_CURRENT + """
| Alpha | Beta | Gamma |
|---|---|---|
| one | two | three |
"""
        composes = set(self.rows_by_compose(doc))
        self.assertNotIn("one", composes)
        self.assertIn("eng/var-c", composes)


class CatalogExtractTests(unittest.TestCase):
    """extract_catalog/refresh_catalog against real temporary git repos."""

    def setUp(self):
        import os
        import tempfile

        self.tmp = tempfile.TemporaryDirectory()
        self.origin = f"{self.tmp.name}/origin"
        self.clone = f"{self.tmp.name}/clone"
        self._git_in(self.tmp.name, "init", "-q", "-b", "main", self.origin)
        self._write_registry(self.origin, REGISTRY_V1)
        self._write_dual_card_doc(self.origin)
        self._commit(self.origin, "registry v1")
        self._git_in(self.tmp.name, "clone", "-q", self.origin, self.clone)
        self._write_registry(self.origin, REGISTRY_V2)
        self._write_dual_card_doc(self.origin)
        self._commit(self.origin, "registry v2")

    def tearDown(self):
        self.tmp.cleanup()

    def _git_in(self, cwd, *args):
        import subprocess

        subprocess.run(
            ["git", *args], cwd=cwd, check=True, capture_output=True, text=True
        )

    def _commit(self, repo, message):
        self._git_in(repo, "add", "-A")
        self._git_in(repo, "-c", "user.email=t@t", "-c", "user.name=t",
                     "commit", "-q", "-m", message)

    def _write_registry(self, repo, content):
        import os

        path = os.path.join(repo, aipc_observer.REGISTRY_MODULE_PATH)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            f.write(content)

    def _write_dual_card_doc(self, repo):
        import os

        path = os.path.join(repo, aipc_observer.DUAL_CARD_DOC_PATH)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            f.write(DUAL_CARD_DOC)

    def test_extracts_variants_and_tuple_defaults_at_head(self):
        cat = aipc_observer.extract_catalog(self.clone, "HEAD")
        self.assertNotIn("error", cat)
        self.assertEqual(cat["variants"]["eng/var-a"]["status"], "caveats")
        self.assertEqual(cat["variants"]["eng/var-a"]["max_ctx"], 1000)
        self.assertEqual(cat["defaults"]["m1/eng/single"], "eng/var-a")
        doc = cat["variants"]["eng/var-a"]["doc"]
        self.assertEqual(doc["max_ctx_doc"], "1K")
        self.assertEqual(doc["tps"], "10 / 20")
        self.assertIn("Good default", doc["why"])

    def test_extracts_upstream_ref_after_fetch(self):
        self._git_in(self.clone, "fetch", "-q")
        cat = aipc_observer.extract_catalog(self.clone, "@{upstream}")
        self.assertNotIn("error", cat)
        self.assertEqual(cat["variants"]["eng/var-a"]["status"], "production")
        self.assertIn("eng/var-b", cat["variants"])

    def test_registry_loading_sibling_data_via_file_attr(self):
        """A registry module is allowed to read data next to itself.

        club-3090 moved its slug rows into a data file loaded through
        Path(__file__); extraction has to materialize that neighbour too, or
        every catalog read dies with "name '__file__' is not defined".
        """
        import os

        repo = os.path.join(self.tmp.name, "datarepo")
        self._git_in(self.tmp.name, "init", "-q", "-b", "main", repo)
        self._write_registry(repo, REGISTRY_DATA_MODULE)
        sibling = os.path.join(
            repo,
            os.path.dirname(aipc_observer.REGISTRY_MODULE_PATH),
            "registry.json",
        )
        with open(sibling, "w") as f:
            f.write(REGISTRY_DATA_FILE)
        self._commit(repo, "data-driven registry")

        cat = aipc_observer.extract_catalog(repo, "HEAD")
        self.assertNotIn("error", cat)
        self.assertEqual(cat["variants"]["eng/var-a"]["status_note"], "from yaml")
        self.assertEqual(cat["defaults"]["m1/eng/single"], "eng/var-a")

    def test_missing_registry_reports_error(self):
        cat = aipc_observer.extract_catalog(self.tmp.name, "HEAD")
        self.assertIn("error", cat)

    def test_refresh_catalog_sets_state_and_upstream_diff(self):
        obs = aipc_observer.ObserverState()
        info = aipc_observer.collect_repo_info(self.clone, fetch=True)
        self.assertEqual(info["behind"], 1)
        cache = {}
        aipc_observer.refresh_catalog(self.clone, info, cache, observer_state=obs)
        self.assertEqual(obs.catalog["variants"]["eng/var-a"]["status"], "caveats")
        diff = obs.catalog_diff
        self.assertEqual(diff["added"], ["eng/var-b"])
        changed = {c["key"]: c["fields"] for c in diff["changed"]}
        self.assertEqual(changed["eng/var-a"]["status"], ["caveats", "production"])
        self.assertEqual(
            diff["default_changes"]["m1/eng/single"], ["eng/var-a", "eng/var-b"]
        )
        # Both refs are now cached; a second refresh must not re-extract.
        self.assertEqual(len(cache), 2)

    def test_refresh_catalog_clears_diff_when_up_to_date(self):
        self._git_in(self.clone, "pull", "-q")
        obs = aipc_observer.ObserverState()
        obs.set_catalog_diff({"added": ["stale"]})
        info = aipc_observer.collect_repo_info(self.clone, fetch=True)
        aipc_observer.refresh_catalog(self.clone, info, {}, observer_state=obs)
        self.assertEqual(obs.catalog["variants"]["eng/var-a"]["status"], "production")
        self.assertEqual(obs.catalog_diff, {})


class PresetTests(unittest.TestCase):
    def test_appends_missing_flags(self):
        argv = aipc_observer.apply_preset_to_command(
            ["--host", "0.0.0.0"], [("--metrics", None), ("--log-verbosity", "4")]
        )
        self.assertEqual(
            argv, ["--host", "0.0.0.0", "--metrics", "--log-verbosity", "4"]
        )

    def test_replaces_existing_flag_value(self):
        argv = aipc_observer.apply_preset_to_command(
            ["--cache-ram", "0", "--port", "8080"], [("--cache-ram", "8192")]
        )
        self.assertEqual(argv, ["--cache-ram", "8192", "--port", "8080"])

    def test_boolean_flag_is_not_duplicated(self):
        argv = aipc_observer.apply_preset_to_command(
            ["--metrics"], [("--metrics", None)]
        )
        self.assertEqual(argv, ["--metrics"])

    def test_replaces_existing_alias_value(self):
        argv = aipc_observer.apply_preset_to_command(
            ["-lv", "4"], [("--log-verbosity", "5")]
        )
        self.assertEqual(argv, ["-lv", "5"])

    def test_original_command_is_not_mutated(self):
        cmd = ["--cache-ram", "0"]
        aipc_observer.apply_preset_to_command(cmd, [("--cache-ram", "8192")])
        self.assertEqual(cmd, ["--cache-ram", "0"])

    def test_known_presets(self):
        self.assertEqual(
            set(aipc_observer.INSIGHT_PRESETS),
            {"baseline", "debug"},
        )
        self.assertEqual(aipc_observer.INSIGHT_PRESETS["baseline"], [])
        self.assertIn(
            ("--log-verbosity", "5"), aipc_observer.INSIGHT_PRESETS["debug"]
        )

    def test_infers_baseline_when_no_managed_flags_are_present(self):
        self.assertEqual(
            aipc_observer.infer_insight_preset(
                ["--host", "0.0.0.0", "--cache-type-k", "q5_0"]
            ),
            "baseline",
        )

    def test_infers_debug_ignoring_cache_from_live_command(self):
        cmd = [
            "--host", "0.0.0.0", "--metrics", "--props", "--log-verbosity",
            "5", "--log-timestamps", "--cache-ram", "8192",
        ]
        self.assertEqual(aipc_observer.infer_insight_preset(cmd), "debug")

    def test_infers_debug_before_cache(self):
        cmd = [
            "--metrics", "--props", "--log-verbosity", "5",
            "--log-timestamps", "--cache-ram", "8192",
        ]
        self.assertEqual(aipc_observer.infer_insight_preset(cmd), "debug")

    def test_infers_debug_from_live_alias_command(self):
        cmd = [
            "--host", "0.0.0.0", "--cache-ram", "8192", "--metrics",
            "--props", "-lv", "5", "--log-timestamps",
        ]
        self.assertEqual(aipc_observer.infer_insight_preset(cmd), "debug")

    def test_infers_baseline_with_disabled_cache_ram(self):
        cmd = ["--host", "0.0.0.0", "--cache-ram", "0", "--reasoning", "off"]
        self.assertEqual(aipc_observer.infer_insight_preset(cmd), "baseline")

    def test_infers_custom_for_partial_managed_flags(self):
        cmd = ["--metrics", "--log-verbosity", "2"]
        self.assertEqual(aipc_observer.infer_insight_preset(cmd), "custom")

    def test_infers_equals_style_values(self):
        cmd = [
            "--metrics", "--props", "--log-verbosity=5",
            "--log-timestamps", "--cache-ram=8192",
        ]
        self.assertEqual(aipc_observer.infer_insight_preset(cmd), "debug")

    def test_infers_vllm_baseline_without_request_logs(self):
        self.assertEqual(
            aipc_observer.infer_insight_preset(
                ["vllm", "serve", "model"], engine="vllm"
            ),
            "baseline",
        )

    def test_infers_vllm_debug_from_request_logs(self):
        self.assertEqual(
            aipc_observer.infer_insight_preset(
                ["--enable-log-requests", "--enable-log-outputs"],
                engine="vllm",
            ),
            "debug",
        )

    def test_infers_vllm_debug_from_logging_env(self):
        self.assertEqual(
            aipc_observer.infer_insight_preset(
                ["--enable-log-requests", "--enable-log-outputs"],
                engine="vllm",
                env={"VLLM_LOGGING_LEVEL": "debug"},
            ),
            "debug",
        )

    def test_build_compose_override_shape(self):
        ov = aipc_observer.build_compose_override("svc", ["--a", "1"])
        svc = ov["services"]["svc"]
        self.assertEqual(svc["command"], ["--a", "1"])
        self.assertNotIn("image", svc)

    def test_override_always_caps_log_growth(self):
        for ov in (
            aipc_observer.build_compose_override("svc", ["--a"]),
            aipc_observer.build_compose_override("svc", None, image="img:1"),
        ):
            logging = ov["services"]["svc"]["logging"]
            self.assertEqual(logging["driver"], "json-file")
            self.assertEqual(
                logging["options"]["max-size"], aipc_observer.LOG_ROTATE_MAX_SIZE
            )
            self.assertEqual(
                logging["options"]["max-file"], aipc_observer.LOG_ROTATE_MAX_FILE
            )


class RestartGuardTests(unittest.TestCase):
    def test_blocks_when_requests_in_flight(self):
        st = aipc_observer.ObserverState()
        st.active_requests[1] = {"task_id": 1}
        with self.assertRaises(RuntimeError):
            aipc_observer.check_restart_allowed(st)

    def test_force_overrides_in_flight_guard(self):
        st = aipc_observer.ObserverState()
        st.active_requests[1] = {"task_id": 1}
        aipc_observer.check_restart_allowed(st, force=True)

    def test_allows_when_idle(self):
        aipc_observer.check_restart_allowed(aipc_observer.ObserverState())

    def test_prunes_idle_ghost_before_blocking(self):
        st = aipc_observer.ObserverState()
        st.active_requests[1] = {"task_id": 1, "start_time": time.time() - 100}
        st.set_slots([{"id_task": 1, "is_processing": False}])
        aipc_observer.check_restart_allowed(st)
        self.assertEqual(st.active_requests, {})


class FakeRunner:
    def __init__(self, config_json=""):
        self.calls = []
        self.config_json = config_json

    def __call__(self, cmd, env=None, cwd=None, timeout=600, input_text=None):
        self.calls.append({"cmd": list(cmd), "env": dict(env or {}), "cwd": cwd})
        if "config" in cmd:
            return self.config_json
        return ""


MODEL_INFO = {
    "container": "beellama-qwen36-27b",
    "image": "ghcr.io/anbeeld/beellama.cpp:server-cuda-v0.3.0",
    "compose_file": "/repo/models/m/eng/compose/single/q/dflash.yml",
    "service": "svc",
    "working_dir": "/repo/models/m/eng/compose/single/q",
    "command": ["--ctx-size", "102400"],
    "variant": "m/eng/single/q/dflash",
    "project": "q",
    "host_port": "8020",
    "model_dir": "/home/u/models",
    "gpu_ids": "0",
}

CONFIG_JSON = (
    '{"services": {"svc": {"command": '
    '["--host", "0.0.0.0", "--ctx-size", "102400", "--cache-ram", "0"], '
    '"image": "ghcr.io/anbeeld/beellama.cpp:server-cuda-v0.3.0"}}}'
)


class RestartModelTests(unittest.TestCase):
    def setUp(self):
        import tempfile

        tmp = tempfile.NamedTemporaryFile(suffix=".yml", delete=False)
        tmp.close()
        self.override_path = tmp.name
        self.logging_config_path = tempfile.mktemp(suffix=".json")
        self.runner = FakeRunner(CONFIG_JSON)

    def tearDown(self):
        import os

        os.unlink(self.override_path)
        if os.path.exists(self.logging_config_path):
            os.unlink(self.logging_config_path)

    def _restart(self, preset, model_info=None, cache_ram=None):
        return aipc_observer.restart_model(
            preset,
            model_info=dict(MODEL_INFO) if model_info is None else model_info,
            runner=self.runner,
            cache_ram=cache_ram,
            override_path=self.override_path,
            logging_config_path=self.logging_config_path,
        )

    def test_debug_with_cache_resolves_baseline_then_ups_with_override(self):
        import json

        result = self._restart("debug")
        self.assertTrue(result["restarted"])
        self.assertTrue(result["cache_ram"])
        self.assertEqual(len(self.runner.calls), 2)
        config_call, up_call = self.runner.calls
        self.assertIn("config", config_call["cmd"])
        self.assertEqual(
            up_call["cmd"],
            ["docker", "compose", "-f", MODEL_INFO["compose_file"],
             "-f", self.override_path, "up", "-d", "--remove-orphans"],
        )
        with open(self.override_path) as f:
            override = json.load(f)
        svc = override["services"]["svc"]
        argv = svc["command"]
        self.assertIn("--metrics", argv)
        self.assertEqual(argv[argv.index("--log-verbosity") + 1], "5")
        self.assertEqual(argv[argv.index("--cache-ram") + 1], "8192")
        # Built on the compose baseline, not the running command.
        self.assertIn("--host", argv)
        # The running image is pinned so a restart can't switch images.
        self.assertEqual(svc["image"], MODEL_INFO["image"])
        self.assertEqual(svc["logging"]["driver"], "json-file")
        self.assertEqual(
            svc["logging"]["options"]["max-size"],
            aipc_observer.LOG_ROTATE_MAX_SIZE,
        )
        self.assertEqual(
            svc["logging"]["options"]["max-file"],
            aipc_observer.LOG_ROTATE_MAX_FILE,
        )

    def test_debug_without_cache_leaves_cache_disabled(self):
        import json

        self._restart("debug", cache_ram=False)
        with open(self.override_path) as f:
            argv = json.load(f)["services"]["svc"]["command"]
        self.assertIn("--metrics", argv)
        self.assertEqual(argv[argv.index("--cache-ram") + 1], "0")

    def test_compose_env_reproduces_boot_substitutions(self):
        self._restart("debug")
        env = self.runner.calls[-1]["env"]
        self.assertEqual(env["PORT"], "8020")
        self.assertEqual(env["ESTATE_PORT"], "8020")
        self.assertEqual(env["MODEL_DIR"], "/home/u/models")
        self.assertEqual(env["ESTATE_CONTAINER"], "beellama-qwen36-27b")
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "0")

    def test_baseline_skips_config_but_still_pins_image(self):
        import json

        self._restart("baseline")
        self.assertEqual(len(self.runner.calls), 1)
        self.assertEqual(
            self.runner.calls[0]["cmd"],
            ["docker", "compose", "-f", MODEL_INFO["compose_file"],
             "-f", self.override_path, "up", "-d", "--remove-orphans"],
        )
        with open(self.override_path) as f:
            svc = json.load(f)["services"]["svc"]
        self.assertEqual(svc["image"], MODEL_INFO["image"])
        self.assertEqual(svc["logging"]["driver"], "json-file")
        self.assertEqual(
            svc["logging"]["options"]["max-size"],
            aipc_observer.LOG_ROTATE_MAX_SIZE,
        )
        self.assertEqual(
            svc["logging"]["options"]["max-file"],
            aipc_observer.LOG_ROTATE_MAX_FILE,
        )
        self.assertNotIn("command", svc)

    def test_unknown_preset_is_rejected(self):
        with self.assertRaises(ValueError):
            self._restart("turbo")
        self.assertEqual(self.runner.calls, [])

    def test_incomplete_model_info_is_rejected(self):
        with self.assertRaises(RuntimeError):
            self._restart("debug", model_info={"command": ["--x"]})
        self.assertEqual(self.runner.calls, [])

    def test_multi_config_file_uses_first(self):
        mi = dict(MODEL_INFO)
        mi["compose_file"] = "/repo/a.yml,/repo/b.yml"
        self._restart("baseline", model_info=mi)
        self.assertEqual(self.runner.calls[0]["cmd"][3], "/repo/a.yml")

    def test_build_compose_override_image_only(self):
        ov = aipc_observer.build_compose_override("svc", None, image="img:1")
        svc = ov["services"]["svc"]
        self.assertEqual(svc["image"], "img:1")
        self.assertNotIn("command", svc)

    def test_build_compose_override_environment(self):
        ov = aipc_observer.build_compose_override(
            "svc", ["--a"], environment={"VLLM_LOGGING_LEVEL": "DEBUG"}
        )
        svc = ov["services"]["svc"]
        self.assertEqual(svc["environment"]["VLLM_LOGGING_LEVEL"], "DEBUG")

    def test_build_compose_override_labels(self):
        ov = aipc_observer.build_compose_override(
            "svc", ["--a"], labels={aipc_observer.OBSERVER_PRESET_LABEL: "debug"}
        )
        svc = ov["services"]["svc"]
        self.assertEqual(
            svc["labels"][aipc_observer.OBSERVER_PRESET_LABEL], "debug"
        )

    def test_vllm_debug_injects_request_logging_flags(self):
        import json

        mi = dict(MODEL_INFO)
        mi["image"] = "vllm/vllm-openai:v0.22.0"
        mi["compose_file"] = "/repo/models/m/vllm/compose/dual/fp8.yml"
        mi["working_dir"] = "/repo/models/m/vllm/compose/dual"
        result = self._restart("debug", model_info=mi)
        # vLLM never drops capabilities (it bypasses the llama.cpp --help probe).
        self.assertEqual(result["dropped_capabilities"], [])
        with open(self.override_path) as f:
            argv = json.load(f)["services"]["svc"]["command"]
        self.assertIn("--enable-log-requests", argv)
        self.assertIn("--enable-log-outputs", argv)
        # llama.cpp debug flags must NOT leak onto a vLLM command.
        self.assertNotIn("--metrics", argv)
        self.assertNotIn("--cache-ram", argv)
        self.assertFalse(result["cache_ram"])

    def test_vllm_debug_mounts_scoped_logging_config(self):
        import json

        mi = dict(MODEL_INFO)
        mi["image"] = "vllm/vllm-openai:v0.22.0"
        mi["compose_file"] = "/repo/models/m/vllm/compose/dual/fp8.yml"
        mi["working_dir"] = "/repo/models/m/vllm/compose/dual"
        self._restart("debug", model_info=mi)
        with open(self.override_path) as f:
            svc = json.load(f)["services"]["svc"]
        # Scoped config replaces the global DEBUG env: only the request
        # logger runs at DEBUG, the rest of vLLM stays at INFO.
        self.assertNotIn("VLLM_LOGGING_LEVEL", svc.get("environment") or {})
        self.assertEqual(
            svc["environment"]["VLLM_LOGGING_CONFIG_PATH"],
            self.logging_config_path,
        )
        self.assertIn(
            f"{self.logging_config_path}:{self.logging_config_path}:ro",
            svc["volumes"],
        )
        with open(self.logging_config_path) as f:
            cfg = json.load(f)
        self.assertEqual(cfg["loggers"]["vllm"]["level"], "INFO")
        self.assertEqual(cfg["loggers"]["vllm.entrypoints"]["level"], "DEBUG")
        self.assertEqual(cfg["handlers"]["vllm"]["level"], "DEBUG")
        self.assertEqual(
            svc["labels"][aipc_observer.OBSERVER_PRESET_LABEL], "debug"
        )
        self.assertEqual(
            svc["labels"][aipc_observer.OBSERVER_CACHE_RAM_LABEL], "false"
        )
        self.assertIn("--enable-log-requests", svc["command"])
        self.assertIn("--enable-log-outputs", svc["command"])

    def test_vllm_baseline_writes_no_logging_config(self):
        import json
        import os

        mi = dict(MODEL_INFO)
        mi["image"] = "vllm/vllm-openai:v0.22.0"
        mi["compose_file"] = "/repo/models/m/vllm/compose/dual/fp8.yml"
        mi["working_dir"] = "/repo/models/m/vllm/compose/dual"
        self._restart("baseline", model_info=mi)
        with open(self.override_path) as f:
            svc = json.load(f)["services"]["svc"]
        self.assertNotIn("environment", svc)
        self.assertNotIn("volumes", svc)
        self.assertFalse(os.path.exists(self.logging_config_path))

    def test_scoped_logging_config_matches_vllm_defaults(self):
        # Mirrors vLLM's DEFAULT_LOGGING_CONFIG (vllm/logger.py) so the log
        # line shape — and thus the observer's parsing regexes — is unchanged.
        cfg = aipc_observer.vllm_scoped_debug_logging_config()
        self.assertEqual(cfg["version"], 1)
        self.assertFalse(cfg["disable_existing_loggers"])
        fmt = cfg["formatters"]["vllm"]
        self.assertEqual(fmt["class"], "vllm.logging_utils.NewLineFormatter")
        self.assertEqual(
            fmt["format"],
            "%(levelname)s %(asctime)s [%(fileinfo)s:%(lineno)d] %(message)s",
        )
        self.assertEqual(fmt["datefmt"], "%m-%d %H:%M:%S")
        h = cfg["handlers"]["vllm"]
        self.assertEqual(h["class"], "logging.StreamHandler")
        self.assertEqual(h["stream"], "ext://sys.stdout")
        self.assertEqual(h["level"], "DEBUG")
        root = cfg["loggers"]["vllm"]
        self.assertEqual(root["handlers"], ["vllm"])
        self.assertEqual(root["level"], "INFO")
        self.assertFalse(root["propagate"])
        # The request logger subtree propagates to the vllm handler.
        self.assertEqual(cfg["loggers"]["vllm.entrypoints"], {"level": "DEBUG"})

    def test_build_compose_override_volumes(self):
        ov = aipc_observer.build_compose_override(
            "svc", ["--a"], volumes=["/a/b.json:/a/b.json:ro"]
        )
        self.assertEqual(
            ov["services"]["svc"]["volumes"], ["/a/b.json:/a/b.json:ro"]
        )

    def test_vllm_baseline_ignores_cache_toggle(self):
        import json

        mi = dict(MODEL_INFO)
        mi["image"] = "vllm/vllm-openai:v0.22.0"
        mi["compose_file"] = "/repo/models/m/vllm/compose/dual/fp8.yml"
        mi["working_dir"] = "/repo/models/m/vllm/compose/dual"
        result = self._restart("baseline", model_info=mi, cache_ram=True)
        with open(self.override_path) as f:
            svc = json.load(f)["services"]["svc"]
        self.assertFalse(result["cache_ram"])
        self.assertNotIn("command", svc)
        self.assertEqual(
            svc["labels"][aipc_observer.OBSERVER_CACHE_RAM_LABEL], "false"
        )


class PresetResolveTests(unittest.TestCase):
    """Preset capabilities resolve to the flags each build advertises."""

    def setUp(self):
        import tempfile

        tmp = tempfile.NamedTemporaryFile(suffix=".yml", delete=False)
        tmp.close()
        self.override_path = tmp.name
        self.runner = FakeRunner(CONFIG_JSON)

    def tearDown(self):
        import os

        os.unlink(self.override_path)

    def _restart(self, preset, help_flags):
        # Stand in for inspect_container_help: a build advertising exactly the
        # given flags, or an error (unknown -> fail open) when help_flags is None.
        def fake_help(name, entrypoint):
            if help_flags is None:
                return {"error": "help unavailable"}
            return {"flags": {f: {} for f in help_flags}}

        mi = dict(MODEL_INFO)
        mi["entrypoint"] = ["/app/llama-server"]
        return aipc_observer.restart_model(
            preset, model_info=mi, runner=self.runner,
            override_path=self.override_path, help_getter=fake_help,
        )

    def _override_argv(self):
        import json

        with open(self.override_path) as f:
            return json.load(f)["services"]["svc"]["command"]

    def test_translates_to_the_flag_the_build_advertises(self):
        # ik-llama: --verbosity (not --log-verbosity), no --props/--log-* flags.
        result = self._restart(
            "debug",
            help_flags={"--metrics", "--cache-ram", "--verbosity", "--host"},
        )
        argv = self._override_argv()
        self.assertIn("--metrics", argv)
        self.assertEqual(argv[argv.index("--cache-ram") + 1], "8192")
        # trace_logging resolves to --verbosity 5, not --log-verbosity.
        self.assertEqual(argv[argv.index("--verbosity") + 1], "5")
        self.assertNotIn("--log-verbosity", argv)
        # props, timestamps, prompt_logging have no supported flag here.
        self.assertEqual(sorted(result["dropped_capabilities"]),
                         ["prompt_logging", "props", "timestamps"])

    def test_drops_capabilities_with_no_supported_flag(self):
        result = self._restart(
            "debug",
            help_flags={"--metrics", "--props", "--cache-ram", "--host"},
        )
        argv = self._override_argv()
        self.assertIn("--metrics", argv)
        self.assertIn("--props", argv)
        self.assertEqual(argv[argv.index("--cache-ram") + 1], "8192")
        self.assertNotIn("--log-verbosity", argv)
        self.assertNotIn("--verbosity", argv)
        self.assertEqual(sorted(result["dropped_capabilities"]),
                         ["prompt_logging", "timestamps", "trace_logging"])

    def test_unknown_help_falls_back_to_default_flags(self):
        result = self._restart("debug", help_flags=None)
        argv = self._override_argv()
        self.assertIn("--log-verbosity", argv)
        self.assertIn("--log-timestamps", argv)
        self.assertEqual(result["dropped_capabilities"], [])

    def test_supported_build_keeps_default_flags(self):
        result = self._restart(
            "debug",
            help_flags={"--metrics", "--props", "--log-verbosity",
                        "--log-timestamps", "--log-prompts-dir", "--host"},
        )
        self.assertEqual(result["dropped_capabilities"], [])
        self.assertIn("--log-verbosity", self._override_argv())

    def test_resolve_preset_is_capability_aware(self):
        # Unit-level: ik-llama-style support set.
        supported = {"--metrics", "--cache-ram", "--verbosity"}
        tweaks, dropped = aipc_observer.resolve_preset("debug", supported)
        self.assertIn(("--verbosity", "5"), tweaks)
        self.assertIn(("--metrics", None), tweaks)
        self.assertNotIn(("--log-verbosity", "5"), tweaks)
        self.assertEqual(sorted(dropped), ["prompt_logging", "props", "timestamps"])
        # Unknown support -> default (mainline) flags, nothing dropped.
        tweaks, dropped = aipc_observer.resolve_preset("debug", None)
        self.assertIn(("--log-verbosity", "5"), tweaks)
        self.assertEqual(dropped, [])


class StopModelTests(unittest.TestCase):
    def setUp(self):
        self.old_watchdog = aipc_observer._watchdog
        aipc_observer._watchdog = aipc_observer.WatchdogState()

    def tearDown(self):
        aipc_observer._watchdog = self.old_watchdog

    def test_stop_prefers_club3090_switch_down_when_available(self):
        import os
        import tempfile

        with tempfile.TemporaryDirectory() as repo:
            scripts = os.path.join(repo, "scripts")
            os.mkdir(scripts)
            open(os.path.join(scripts, "switch.sh"), "w").close()
            runner = FakeRunner()
            result = aipc_observer.stop_model(
                model_info=dict(MODEL_INFO), repo=repo, runner=runner
            )
        self.assertTrue(result["stopped"])
        self.assertEqual(result["detail"], "club-3090 switch.sh --down ran")
        self.assertEqual(runner.calls[0]["cmd"][-3:], ["bash", "scripts/switch.sh", "--down"])

    def test_stop_uses_switch_down_for_running_registry_variant(self):
        """Mirror image of the ad-hoc test below: a registry variant's running
        container still goes through switch.sh --down even when the catalog
        has other (non-adhoc) entries, so the ad-hoc carve-out can't regress
        the normal path."""
        catalog = {"variants": {"vllm/q38": {
            "adhoc": True,
            "compose_path": "/etc/aipc-observer-adhoc/q38.yml",
        }}}
        with tempfile.TemporaryDirectory() as repo:
            scripts = os.path.join(repo, "scripts")
            os.mkdir(scripts)
            open(os.path.join(scripts, "switch.sh"), "w").close()
            runner = FakeRunner()
            result = aipc_observer.stop_model(
                model_info=dict(MODEL_INFO), repo=repo, runner=runner,
                catalog=catalog,
            )
        self.assertTrue(result["stopped"])
        self.assertEqual(result["detail"], "club-3090 switch.sh --down ran")
        self.assertEqual(runner.calls[0]["cmd"][-3:],
                          ["bash", "scripts/switch.sh", "--down"])

    def test_stop_falls_through_to_compose_down_for_running_adhoc_variant(self):
        """A running ad-hoc container isn't in switch.sh's closed-world
        registry map, so --down would silently no-op and leave it serving.
        stop_model must detect that and use docker compose down directly."""
        mi = dict(MODEL_INFO)
        mi["compose_file"] = "/etc/aipc-observer-adhoc/q38.yml"
        catalog = {"variants": {"vllm/q38": {
            "adhoc": True,
            "compose_path": "/etc/aipc-observer-adhoc/q38.yml",
        }}}
        with tempfile.TemporaryDirectory() as repo:
            scripts = os.path.join(repo, "scripts")
            os.mkdir(scripts)
            open(os.path.join(scripts, "switch.sh"), "w").close()
            runner = FakeRunner()
            result = aipc_observer.stop_model(
                model_info=mi, repo=repo, runner=runner, catalog=catalog,
            )
        self.assertTrue(result["stopped"])
        self.assertNotIn("switch.sh", " ".join(
            str(c) for call in runner.calls for c in call["cmd"]))
        self.assertEqual(runner.calls[0]["cmd"][:2], ["docker", "compose"])
        self.assertEqual(runner.calls[0]["cmd"][-1], "down")

    def test_stop_uses_compose_project_and_all_config_files(self):
        runner = FakeRunner()
        mi = dict(MODEL_INFO)
        mi["compose_file"] = "/repo/base.yml,/tmp/override.yml"
        result = aipc_observer.stop_model(model_info=mi, repo="", runner=runner)
        self.assertTrue(result["stopped"])
        self.assertEqual(result["container"], MODEL_INFO["container"])
        self.assertEqual(
            runner.calls[0]["cmd"],
            [
                "docker", "compose", "--project-name", "q",
                "-f", "/repo/base.yml", "-f", "/tmp/override.yml", "down",
            ],
        )
        self.assertEqual(runner.calls[0]["cwd"], MODEL_INFO["working_dir"])
        env = runner.calls[0]["env"]
        self.assertEqual(env["PORT"], "8020")
        self.assertEqual(env["ESTATE_CONTAINER"], MODEL_INFO["container"])

    def test_stop_is_noop_without_running_container(self):
        runner = FakeRunner()
        result = aipc_observer.stop_model(model_info={}, repo="", runner=runner)
        self.assertFalse(result["stopped"])
        self.assertEqual(runner.calls, [])
        self.assertFalse(aipc_observer._watchdog.deliberately_stopped)

    def test_stop_model_sets_watchdog_flag_before_stopping(self):
        calls = []

        def runner(cmd, env=None, cwd=None, timeout=600, input_text=None):
            self.assertTrue(aipc_observer._watchdog.deliberately_stopped)
            calls.append({"cmd": list(cmd), "env": dict(env or {}), "cwd": cwd})
            return ""

        mi = dict(MODEL_INFO)
        result = aipc_observer.stop_model(model_info=mi, repo="", runner=runner)
        self.assertTrue(result["stopped"])
        self.assertTrue(aipc_observer._watchdog.deliberately_stopped)
        self.assertEqual(len(calls), 1)

    def test_stop_model_clears_watchdog_flag_when_compose_stop_fails(self):
        def runner(cmd, env=None, cwd=None, timeout=600, input_text=None):
            self.assertTrue(aipc_observer._watchdog.deliberately_stopped)
            raise RuntimeError("compose failed")

        mi = dict(MODEL_INFO)
        with self.assertRaisesRegex(RuntimeError, "compose failed"):
            aipc_observer.stop_model(model_info=mi, repo="", runner=runner)
        self.assertFalse(aipc_observer._watchdog.deliberately_stopped)

    def test_stop_model_clears_watchdog_flag_when_switch_down_fails(self):
        import os
        import tempfile

        def runner(cmd, env=None, cwd=None, timeout=600, input_text=None):
            self.assertTrue(aipc_observer._watchdog.deliberately_stopped)
            raise RuntimeError("switch failed")

        with tempfile.TemporaryDirectory() as repo:
            scripts = os.path.join(repo, "scripts")
            os.mkdir(scripts)
            open(os.path.join(scripts, "switch.sh"), "w").close()
            with self.assertRaisesRegex(RuntimeError, "switch failed"):
                aipc_observer.stop_model(
                    model_info=dict(MODEL_INFO), repo=repo, runner=runner
                )
        self.assertFalse(aipc_observer._watchdog.deliberately_stopped)


class UpdateRepoTests(unittest.TestCase):
    def setUp(self):
        import tempfile

        self.tmp = tempfile.TemporaryDirectory()
        self.origin = f"{self.tmp.name}/origin"
        self.clone = f"{self.tmp.name}/clone"
        self._git_in(self.tmp.name, "init", "-q", "-b", "main", self.origin)
        self._commit(self.origin, "first commit")
        self._git_in(self.tmp.name, "clone", "-q", self.origin, self.clone)

    def tearDown(self):
        self.tmp.cleanup()

    def _git_in(self, cwd, *args):
        import subprocess

        subprocess.run(
            ["git", *args], cwd=cwd, check=True, capture_output=True, text=True
        )

    def _commit(self, repo, message):
        self._git_in(repo, "-c", "user.email=t@t", "-c", "user.name=t",
                     "commit", "-q", "--allow-empty", "-m", message)

    def test_pulls_when_behind(self):
        self._commit(self.origin, "upstream change")
        result = aipc_observer.update_repo(self.clone)
        self.assertTrue(result["updated"])
        self.assertNotEqual(result["from"], result["to"])
        self.assertEqual(len(result["commits"]), 1)
        info = aipc_observer.collect_repo_info(self.clone, fetch=False)
        self.assertEqual(info["behind"], 0)

    def test_noop_when_up_to_date(self):
        result = aipc_observer.update_repo(self.clone)
        self.assertFalse(result["updated"])

    def test_diverged_branch_fails_instead_of_merging(self):
        self._commit(self.clone, "local change")
        self._commit(self.origin, "upstream change")
        with self.assertRaises(RuntimeError):
            aipc_observer.update_repo(self.clone)


class RepoGitHardeningTests(unittest.TestCase):
    """A stalled git must fail fast, not wedge the control lock forever."""

    def test_timeout_raises_quickly_despite_surviving_child(self):
        import time

        # Stand in for the runuser -> git -> ssh tree: a shell that backgrounds
        # a grandchild inheriting the stdout pipe, then blocks. Killing only the
        # direct child would leave the grandchild holding the pipe so
        # communicate() hangs past the timeout; the process-group kill must reap
        # the whole tree.
        hang = ["sh", "-c", "sleep 30 & sleep 30"]
        orig = aipc_observer._repo_owner_cmd
        aipc_observer._repo_owner_cmd = lambda repo, cmd: hang
        try:
            start = time.monotonic()
            with self.assertRaises(RuntimeError) as ctx:
                aipc_observer.repo_git("/tmp", "fetch", timeout=1)
            elapsed = time.monotonic() - start
        finally:
            aipc_observer._repo_owner_cmd = orig
        self.assertIn("timed out", str(ctx.exception))
        # Must not block anywhere near the 30s the command would otherwise run.
        self.assertLess(elapsed, 8.0)


PROMETHEUS_SAMPLE = """\
# HELP llamacpp:prompt_tokens_total Number of prompt tokens processed.
# TYPE llamacpp:prompt_tokens_total counter
llamacpp:prompt_tokens_total 16185
llamacpp:prompt_seconds_total 13.636
llamacpp:tokens_predicted_total 394
llamacpp:tokens_predicted_seconds_total 5.75
llamacpp:n_decode_total 125
llamacpp:n_tokens_max 5016
llamacpp:prompt_tokens_seconds 1186.93
llamacpp:predicted_tokens_seconds 68.5217
llamacpp:requests_processing 1
llamacpp:requests_deferred 3
llamacpp:n_busy_slots_per_decode 1
"""


class MetricsTests(unittest.TestCase):
    def test_parse_skips_comments_and_parses_values(self):
        values = aipc_observer.parse_prometheus(PROMETHEUS_SAMPLE)
        self.assertEqual(values["llamacpp:prompt_tokens_total"], 16185.0)
        self.assertEqual(values["llamacpp:requests_deferred"], 3.0)
        self.assertNotIn("# HELP", str(values.keys()))

    def test_parse_tolerates_labels_and_junk(self):
        values = aipc_observer.parse_prometheus(
            'metric_with{label="x"} 7\nnot a metric\nbad_value abc\n'
        )
        self.assertEqual(values, {"metric_with": 7.0})

    def test_parse_handles_none_and_empty(self):
        self.assertEqual(aipc_observer.parse_prometheus(None), {})
        self.assertEqual(aipc_observer.parse_prometheus(""), {})

    def test_summarize_maps_queue_and_throughput(self):
        values = aipc_observer.parse_prometheus(PROMETHEUS_SAMPLE)
        m = aipc_observer.summarize_metrics(values)
        self.assertTrue(m["available"])
        self.assertEqual(m["queued"], 3)
        self.assertEqual(m["processing"], 1)
        self.assertIsInstance(m["queued"], int)
        self.assertAlmostEqual(m["gen_tps_avg"], 68.5217)
        self.assertEqual(m["prompt_tokens_total"], 16185)
        self.assertEqual(m["decode_calls_total"], 125)

    def test_summarize_exposes_session_averages(self):
        # llama.cpp's *_tokens_seconds gauges are lifetime busy-time averages,
        # so they double as the session averages the summary cards show.
        values = aipc_observer.parse_prometheus(PROMETHEUS_SAMPLE)
        m = aipc_observer.summarize_metrics(values)
        self.assertEqual(m["gen_tps_session_avg"], m["gen_tps_avg"])
        self.assertEqual(m["prompt_tps_session_avg"], m["prompt_tps_avg"])

    def test_summarize_omits_absent_metrics(self):
        m = aipc_observer.summarize_metrics({"llamacpp:requests_deferred": 0})
        self.assertEqual(m["queued"], 0)
        self.assertNotIn("kv_cache_usage_ratio", m)

    def test_snapshot_includes_metrics(self):
        state = aipc_observer.ObserverState()
        state.set_metrics({"available": True, "queued": 2})
        self.assertEqual(state.snapshot()["metrics"]["queued"], 2)


VLLM_METRICS_SAMPLE = """\
# HELP vllm:num_requests_running Number of requests in model execution batches.
vllm:num_requests_running{engine="0",model_name="qwen3.6-27b"} 2.0
vllm:num_requests_waiting{engine="0",model_name="qwen3.6-27b"} 1.0
vllm:kv_cache_usage_perc{engine="0",model_name="qwen3.6-27b"} 0.031
vllm:prompt_tokens_total{engine="0",model_name="qwen3.6-27b"} 12947409.0
vllm:generation_tokens_total{engine="0",model_name="qwen3.6-27b"} 81664.0
vllm:prompt_tokens_cached_total{engine="0",model_name="qwen3.6-27b"} 900000.0
vllm:prompt_tokens_by_source_total{engine="0",model_name="qwen3.6-27b",source="local_compute"} 12047409.0
vllm:prompt_tokens_by_source_total{engine="0",model_name="qwen3.6-27b",source="local_cache_hit"} 900000.0
vllm:prompt_tokens_by_source_total{engine="0",model_name="qwen3.6-27b",source="external_kv_transfer"} 0.0
vllm:prefix_cache_queries_total{engine="0",model_name="qwen3.6-27b"} 1000.0
vllm:prefix_cache_hits_total{engine="0",model_name="qwen3.6-27b"} 826.0
vllm:spec_decode_num_draft_tokens_total{engine="0",model_name="qwen3.6-27b"} 3000.0
vllm:spec_decode_num_accepted_tokens_total{engine="0",model_name="qwen3.6-27b"} 2400.0
vllm:num_preemptions_total{engine="0",model_name="qwen3.6-27b"} 4.0
vllm:request_success_total{engine="0",finished_reason="stop",model_name="qwen3.6-27b"} 600.0
vllm:request_success_total{engine="0",finished_reason="length",model_name="qwen3.6-27b"} 58.0
vllm:request_success_total{engine="0",finished_reason="abort",model_name="qwen3.6-27b"} 0.0
vllm:time_to_first_token_seconds_sum{engine="0",model_name="qwen3.6-27b"} 12.0
vllm:time_to_first_token_seconds_count{engine="0",model_name="qwen3.6-27b"} 100.0
vllm:request_time_per_output_token_seconds_sum{engine="0",model_name="qwen3.6-27b"} 5.0
vllm:request_time_per_output_token_seconds_count{engine="0",model_name="qwen3.6-27b"} 100.0
vllm:e2e_request_latency_seconds_sum{engine="0",model_name="qwen3.6-27b"} 300.0
vllm:e2e_request_latency_seconds_count{engine="0",model_name="qwen3.6-27b"} 100.0
"""


class EngineDetectTests(unittest.TestCase):
    def test_detects_vllm_from_compose_path(self):
        info = {"compose_file": "models/qwen3.6-27b/vllm/compose/dual/fp8.yml"}
        self.assertEqual(aipc_observer.infer_engine(info), "vllm")

    def test_detects_vllm_from_image(self):
        self.assertEqual(
            aipc_observer.infer_engine({"image": "vllm/vllm-openai:v0.22.0"}),
            "vllm",
        )

    def test_detects_llamacpp_family(self):
        self.assertEqual(
            aipc_observer.infer_engine({"variant": "ik-llama/prism-pro-dq-dual"}),
            "llamacpp",
        )
        self.assertEqual(
            aipc_observer.infer_engine(
                {"compose_file": "models/m/llamacpp/compose/dual.yml"}),
            "llamacpp",
        )

    def test_unknown_when_unpopulated(self):
        self.assertIsNone(aipc_observer.infer_engine({}))
        self.assertIsNone(aipc_observer.infer_engine(None))


def _strata_record(rid="r1", **over):
    """A finished request as Strata 0.2.40 lists it under /metrics."""
    return {"id": rid, "time": 1000.0, "duration_s": 0.6, "finish": "stop",
            "prompt_tokens": 154, "reused": 138, "output_tokens": 127,
            "first_engine_token_s": 0.035, "prompt_ms": 35.2,
            "decode_ms": 585.8, "decode_tok_s": 216.8, **over}


def _strata_payload(live=None, requests=(), **over):
    return {
        "engine": {"max_context": 262144}, "time": 2000.0,
        "live": {"state": "idle", "queued": 0, "running": 0, "waiting": 0,
                 "slots": [{"slot": 0, "state": "idle", "held_tokens": 0}],
                 **(live or {})},
        "requests": list(requests), "requests_kept": len(requests),
        "totals": {"requests": 4, "prompt_tokens": 609, "reused": 138,
                   "output_tokens": 225, "prompt_ms": 2143.2,
                   "decode_ms": 1175.8, "drafts_offered": 480,
                   "drafts_accepted": 191},
        **over}


# A request running alone sits outside the slots.
STRATA_SOLO = {"state": "generating", "running": 1, "outside_slots": 1,
               "prompt_tokens": 1000, "generated": 529, "elapsed_s": 10.0,
               "tok_s": 52.1}


class StrataMetricsTests(unittest.TestCase):
    def setUp(self):
        self.state = aipc_observer.ObserverState()
        self.tracker = aipc_observer.StrataTracker(self.state)

    def test_only_strata_payloads_are_recognized(self):
        parse = aipc_observer.parse_strata_metrics
        self.assertIsNotNone(parse(json.dumps(_strata_payload())))
        for other in (None, "", "llamacpp:requests_processing 1\n",
                      "{broken", "[]", '{"error": {"message": "x"}}'):
            self.assertIsNone(parse(other), other)

    def test_totals_become_session_averages(self):
        m = aipc_observer.summarize_strata_metrics(_strata_payload())
        self.assertEqual(m["prompt_tokens_computed_total"], 471)
        self.assertEqual(m["prompt_tps_session_avg"], 219.8)
        self.assertEqual(m["gen_tps_session_avg"], 191.4)
        self.assertEqual(m["prefix_cache_hit_pct"], 22.7)
        self.assertEqual(m["spec_accept_pct"], 39.8)
        self.assertEqual(m["requests_total"], 4)

    def test_fresh_server_has_no_averages(self):
        m = aipc_observer.summarize_strata_metrics(_strata_payload(totals={}))
        self.assertTrue(m["available"])
        self.assertNotIn("gen_tps_avg", m)

    def test_waiting_request_counts_as_queued_not_running(self):
        m = aipc_observer.summarize_strata_metrics(_strata_payload(
            {"state": "reading", "running": 2, "waiting": 1}))
        self.assertEqual((m["processing"], m["queued"]), (1, 1))

    def test_finished_request_becomes_one_row(self):
        raw = _strata_payload(requests=[_strata_record()])
        self.assertTrue(self.tracker.update(raw))
        self.assertFalse(self.tracker.update(raw))
        (row,) = self.state.requests
        self.assertEqual(row["status"], "completed")
        self.assertEqual(row["ttft_ms"], 35.0)
        self.assertEqual(row["cache_hit_pct"], 89.6)
        # Only the 16 tokens that were not cached count.
        self.assertEqual(row["prompt_tps"], 454.5)
        self.assertEqual(row["gen_tps"], 216.8)
        self.assertEqual(row["total_ms"], 600.0)

    def test_failed_request_with_no_timings(self):
        self.tracker.update(_strata_payload(requests=[_strata_record(
            finish="error", reused=None, output_tokens=0, prompt_ms=None,
            first_engine_token_s=None, decode_ms=None, decode_tok_s=None)]))
        (row,) = self.state.requests
        self.assertEqual(row["status"], "cancelled")
        self.assertEqual(row["finish_reason"], "error")
        self.assertIsNone(row["cache_hit_pct"])

    def test_rows_are_added_oldest_first(self):
        self.tracker.update(_strata_payload(
            requests=[_strata_record("new"), _strata_record("old")]))
        self.assertEqual([r["id"] for r in self.state.requests],
                         ["old", "new"])

    def test_full_list_is_wanted_only_when_requests_fell_off(self):
        raw = _strata_payload(requests=[_strata_record("a")], requests_kept=40)
        self.assertTrue(self.tracker.missed_requests(raw))
        self.tracker.update(raw)
        self.assertFalse(self.tracker.missed_requests(raw))
        self.assertFalse(self.tracker.missed_requests(_strata_payload()))

    def test_live_request_keeps_its_identity_then_goes_away(self):
        self.tracker.update(_strata_payload(STRATA_SOLO))
        (row,) = self.state.active_requests.values()
        self.assertEqual(row["phase"], "generating")
        self.assertEqual(row["completion_tokens"], 529)
        start = row["start_time"]
        self.tracker.update(_strata_payload(
            {**STRATA_SOLO, "elapsed_s": 12.1}, time=2002.0))
        (row,) = self.state.active_requests.values()
        self.assertEqual(row["start_time"], start)
        # The next request in the same slot is a different one.
        self.tracker.update(_strata_payload(
            {**STRATA_SOLO, "elapsed_s": 0.5}, time=2020.0))
        (row,) = self.state.active_requests.values()
        self.assertNotEqual(row["start_time"], start)
        self.assertTrue(self.tracker.update(_strata_payload()))
        self.assertEqual(self.state.active_requests, {})

    def test_prompt_read_shows_prefill_progress(self):
        self.tracker.update(_strata_payload({
            "state": "reading", "running": 1, "slots": [
                {"slot": 0, "state": "reading", "prompt_tokens": 1000,
                 "prompt_read": 250, "generated": 0, "elapsed_s": 1}]}))
        (row,) = self.state.active_requests.values()
        self.assertEqual((row["phase"], row["prefill_pct"]), ("prefill", 25))

    def test_running_request_blocks_a_restart(self):
        # Long-running, so only its slot proves it is not a ghost row.
        self.tracker.update(_strata_payload(STRATA_SOLO, time=time.time()))
        (slot,) = self.state.slots
        self.assertTrue(slot["is_processing"])
        self.assertEqual(slot["kv_used"], 1529)
        with self.assertRaises(RuntimeError):
            aipc_observer.check_restart_allowed(self.state)

    def test_clear_drops_live_rows_when_the_engine_is_gone(self):
        self.tracker.update(_strata_payload(STRATA_SOLO))
        self.tracker.clear()
        self.assertEqual(self.state.active_requests, {})
        self.assertEqual(self.state.slots, [])


class VllmMetricsTests(unittest.TestCase):
    def test_maps_core_gauges_and_engine_marker(self):
        m = aipc_observer.summarize_vllm_metrics(VLLM_METRICS_SAMPLE)
        self.assertEqual(m["engine"], "vllm")
        self.assertTrue(m["available"])
        self.assertEqual(m["processing"], 2)
        self.assertEqual(m["queued"], 1)
        self.assertIsInstance(m["queued"], int)
        self.assertAlmostEqual(m["kv_cache_usage_ratio"], 0.031)
        self.assertEqual(m["prompt_tokens_total"], 12947409)
        self.assertEqual(m["gen_tokens_total"], 81664)
        self.assertEqual(m["preemptions_total"], 4)

    def test_derives_rates_and_latency_averages(self):
        m = aipc_observer.summarize_vllm_metrics(VLLM_METRICS_SAMPLE)
        self.assertAlmostEqual(m["prefix_cache_hit_pct"], 82.6)
        self.assertAlmostEqual(m["spec_accept_pct"], 80.0)
        self.assertAlmostEqual(m["avg_ttft_ms"], 120.0)
        self.assertAlmostEqual(m["avg_tpot_ms"], 50.0)
        self.assertAlmostEqual(m["avg_e2e_ms"], 3000.0)

    def test_success_total_breaks_down_by_reason(self):
        m = aipc_observer.summarize_vllm_metrics(VLLM_METRICS_SAMPLE)
        self.assertEqual(m["requests_total"], 658)
        self.assertEqual(m["success_by_reason"]["stop"], 600)
        self.assertEqual(m["success_by_reason"]["length"], 58)

    def test_throughput_from_counter_deltas(self):
        prev = {
            "scraped_at": aipc_observer.time.time() - 10,
            "prompt_tokens_total": 12947409 - 1000,
            "prompt_tokens_computed_total": 12047409 - 1000,
            "gen_tokens_total": 81664 - 200,
        }
        m = aipc_observer.summarize_vllm_metrics(VLLM_METRICS_SAMPLE, prev)
        self.assertGreater(m["prompt_tps_avg"], 0)
        self.assertGreater(m["gen_tps_avg"], 0)
        # No prior scrape → no throughput (avoids a bogus first-poll spike).
        first = aipc_observer.summarize_vllm_metrics(VLLM_METRICS_SAMPLE)
        self.assertNotIn("gen_tps_avg", first)

    def test_unavailable_when_empty(self):
        m = aipc_observer.summarize_vllm_metrics("")
        self.assertEqual(m["engine"], "vllm")
        self.assertNotIn("processing", m)

    def test_session_avg_from_busy_intervals(self):
        prev = {
            "scraped_at": aipc_observer.time.time() - 10,
            "prompt_tokens_total": 12947409 - 1000,
            "prompt_tokens_computed_total": 12047409 - 1000,
            "gen_tokens_total": 81664 - 200,
        }
        m = aipc_observer.summarize_vllm_metrics(VLLM_METRICS_SAMPLE, prev)
        # 1000 prompt tokens / ~10 s and 200 gen tokens / ~10 s.
        self.assertAlmostEqual(m["prompt_tps_session_avg"], 100.0, delta=2)
        self.assertAlmostEqual(m["gen_tps_session_avg"], 20.0, delta=1)
        # No prior scrape → no session average yet.
        first = aipc_observer.summarize_vllm_metrics(VLLM_METRICS_SAMPLE)
        self.assertNotIn("prompt_tps_session_avg", first)
        self.assertNotIn("gen_tps_session_avg", first)

    def test_session_avg_ignores_idle_intervals(self):
        prev = {
            "scraped_at": aipc_observer.time.time() - 10,
            "prompt_tokens_total": 12947409 - 1000,
            "prompt_tokens_computed_total": 12047409 - 1000,
            "gen_tokens_total": 81664 - 200,
        }
        m1 = aipc_observer.summarize_vllm_metrics(VLLM_METRICS_SAMPLE, prev)
        # Second scrape 30 s later with unchanged counters: the idle window
        # must not dilute the busy-time average.
        m1["scraped_at"] = aipc_observer.time.time() - 30
        m2 = aipc_observer.summarize_vllm_metrics(VLLM_METRICS_SAMPLE, m1)
        self.assertAlmostEqual(
            m2["prompt_tps_session_avg"], m1["prompt_tps_session_avg"], delta=0.2)
        self.assertAlmostEqual(
            m2["gen_tps_session_avg"], m1["gen_tps_session_avg"], delta=0.2)

    def test_session_avg_resets_on_counter_reset(self):
        # prev has larger totals than the current scrape → the model server
        # restarted; stale accumulators must be dropped.
        prev = {
            "scraped_at": aipc_observer.time.time() - 10,
            "prompt_tokens_total": 12947409 + 5000,
            "prompt_tokens_computed_total": 12047409 + 5000,
            "gen_tokens_total": 81664 + 5000,
            "_prompt_busy_tokens": 999999, "_prompt_busy_secs": 1.0,
            "_gen_busy_tokens": 999999, "_gen_busy_secs": 1.0,
        }
        m = aipc_observer.summarize_vllm_metrics(VLLM_METRICS_SAMPLE, prev)
        self.assertNotIn("prompt_tps_session_avg", m)
        self.assertNotIn("gen_tps_session_avg", m)

    def test_computed_prompt_tokens_from_source_counter(self):
        m = aipc_observer.summarize_vllm_metrics(VLLM_METRICS_SAMPLE)
        self.assertEqual(m["prompt_tokens_total"], 12947409)
        self.assertEqual(m["prompt_tokens_computed_total"], 12047409)
        self.assertEqual(m["prompt_tokens_cached_total"], 900000)

    def test_computed_prompt_tokens_fallbacks(self):
        # No by_source series: computed = total - prompt_tokens_cached_total.
        no_source = "\n".join(
            l for l in VLLM_METRICS_SAMPLE.splitlines()
            if "prompt_tokens_by_source_total" not in l)
        m = aipc_observer.summarize_vllm_metrics(no_source)
        self.assertEqual(m["prompt_tokens_computed_total"], 12947409 - 900000)
        # No cached counter either: fall back to the prefix-cache hit counter.
        no_cached = "\n".join(
            l for l in no_source.splitlines()
            if "prompt_tokens_cached_total" not in l)
        m = aipc_observer.summarize_vllm_metrics(no_cached)
        self.assertEqual(m["prompt_tokens_computed_total"], 12947409 - 826)
        self.assertEqual(m["prompt_tokens_cached_total"], 826)
        # Nothing about the cache at all: computed == total (no correction).
        bare = "\n".join(
            l for l in no_cached.splitlines()
            if "prefix_cache_hits_total" not in l)
        m = aipc_observer.summarize_vllm_metrics(bare)
        self.assertEqual(m["prompt_tokens_computed_total"], 12947409)
        self.assertNotIn("prompt_tokens_cached_total", m)

    def test_prompt_tps_excludes_cache_hits(self):
        # 1000 prompt tokens arrived in ~10 s but only 100 were computed (the
        # rest were prefix-cache hits): throughput must be ~10 t/s, not ~100.
        prev = {
            "scraped_at": aipc_observer.time.time() - 10,
            "prompt_tokens_total": 12947409 - 1000,
            "prompt_tokens_computed_total": 12047409 - 100,
            "gen_tokens_total": 81664 - 200,
        }
        m = aipc_observer.summarize_vllm_metrics(VLLM_METRICS_SAMPLE, prev)
        self.assertAlmostEqual(m["prompt_tps_avg"], 10.0, delta=0.5)
        self.assertAlmostEqual(m["prompt_tps_session_avg"], 10.0, delta=0.5)
        # The sparkline rides the same corrected figure.
        s = aipc_observer.vllm_timeline_sample(m)
        self.assertAlmostEqual(s["prompt_tps"], 10.0, delta=0.5)

    def test_timeline_sample_is_compact(self):
        m = aipc_observer.summarize_vllm_metrics(VLLM_METRICS_SAMPLE)
        s = aipc_observer.vllm_timeline_sample(m)
        self.assertEqual(s["running"], 2)
        self.assertEqual(s["waiting"], 1)
        self.assertAlmostEqual(s["kv"], 3.1)
        self.assertEqual(s["spec"], m["spec_accept_pct"])
        self.assertIn("t", s)

    def test_prefix_cache_deltas_from_prev_scrape(self):
        prev = {
            "scraped_at": aipc_observer.time.time() - 2,
            "prefix_cache_queries_total": 1000 - 200,
            "prefix_cache_hits_total": 826 - 30,
        }
        m = aipc_observer.summarize_vllm_metrics(VLLM_METRICS_SAMPLE, prev)
        self.assertEqual(m["prefix_cache_queries_total"], 1000)
        self.assertEqual(m["prefix_cache_hits_total"], 826)
        self.assertEqual(m["prefix_cache_queries_delta"], 200)
        self.assertEqual(m["prefix_cache_hits_delta"], 30)
        # First scrape: no deltas (no bogus attribution on observer restart).
        first = aipc_observer.summarize_vllm_metrics(VLLM_METRICS_SAMPLE)
        self.assertNotIn("prefix_cache_queries_delta", first)

    def test_timeline_sample_carries_cache_deltas(self):
        m = {"scraped_at": 123.0, "processing": 1, "queued": 0,
             "prefix_cache_queries_delta": 500,
             "prefix_cache_hits_delta": 400}
        s = aipc_observer.vllm_timeline_sample(m)
        self.assertEqual(s["cq"], 500)
        self.assertEqual(s["ch"], 400)
        self.assertEqual(s["cache"], 80.0)
        # No queries in the window -> no rate (UI hides zero-query samples).
        s2 = aipc_observer.vllm_timeline_sample({"scraped_at": 125.0})
        self.assertEqual(s2["cq"], 0)
        self.assertIsNone(s2["cache"])

    def test_cache_attribution_single_candidate(self):
        state = aipc_observer.ObserverState()
        state.add_active_request({
            "task_id": "chatcmpl-a", "request_id": "chatcmpl-a",
            "start_time": 100.0, "prompt_tokens": 5000,
        })
        assigned = state.attribute_vllm_cache(4992, 4000)
        self.assertEqual(assigned, 1)
        row = state.snapshot()["active_requests"][0]
        self.assertAlmostEqual(row["cache_hit_pct"], 80.1, places=1)
        self.assertEqual(row["cached_tokens"], 4000)

    def test_cache_attribution_skips_ambiguous_candidates(self):
        state = aipc_observer.ObserverState()
        for rid, pt in (("chatcmpl-a", 5000), ("chatcmpl-b", 5100)):
            state.add_active_request({
                "task_id": rid, "request_id": rid,
                "start_time": 100.0, "prompt_tokens": pt,
            })
        # Two candidates, delta matches both within tolerance: never guess.
        assigned = state.attribute_vllm_cache(5000, 100)
        self.assertEqual(assigned, 0)
        for row in state.snapshot()["active_requests"]:
            self.assertNotIn("cache_hit_pct", row)

    def test_cache_attribution_matches_by_prompt_tokens(self):
        state = aipc_observer.ObserverState()
        for rid, pt in (("chatcmpl-a", 5000), ("chatcmpl-b", 180000)):
            state.add_active_request({
                "task_id": rid, "request_id": rid,
                "start_time": 100.0, "prompt_tokens": pt,
            })
        assigned = state.attribute_vllm_cache(179968, 3200)
        self.assertEqual(assigned, 1)
        rows = {r["request_id"]: r for r in state.snapshot()["active_requests"]}
        self.assertNotIn("cache_hit_pct", rows["chatcmpl-a"])
        self.assertAlmostEqual(rows["chatcmpl-b"]["cache_hit_pct"], 1.8,
                               places=1)

    def test_cache_attribution_skips_attributed_rows(self):
        state = aipc_observer.ObserverState()
        state.add_active_request({
            "task_id": "chatcmpl-a", "request_id": "chatcmpl-a",
            "start_time": 100.0, "prompt_tokens": 5000,
            "cache_hit_pct": 42.0,
        })
        self.assertEqual(state.attribute_vllm_cache(5000, 100), 0)
        self.assertEqual(
            state.snapshot()["active_requests"][0]["cache_hit_pct"], 42.0)

    def test_zero_vllm_gauges_prune_preexisting_active_rows(self):
        state = aipc_observer.ObserverState()
        state.add_active_request({
            "task_id": "chatcmpl-old",
            "request_id": "chatcmpl-old",
            "start_time": 100.0,
        })

        removed = state.prune_vllm_inactive_requests({
            "engine": "vllm",
            "available": True,
            "processing": 0,
            "queued": 0,
            "scraped_at": 200.0,
        })

        self.assertEqual(removed, 1)
        self.assertEqual(state.snapshot()["active_requests"], [])

    def test_busy_vllm_gauges_keep_active_rows(self):
        state = aipc_observer.ObserverState()
        state.add_active_request({
            "task_id": "chatcmpl-live",
            "request_id": "chatcmpl-live",
            "start_time": 100.0,
        })

        removed = state.prune_vllm_inactive_requests({
            "engine": "vllm",
            "available": True,
            "processing": 1,
            "queued": 0,
            "scraped_at": 200.0,
        })

        self.assertEqual(removed, 0)
        self.assertEqual(len(state.snapshot()["active_requests"]), 1)

    def test_zero_vllm_gauges_keep_rows_newer_than_scrape(self):
        state = aipc_observer.ObserverState()
        state.add_active_request({
            "task_id": "chatcmpl-new",
            "request_id": "chatcmpl-new",
            "start_time": 300.0,
        })

        removed = state.prune_vllm_inactive_requests({
            "engine": "vllm",
            "available": True,
            "processing": 0,
            "queued": 0,
            "scraped_at": 200.0,
        })

        self.assertEqual(removed, 0)
        self.assertEqual(len(state.snapshot()["active_requests"]), 1)

    def test_zero_vllm_gauges_keep_newborn_rows(self):
        # vLLM's running/waiting gauges lag the "Received request" log line by
        # up to a couple of seconds, and scraped_at is stamped after the HTTP
        # fetch — so a 0/0 scrape can postdate a row created for a request the
        # gauges haven't seen yet. Newborn rows must survive that scrape.
        state = aipc_observer.ObserverState()
        now = time.time()
        state.add_active_request({
            "task_id": "chatcmpl-newborn",
            "request_id": "chatcmpl-newborn",
            "start_time": now - 0.5,
        })

        removed = state.prune_vllm_inactive_requests({
            "engine": "vllm",
            "available": True,
            "processing": 0,
            "queued": 0,
            "scraped_at": now,
        })

        self.assertEqual(removed, 0)
        self.assertEqual(len(state.snapshot()["active_requests"]), 1)


class VllmLogTrackerTests(unittest.TestCase):
    # Real vLLM streaming shapes (see vllm/entrypoints/logger.py).
    RECV = ("(APIServer pid=1) INFO 06-14 17:27:48 [logger.py:65] Received "
            "request chatcmpl-abc: params: SamplingParams(temperature=0.7, "
            "max_tokens=512, top_p=0.9), lora_request: None.")
    DELTA1 = ("(APIServer pid=1) INFO 06-14 17:27:49 [logger.py:92] Generated "
              "response chatcmpl-abc (streaming delta): output: 'Hello', "
              "output_token_ids: [310, 716], finish_reason: None")
    DELTA2 = ("(APIServer pid=1) INFO 06-14 17:27:50 [logger.py:92] Generated "
              "response chatcmpl-abc (streaming delta): output: ' there', "
              "output_token_ids: [264], finish_reason: None")
    COMPLETE = ("(APIServer pid=1) INFO 06-14 17:27:50 [logger.py:92] Generated "
                "response chatcmpl-abc (streaming complete): output: 'Hello "
                "there, it doesn't stop', output_token_ids: None, "
                "finish_reason: streaming_complete")
    NONSTREAM = ("(APIServer pid=1) INFO 06-14 17:27:50 [logger.py:92] Generated "
                 "response chatcmpl-xyz: output: 'ok', output_token_ids: "
                 "[1, 2, 3], finish_reason: length")
    DEBUG_PROMPT = ("(APIServer pid=1) DEBUG 06-14 17:27:48 [logger.py:71] "
                    "Request chatcmpl-abc details: prompt: 'system\\nuser: "
                    "don\\'t stop', prompt_token_ids: [11, 22, 33], "
                    "prompt_embeds shape: None.")

    def setUp(self):
        self.state = aipc_observer.ObserverState()
        self.tracker = aipc_observer.VllmLogTracker(self.state)

    def test_arrival_creates_active_row_with_params(self):
        self.tracker.process_line(self.RECV)
        row = self.state.snapshot()["active_requests"][0]
        self.assertEqual(row["task_id"], "chatcmpl-abc")
        self.assertEqual(row["status"], "processing")
        self.assertEqual(row["max_tokens"], 512)
        self.assertAlmostEqual(row["temperature"], 0.7)

    def test_debug_prompt_before_arrival_is_attached_to_row(self):
        self.tracker.process_line(self.DEBUG_PROMPT)
        self.tracker.process_line(self.RECV)
        row = self.state.snapshot()["active_requests"][0]
        self.assertEqual(row["prompt_tokens"], 3)
        self.assertEqual(row["request_messages"][0]["role"], "prompt")
        self.assertIn("don't stop", row["request_messages"][0]["content"])
        self.assertIn("request_group_id", row)
        self.assertIn("system", row["request_detail_json"])

    def test_debug_prompt_after_arrival_updates_active_row(self):
        self.tracker.process_line(self.RECV)
        self.tracker.process_line(self.DEBUG_PROMPT)
        row = self.state.snapshot()["active_requests"][0]
        self.assertEqual(row["prompt_tokens"], 3)
        self.assertIn("don't stop", row["request_messages"][0]["content"])

    def test_streaming_accumulates_tokens_and_captures_output(self):
        self.tracker.process_line(self.RECV)
        self.tracker.process_line(self.DELTA1)
        self.tracker.process_line(self.DELTA2)
        self.tracker.process_line(self.COMPLETE)
        snap = self.state.snapshot()
        self.assertEqual(len(snap["active_requests"]), 0)
        row = snap["requests"][0]
        self.assertEqual(row["status"], "completed")
        # 2 (delta1) + 1 (delta2); the complete line's own ids are None.
        self.assertEqual(row["completion_tokens"], 3)
        # "streaming_complete" is normalized to a real finish reason.
        self.assertEqual(row["finish_reason"], "stop")
        # Output preview captured (apostrophe in repr unescaped).
        self.assertIn("doesn't stop", row["response_output"])
        self.assertGreaterEqual(row["total_ms"], 0)

    def test_streaming_delta_derives_prompt_tps_from_ttft(self):
        # vLLM logs nothing between arrival and first delta, so once the
        # first token lands, TTFT ~= prefill time and P t/s = PT / TTFT.
        self.tracker.process_line(self.DEBUG_PROMPT)  # PT = 3
        self.tracker.process_line(self.RECV)
        # Simulate a real prefill gap; in-process the delta lands <1ms later.
        self.tracker.active["chatcmpl-abc"]["start_time"] -= 0.5
        self.tracker.process_line(self.DELTA1)
        row = self.state.snapshot()["active_requests"][0]
        self.assertGreater(row["ttft_ms"], 0)
        self.assertAlmostEqual(
            row["prompt_tps"], 3 / (row["ttft_ms"] / 1000.0), delta=1.0)
        # Carried onto the completed row.
        self.tracker.process_line(self.COMPLETE)
        done = self.state.snapshot()["requests"][0]
        self.assertGreater(done["prompt_tps"], 0)

    def test_cache_attribution_restates_prompt_tps_over_computed_tokens(self):
        # P t/s derived at the first delta uses the full PT; once the metrics
        # poll attributes the prefix-cache share, only the tokens vLLM
        # actually prefilled count (PT 3, 2 cached -> 1 computed).
        self.tracker.process_line(self.DEBUG_PROMPT)  # PT = 3
        self.tracker.process_line(self.RECV)
        self.tracker.active["chatcmpl-abc"]["start_time"] -= 0.5
        self.tracker.process_line(self.DELTA1)
        before = self.state.snapshot()["active_requests"][0]["prompt_tps"]
        self.assertEqual(self.state.attribute_vllm_cache(3, 2), 1)
        row = self.state.snapshot()["active_requests"][0]
        self.assertEqual(row["cached_tokens"], 2)
        self.assertAlmostEqual(
            row["prompt_tps"], 1 / (row["ttft_ms"] / 1000.0), delta=0.5)
        self.assertAlmostEqual(row["prompt_tps"], before / 3, delta=0.5)
        # Completion keeps the corrected figure rather than re-inflating it.
        self.tracker.process_line(self.COMPLETE)
        done = self.state.snapshot()["requests"][0]
        self.assertAlmostEqual(done["prompt_tps"], row["prompt_tps"], delta=0.5)

    def test_streaming_delta_reinserts_pruned_row(self):
        # If the metrics pruner wrongly dropped a live row (gauge-lag race),
        # the next streaming delta must put it back, not silently update a
        # row that no longer exists.
        self.tracker.process_line(self.RECV)
        self.state.remove_active_request("chatcmpl-abc")
        self.tracker.process_line(self.DELTA1)
        rows = self.state.snapshot()["active_requests"]
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["task_id"], "chatcmpl-abc")
        self.assertEqual(rows[0]["completion_tokens"], 2)

    def test_delta_without_arrival_is_dropped(self):
        self.tracker.process_line(self.DELTA1)  # observer started mid-stream
        snap = self.state.snapshot()
        self.assertEqual(len(snap["active_requests"]), 0)
        self.assertEqual(len(snap["requests"]), 0)

    def test_nonstreaming_uses_inline_token_list_and_reason(self):
        self.tracker.process_line(self.NONSTREAM)
        row = self.state.snapshot()["requests"][0]
        self.assertEqual(row["completion_tokens"], 3)
        self.assertEqual(row["finish_reason"], "length")
        self.assertEqual(row["response_output"], "ok")

    def test_abort_marks_cancelled(self):
        self.tracker.process_line(
            self.NONSTREAM.replace("finish_reason: length", "finish_reason: abort"))
        self.assertEqual(self.state.snapshot()["requests"][0]["status"],
                         "cancelled")

    def test_count_ids_and_extract_output_helpers(self):
        self.assertEqual(aipc_observer._vllm_count_ids("output_token_ids: None"), 0)
        self.assertEqual(
            aipc_observer._vllm_count_ids("output_token_ids: [1, 2, 3]"), 3)
        self.assertEqual(
            aipc_observer._vllm_extract_output(self.NONSTREAM), "ok")

    def test_llama_endpoint_polling_gated_by_engine(self):
        # /slots and /props are llama.cpp-only; polling them under vLLM
        # just 404-spams the access log every 2s.
        self.assertTrue(aipc_observer.should_poll_llama_endpoints({}))
        self.assertTrue(aipc_observer.should_poll_llama_endpoints(
            {"image": "ghcr.io/anbeeld/beellama.cpp:server-cuda"}))
        self.assertFalse(aipc_observer.should_poll_llama_endpoints(
            {"compose_file": "models/m/vllm/compose/dual.yml"}))

    def test_log_tracker_routes_by_engine(self):
        # Unknown engine (model_info not populated yet) -> llama.cpp default;
        # a vLLM model_info routes to the vLLM tracker. Evaluating per line means
        # routing self-corrects once model_info lands mid-stream.
        self.assertIs(aipc_observer.log_tracker_for({}),
                      aipc_observer.request_tracker)
        self.assertIs(
            aipc_observer.log_tracker_for(
                {"compose_file": "models/m/vllm/compose/dual.yml"}),
            aipc_observer.vllm_log_tracker)


class VllmChatmlPromptTests(unittest.TestCase):
    """The DEBUG 'details' line carries the full rendered chat-template
    prompt; ChatML markers let us recover per-role messages instead of
    keeping only the head of the blob (which is always the same
    system/tools boilerplate for agent traffic)."""

    SYSTEM = "# Tools\n\nYou have access to the following functions:\n<tools>…"

    def _prompt(self, turns):
        parts = [f"<|im_start|>system\n{self.SYSTEM}<|im_end|>"]
        for role, text in turns:
            parts.append(f"<|im_start|>{role}\n{text}<|im_end|>")
        parts.append("<|im_start|>assistant\n")  # generation stub
        return "\n".join(parts)

    def test_chatml_prompt_parsed_into_role_messages(self):
        p = self._prompt([("user", "check the fan curve please"),
                          ("assistant", "done, curve looks fine"),
                          ("user", "now watch VRAM temps")])
        meta = aipc_observer._vllm_debug_prompt_metadata(repr(p), "None")
        roles = [m["role"] for m in meta["request_messages"]]
        # "meaningful only": system + assistant fold into the summary; only the
        # user turns are shown per-message.
        self.assertEqual(roles, ["user", "user"])
        # The tail (latest turn) must survive, not just the head.
        self.assertEqual(meta["request_messages"][-1]["content"],
                         "now watch VRAM temps")
        self.assertEqual(meta["request_message_count"], 4)
        # The assistant turn is folded into the session summary, not dropped.
        self.assertIn("curve looks fine", meta["request_session_summary"])

    def test_chatml_label_is_first_user_message_and_group_stable(self):
        p1 = self._prompt([("user", "monitor the deal page for RTX drops"),
                           ("assistant", "ok, watching")])
        p2 = self._prompt([("user", "monitor the deal page for RTX drops"),
                           ("assistant", "ok, watching"),
                           ("user", "also email me when it changes")])
        m1 = aipc_observer._vllm_debug_prompt_metadata(repr(p1), "None")
        m2 = aipc_observer._vllm_debug_prompt_metadata(repr(p2), "None")
        self.assertTrue(
            m1["request_group_label"].startswith("monitor the deal page"))
        # Later turns must not change the conversation's group id.
        self.assertEqual(m1["request_group_id"], m2["request_group_id"])

    def test_chatml_keeps_only_most_recent_messages(self):
        turns = []
        for i in range(20):
            turns.append(("user", f"turn {i}"))
            turns.append(("assistant", f"reply {i}"))
        meta = aipc_observer._vllm_debug_prompt_metadata(
            repr(self._prompt(turns)), "None")
        self.assertEqual(meta["request_message_count"], 41)  # system + 40
        # Only the user turns are shown (assistants folded), capped to the tail.
        self.assertEqual(len(meta["request_messages"]),
                         aipc_observer.MESSAGES_SHOWN_MAX)
        self.assertTrue(all(m["role"] == "user" for m in meta["request_messages"]))
        self.assertEqual(meta["request_messages"][-1]["content"], "turn 19")

    def test_non_chatml_prompt_falls_back_to_blob(self):
        meta = aipc_observer._vllm_debug_prompt_metadata(
            repr("just a plain completion prompt"), "[1, 2]")
        self.assertEqual(meta["request_messages"][0]["role"], "prompt")
        self.assertEqual(meta["request_message_count"], 1)
        self.assertEqual(meta["prompt_tokens"], 2)


class TraceLogTests(unittest.TestCase):
    """Lines that only appear under debug/trace logging."""

    def setUp(self):
        self.state = aipc_observer.ObserverState()
        self.tracker = aipc_observer.RequestTracker(self.state)

    def test_completion_post_status_is_counted(self):
        self.tracker.process_line(
            "0.06.1 I srv log_server_r: done request: "
            "POST /v1/chat/completions 172.18.0.1 200"
        )
        self.tracker.process_line(
            "0.07.1 I srv log_server_r: done request: "
            "POST /v1/chat/completions 172.18.0.1 500"
        )
        self.assertEqual(self.state.http_statuses, {"200": 1, "500": 1})
        snap = self.state.snapshot()
        self.assertEqual(snap["http_statuses"]["500"], 1)

    def test_observer_get_polling_is_ignored(self):
        self.tracker.process_line(
            "0.06.1 I srv log_server_r: done request: GET /slots 172.18.0.1 200"
        )
        self.assertEqual(self.state.http_statuses, {})

    def test_budget_hit_counts_only_non_natural_ends(self):
        self.tracker.process_line("I reasoning-budget: deactivated (natural end)")
        self.assertEqual(self.state.budget_hit_count, 0)
        self.tracker.process_line(
            "I reasoning-budget: deactivated (budget exhausted)"
        )
        self.assertEqual(self.state.budget_hit_count, 1)
        self.assertEqual(self.state.snapshot()["budget_hit_count"], 1)

    def test_adaptive_dm_and_graphs_reused_attach_to_task(self):
        self.tracker.process_line(
            "I slot launch_slot_: id 0 | task 100 | processing task"
        )
        self.tracker.process_line(
            "I slot print_timing: id 0 | task 100 | adaptive dm: fringe=0.44 n_max=24"
        )
        self.tracker.process_line(
            "I slot print_timing: id 0 | task 100 | graphs reused = 117"
        )
        req = self.tracker.active[100]
        self.assertEqual(req["dm_controller"], "fringe")
        self.assertAlmostEqual(req["dm_rate"], 0.44)
        self.assertEqual(req["draft_n_max"], 24)
        self.assertEqual(req["graphs_reused"], 117)

    def test_new_prompt_sets_early_prompt_tokens_on_live_row(self):
        self.tracker.process_line(
            "I slot launch_slot_: id 0 | task 100 | processing task"
        )
        self.tracker.process_line(
            "I slot update_slots: id 0 | task 100 | new prompt, n_ctx_slot = 102400,"
            " n_keep = 0, task.n_tokens = 5016"
        )
        self.assertEqual(self.tracker.active[100]["prompt_tokens"], 5016)
        self.assertEqual(self.state.active_requests[100]["prompt_tokens"], 5016)

    def test_new_prompt_does_not_overwrite_known_prompt_size(self):
        self.tracker.process_line(
            "I slot launch_slot_: id 0 | task 100 | processing task"
        )
        self.tracker.active[100]["prompt_tokens"] = 4000
        self.tracker.process_line(
            "I slot update_slots: id 0 | task 100 | new prompt, n_ctx_slot = 102400,"
            " n_keep = 0, task.n_tokens = 5016"
        )
        self.assertEqual(self.tracker.active[100]["prompt_tokens"], 4000)

    def test_cached_tokens_attach_to_live_row(self):
        self.tracker.process_line(
            "I slot launch_slot_: id 0 | task 100 | processing task"
        )
        self.tracker.process_line(
            "I slot update_slots: id 0 | task 100 | cached n_tokens = 4903,"
            " memory_seq_rm [4903, end)"
        )
        self.assertEqual(self.tracker.active[100]["cached_tokens"], 4903)


SWITCH_CATALOG = {
    "variants": {
        "eng/prod": {
            "status": "production",
            "model": "m1",
            "compose_path": "models/m1/eng/compose/dual/autoround-int4/fp8.yml",
        },
        "eng/cav": {"status": "caveats", "model": "m1"},
        "eng/exp": {"status": "experimental", "model": "m1"},
    },
    "defaults": {},
}


class ValidateSwitchTests(unittest.TestCase):
    def test_production_and_caveats_are_allowed(self):
        for key in ("eng/prod", "eng/cav"):
            entry = aipc_observer.validate_switch(key, SWITCH_CATALOG)
            self.assertEqual(entry["model"], "m1")

    def test_unknown_variant_is_rejected(self):
        with self.assertRaises(ValueError):
            aipc_observer.validate_switch("eng/nope", SWITCH_CATALOG)

    def test_experimental_needs_force(self):
        with self.assertRaises(ValueError):
            aipc_observer.validate_switch("eng/exp", SWITCH_CATALOG)
        aipc_observer.validate_switch("eng/exp", SWITCH_CATALOG, force=True)

    def test_missing_catalog_is_a_runtime_error(self):
        with self.assertRaises(RuntimeError):
            aipc_observer.validate_switch("eng/prod", {})

    def test_normalizes_compose_derived_variant_to_slug(self):
        catalog = {
            "variants": {
                "beellama/dflash": {
                    "status": "caveats",
                    "compose_path": (
                        "models/qwen3.6-27b/beellama/compose/single/"
                        "beellama-q5ks-dflash/dflash.yml"
                    ),
                }
            }
        }
        self.assertEqual(
            aipc_observer.normalize_switch_variant(
                "qwen3.6-27b/beellama/single/beellama-q5ks-dflash/dflash",
                catalog,
            ),
            "beellama/dflash",
        )

    def test_normalize_leaves_unknown_variant_for_validator_error(self):
        self.assertEqual(
            aipc_observer.normalize_switch_variant("eng/nope", SWITCH_CATALOG),
            "eng/nope",
        )


class CompareVariantCommandTests(unittest.TestCase):
    def test_resolves_compose_command_without_launching_variant(self):
        catalog = {
            "variants": {
                "eng/a": {
                    "status": "production",
                    "model": "m1",
                    "engine": "vllm",
                    "tp": 2,
                    "default_port": 8020,
                    "compose_path": "models/m1/eng/compose/dual/a.yml",
                },
                "eng/b": {
                    "status": "caveats",
                    "model": "m1",
                    "engine": "vllm",
                    "tp": 2,
                    "default_port": 8021,
                    "compose_path": "models/m1/eng/compose/dual/b.yml",
                },
            }
        }
        runner = FakeRunner(json.dumps({
            "services": {
                "model": {
                    "image": "example/model:latest",
                    "entrypoint": ["/bin/bash", "-lc"],
                    "command": "exec python -m server --max-model-len 262144",
                    "environment": {"VLLM_LOGGING_LEVEL": "INFO"},
                }
            }
        }))

        result = aipc_observer.compare_variant_commands(
            "/repo", ["eng/a", "eng/b"], catalog, runner=runner,
            help_info={
                "source": "vllm serve --help",
                "flags": {
                    "--max-model-len": {
                        "description": "Model context length.",
                        "aliases": ["--max-model-len"],
                    }
                },
            },
        )

        self.assertEqual([v["variant"] for v in result["variants"]],
                         ["eng/a", "eng/b"])
        self.assertEqual(result["variants"][0]["service"], "model")
        self.assertEqual(
            result["variants"][0]["command"],
            "exec python -m server --max-model-len 262144",
        )
        self.assertEqual(runner.calls[0]["cmd"][:4],
                         ["docker", "compose", "-f",
                          "models/m1/eng/compose/dual/a.yml"])
        self.assertEqual(runner.calls[0]["env"]["PORT"], "8020")
        self.assertEqual(runner.calls[1]["env"]["PORT"], "8021")
        self.assertEqual(result["help"]["source"], "vllm serve --help")
        by_flag = {row["flag"]: row for row in result["flag_matrix"]}
        self.assertEqual(
            by_flag["--max-model-len"]["description"],
            "Model context length.",
        )
        self.assertEqual(
            by_flag["--max-model-len"]["values"]["eng/a"], "262144"
        )

    def test_compare_requires_two_variants(self):
        with self.assertRaises(ValueError):
            aipc_observer.compare_variant_commands("/repo", ["eng/a"], {})


class _FakeProc:
    def __init__(self, stdout="", stderr="", returncode=0):
        self.stdout = stdout
        self.stderr = stderr
        self.returncode = returncode


class VllmHelpProbeTests(unittest.TestCase):
    # The flag-then-indented-prose layout vLLM's `serve --help=all` emits.
    HELP = (
        "  --dtype {auto,bfloat16,float16}\n"
        "                        Data type for model weights and activations.\n"
        "  --max-model-len MAX_MODEL_LEN\n"
        "                        Model context length.\n"
    )

    def setUp(self):
        aipc_observer._vllm_help_cache.clear()
        self.addCleanup(aipc_observer._vllm_help_cache.clear)

    def test_probes_throwaway_container_and_parses_descriptions(self):
        calls = []

        def runner(argv, **kw):
            calls.append(argv)
            return _FakeProc(stdout=self.HELP)

        info = aipc_observer._inspect_vllm_help("vllm/vllm-openai:v0.22.0",
                                                runner=runner)
        self.assertEqual(
            calls[0],
            ["docker", "run", "--rm", "--gpus", "all", "--entrypoint", "vllm",
             "vllm/vllm-openai:v0.22.0", "serve", "--help=all"],
        )
        self.assertEqual(
            info["flags"]["--dtype"]["description"],
            "Data type for model weights and activations.",
        )
        self.assertEqual(info["flag_count"], 2)

    def test_caches_success_by_image(self):
        calls = []

        def runner(argv, **kw):
            calls.append(argv)
            return _FakeProc(stdout=self.HELP)

        img = "vllm/vllm-openai:v0.22.0"
        aipc_observer._inspect_vllm_help(img, runner=runner)
        aipc_observer._inspect_vllm_help(img, runner=runner)
        self.assertEqual(len(calls), 1)

    def test_failure_returns_error_and_is_not_cached(self):
        attempts = []

        def failing(argv, **kw):
            attempts.append(argv)
            return _FakeProc(stderr="Failed to infer device type", returncode=1)

        img = "vllm/vllm-openai:v0.22.0"
        first = aipc_observer._inspect_vllm_help(img, runner=failing)
        self.assertIn("Failed to infer device type", first["error"])
        self.assertNotIn(img, aipc_observer._vllm_help_cache)

        def ok(argv, **kw):
            attempts.append(argv)
            return _FakeProc(stdout=self.HELP)

        retry = aipc_observer._inspect_vllm_help(img, runner=ok)
        self.assertEqual(retry["flag_count"], 2)
        self.assertEqual(len(attempts), 2)

    def test_dispatches_vllm_engine_to_image_probe(self):
        with mock.patch.object(
            aipc_observer, "_inspect_vllm_help",
            return_value={"flags": {}, "source": "stub"},
        ) as probe:
            aipc_observer.inspect_container_help(
                "vllm-running", ["bash", "-c", "exec vllm serve m"],
                engine="vllm", image="vllm/vllm-openai:v0.22.0",
            )
        probe.assert_called_once_with("vllm/vllm-openai:v0.22.0")


class SwitchModelTests(unittest.TestCase):
    def test_parses_setup_hint_from_preflight(self):
        hint = aipc_observer.parse_setup_hint(
            "preflight: MODEL_DIR=/models WEIGHT_KEY=m1:autoround-int4 "
            "bash scripts/setup.sh m1"
        )
        self.assertEqual(hint["model"], "m1")
        self.assertEqual(hint["weight_key"], "m1:autoround-int4")
        self.assertEqual(hint["model_dir"], "/models")

    def test_infers_setup_from_variant_compose_path(self):
        hint = aipc_observer.infer_variant_setup(
            SWITCH_CATALOG["variants"]["eng/prod"]
        )
        self.assertEqual(hint["model"], "m1")
        self.assertEqual(hint["weight_key"], "m1:autoround-int4")

    def test_install_variant_assets_runs_setup_with_weight_key(self):
        runner = FakeRunner()
        result = aipc_observer.install_variant_assets(
            "/repo", "eng/prod", SWITCH_CATALOG, runner=runner)
        call = runner.calls[0]
        self.assertTrue(result["installed"])
        self.assertEqual(call["cmd"][-3:], ["bash", "scripts/setup.sh", "m1"])
        self.assertEqual(call["cwd"], "/repo")
        self.assertEqual(call["env"]["WEIGHT_KEY"], "m1:autoround-int4")

    def test_variant_is_gguf_for_llamacpp_family(self):
        # Real catalog: engine="llama-cpp-local", compose_path=".../llama-cpp/..."
        self.assertTrue(
            aipc_observer.variant_is_gguf({
                "engine": "llama-cpp-local",
                "compose_path": "models/m/llama-cpp/compose/x/mtp.yml",
            })
        )
        # Real catalog: engine="llama-cpp-local", compose_path=".../ik-llama/..."
        self.assertTrue(
            aipc_observer.variant_is_gguf({
                "engine": "llama-cpp-local",
                "compose_path": "models/m/ik-llama/compose/x/mtp.yml",
            })
        )
        # Real catalog: engine="beellama-local", compose_path=".../beellama/..."
        self.assertTrue(
            aipc_observer.variant_is_gguf({
                "engine": "beellama-local",
                "compose_path": "models/m/beellama/compose/x/mtp.yml",
            })
        )
        # Legacy short engine names still match
        self.assertTrue(
            aipc_observer.variant_is_gguf({"engine": "ik-llama"})
        )
        self.assertTrue(
            aipc_observer.variant_is_gguf({"engine": "llamacpp"})
        )
        self.assertTrue(
            aipc_observer.variant_is_gguf({"engine": "beellama"})
        )

    def test_variant_is_gguf_false_for_vllm_sglang_empty(self):
        self.assertFalse(
            aipc_observer.variant_is_gguf({"engine": "vllm"})
        )
        self.assertFalse(
            aipc_observer.variant_is_gguf({"engine": "sglang"})
        )
        self.assertFalse(
            aipc_observer.variant_is_gguf({})
        )
        # Real vLLM catalog entry must NOT match
        self.assertFalse(
            aipc_observer.variant_is_gguf({
                "engine": "vllm-gemma-stable",
                "compose_path": "models/m/vllm/compose/x/y.yml",
            })
        )

    def test_install_gguf_sets_verify_glob(self):
        # Test with llama-cpp-local engine (real catalog shape for llamacpp/* variants)
        catalog = {
            "variants": {
                "llamacpp/mtp": {
                    "status": "caveats",
                    "model": "qwen3.6-27b",
                    "engine": "llama-cpp-local",
                    "compose_path": "models/qwen3.6-27b/llama-cpp/compose/single/mtp/mtp.yml",
                },
            },
            "defaults": {},
        }
        runner = FakeRunner()
        aipc_observer.install_variant_assets(
            "/repo", "llamacpp/mtp", catalog, runner=runner
        )
        env = runner.calls[0]["env"]
        self.assertEqual(env["VERIFY_GLOB_OVERRIDE"], "*.gguf")
        self.assertEqual(env["WEIGHT_VERIFY_GLOB"], "*.gguf")

    def test_install_gguf_ik_llama_sets_verify_glob(self):
        # Test with ik-llama (real catalog shape)
        catalog = {
            "variants": {
                "ik-llama/iq4ks-mtp": {
                    "status": "caveats",
                    "model": "qwen3.6-27b",
                    "engine": "llama-cpp-local",
                    "compose_path": "models/qwen3.6-27b/ik-llama/compose/single/iq4ks-mtp/mtp.yml",
                },
            },
            "defaults": {},
        }
        runner = FakeRunner()
        aipc_observer.install_variant_assets(
            "/repo", "ik-llama/iq4ks-mtp", catalog, runner=runner
        )
        env = runner.calls[0]["env"]
        self.assertEqual(env["VERIFY_GLOB_OVERRIDE"], "*.gguf")
        self.assertEqual(env["WEIGHT_VERIFY_GLOB"], "*.gguf")

    def test_install_vllm_does_not_set_verify_glob(self):
        catalog = {
            "variants": {
                "vllm/fp8": {
                    "status": "production",
                    "model": "m1",
                    "engine": "vllm-gemma-stable",
                    "compose_path": "models/m1/vllm/compose/dual/fp8.yml",
                },
            },
            "defaults": {},
        }
        runner = FakeRunner()
        aipc_observer.install_variant_assets(
            "/repo", "vllm/fp8", catalog, runner=runner
        )
        env = runner.calls[0]["env"]
        self.assertNotIn("VERIFY_GLOB_OVERRIDE", env)
        self.assertNotIn("WEIGHT_VERIFY_GLOB", env)

    def test_run_with_progress_reports_output_lines(self):
        lines = []
        output = aipc_observer._run_with_progress(
            [sys.executable, "-c", "print('setup one'); print('setup two')"],
            timeout=10,
            on_line=lines.append,
        )
        self.assertEqual(lines, ["setup one", "setup two"])
        self.assertIn("setup two", output)

    def test_run_with_progress_splits_on_cr(self):
        """Download tools use \\r for progress bars; each update should be a separate line."""
        lines = []
        # Simulate curl/wget style progress: updates separated by \r, final \n
        script = r"import sys; sys.stdout.write('10%\r50%\r100%\n'); sys.stdout.flush()"
        output = aipc_observer._run_with_progress(
            [sys.executable, "-c", script],
            timeout=10,
            on_line=lines.append,
        )
        self.assertEqual(lines, ["10%", "50%", "100%"])
        self.assertIn("100%", output)

    def test_runs_switch_sh_with_port_env(self):
        runner = FakeRunner()
        aipc_observer.switch_model("/repo", "eng/prod", 8020, runner=runner)
        call = runner.calls[0]
        self.assertEqual(call["cmd"][-3:], ["bash", "scripts/switch.sh", "eng/prod"])
        self.assertEqual(call["cwd"], "/repo")
        self.assertEqual(call["env"]["PORT"], "8020")
        self.assertEqual(call["env"]["READY_URL"],
                         "http://localhost:8020/v1/models")

    def test_force_flag_precedes_variant(self):
        runner = FakeRunner()
        aipc_observer.switch_model("/repo", "eng/exp", 8020, force=True,
                                   runner=runner)
        self.assertEqual(runner.calls[0]["cmd"][-2:], ["--force", "eng/exp"])


VLLM_CONFIG_JSON = (
    '{"services": {"svc": {"command": '
    '["--model", "/models/q", "--tensor-parallel-size", "2"], '
    '"image": "vllm/vllm-openai:v0.22.0"}}}'
)


class BootModelOnceTests(unittest.TestCase):
    def setUp(self):
        import tempfile

        self.saved_watchdog = aipc_observer._watchdog
        aipc_observer._watchdog = aipc_observer.WatchdogState()
        tmp = tempfile.NamedTemporaryFile(suffix=".yml", delete=False)
        tmp.close()
        self.override_path = tmp.name

    def tearDown(self):
        import os

        aipc_observer._watchdog = self.saved_watchdog
        os.unlink(self.override_path)

    def _boot(self, nvlink_mode=None, config_json=VLLM_CONFIG_JSON,
              preset="baseline"):
        import tempfile

        runner = FakeRunner(config_json)
        entry = {"compose_path": "models/m/vllm/compose/dual/fp8.yml"}
        self.logging_config_path = tempfile.mktemp(suffix=".json")
        aipc_observer.boot_model_once(
            "/repo", "vllm/dual", entry, 8020, preset=preset,
            runner=runner, override_path=self.override_path,
            nvlink_mode=nvlink_mode,
            logging_config_path=self.logging_config_path,
        )
        import json

        with open(self.override_path) as f:
            return json.load(f), runner

    def test_nvlink_mode_force_off_sets_env(self):
        override, _ = self._boot(nvlink_mode="force_off")
        env = override["services"]["svc"].get("environment") or {}
        self.assertEqual(env.get("NVLINK_MODE"), "force_off")

    def test_nvlink_mode_pcie_p2p_sets_env(self):
        override, _ = self._boot(nvlink_mode="pcie_p2p")
        env = override["services"]["svc"].get("environment") or {}
        self.assertEqual(env.get("NVLINK_MODE"), "pcie_p2p")

    def test_nvlink_mode_auto_does_not_set_env(self):
        override, _ = self._boot(nvlink_mode="auto")
        env = override["services"]["svc"].get("environment") or {}
        self.assertNotIn("NVLINK_MODE", env)

    def test_nvlink_mode_none_does_not_set_env(self):
        override, _ = self._boot(nvlink_mode=None)
        env = override["services"]["svc"].get("environment") or {}
        self.assertNotIn("NVLINK_MODE", env)

    def test_vllm_debug_boot_mounts_scoped_logging_config(self):
        import json
        import os

        override, _ = self._boot(preset="debug")
        svc = override["services"]["svc"]
        env = svc.get("environment") or {}
        self.assertNotIn("VLLM_LOGGING_LEVEL", env)
        self.assertEqual(
            env["VLLM_LOGGING_CONFIG_PATH"], self.logging_config_path)
        self.assertIn(
            f"{self.logging_config_path}:{self.logging_config_path}:ro",
            svc["volumes"],
        )
        self.assertTrue(os.path.exists(self.logging_config_path))
        with open(self.logging_config_path) as f:
            cfg = json.load(f)
        self.assertEqual(cfg["loggers"]["vllm.entrypoints"]["level"], "DEBUG")
        os.unlink(self.logging_config_path)

    def test_stops_different_compose_project_after_config_before_boot(self):
        runner = FakeRunner(CONFIG_JSON)
        entry = {
            "compose_path": "models/m1/eng/compose/dual/new/fp8.yml",
        }
        running = dict(MODEL_INFO)

        aipc_observer.boot_model_once(
            "/repo", "eng/new", entry, 8020, runner=runner,
            cache_ram=False, override_path=self.override_path,
            running_model_info=running,
            catalog={"variants": {}},
        )

        self.assertEqual(len(runner.calls), 3)
        self.assertIn("config", runner.calls[0]["cmd"])
        self.assertEqual(runner.calls[1]["cmd"][-1], "down")
        self.assertIn("up", runner.calls[2]["cmd"])

    def test_same_compose_project_is_recreated_without_explicit_stop(self):
        config_json = '{"name": "q", "services": ' \
                      '{"svc": {"command": ["--ctx-size", "102400"], ' \
                      '"image": "example/model:latest"}}}'
        runner = FakeRunner(config_json)
        compose_path = "models/m1/eng/compose/dual/new/fp8.yml"
        entry = {"compose_path": compose_path}
        running = dict(MODEL_INFO)
        running["compose_file"] = f"/repo/{compose_path},/tmp/observer.yml"

        aipc_observer.boot_model_once(
            "/repo", "eng/new", entry, 8020, runner=runner,
            cache_ram=False, override_path=self.override_path,
            running_model_info=running,
            catalog={"variants": {}},
        )

        self.assertEqual(len(runner.calls), 2)
        self.assertIn("config", runner.calls[0]["cmd"])
        self.assertIn("up", runner.calls[1]["cmd"])

    def test_same_compose_file_with_different_project_is_stopped(self):
        config_json = '{"name": "target", "services": ' \
                      '{"svc": {"command": ["--ctx-size", "102400"], ' \
                      '"image": "example/model:latest"}}}'
        runner = FakeRunner(config_json)
        compose_path = "models/m1/eng/compose/dual/new/fp8.yml"
        running = dict(MODEL_INFO)
        running["compose_file"] = f"/repo/{compose_path}"
        running["project"] = "other"

        aipc_observer.boot_model_once(
            "/repo", "eng/new", {"compose_path": compose_path}, 8020,
            runner=runner, cache_ram=False, override_path=self.override_path,
            running_model_info=running, catalog={"variants": {}},
        )

        self.assertEqual(runner.calls[1]["cmd"][-1], "down")
        self.assertIn("up", runner.calls[2]["cmd"])

    def test_same_compose_file_without_running_project_is_stopped(self):
        config_json = '{"name": "target", "services": ' \
                      '{"svc": {"command": ["--ctx-size", "102400"], ' \
                      '"image": "example/model:latest"}}}'
        runner = FakeRunner(config_json)
        compose_path = "models/m1/eng/compose/dual/new/fp8.yml"
        running = dict(MODEL_INFO)
        running["compose_file"] = f"/repo/{compose_path}"
        running["project"] = None

        aipc_observer.boot_model_once(
            "/repo", "eng/new", {"compose_path": compose_path}, 8020,
            runner=runner, cache_ram=False, override_path=self.override_path,
            running_model_info=running, catalog={"variants": {}},
        )

        self.assertEqual(runner.calls[1]["cmd"][-1], "down")

    def test_refreshes_port_owner_after_target_preparation(self):
        owner = {"info": dict(MODEL_INFO)}
        live = dict(MODEL_INFO)
        live.update({
            "container": "live-owner",
            "compose_file": "/live/compose.yml",
            "working_dir": "/live",
            "project": "live",
        })

        class OwnerChangingRunner(FakeRunner):
            def __call__(self, cmd, **kwargs):
                result = super().__call__(cmd, **kwargs)
                if "config" in cmd:
                    owner["info"] = live
                return result

        runner = OwnerChangingRunner(CONFIG_JSON)
        aipc_observer.boot_model_once(
            "/repo", "eng/new",
            {"compose_path": "models/m1/new/fp8.yml"}, 8020,
            runner=runner, cache_ram=False, override_path=self.override_path,
            running_model_info=dict(MODEL_INFO),
            running_model_info_getter=lambda: owner["info"],
            catalog={"variants": {}},
        )

        down = runner.calls[1]
        self.assertIn("/live/compose.yml", down["cmd"])
        self.assertEqual(down["cwd"], "/live")

    def test_running_relative_compose_path_uses_its_working_directory(self):
        config_json = '{"name": "q", "services": ' \
                      '{"svc": {"command": ["--ctx-size", "102400"], ' \
                      '"image": "example/model:latest"}}}'
        runner = FakeRunner(config_json)
        target = "/repo/models/m1/fp8.yml"
        running = dict(MODEL_INFO)
        running.update({
            "compose_file": "fp8.yml",
            "working_dir": "/repo/models/m1",
            "project": "q",
        })

        aipc_observer.boot_model_once(
            "/repo", "eng/new", {"compose_path": target}, 8020,
            runner=runner, cache_ram=False, override_path=self.override_path,
            running_model_info=running, catalog={"variants": {}},
        )

        self.assertEqual(len(runner.calls), 2)
        self.assertIn("up", runner.calls[1]["cmd"])

    def test_failed_boot_clears_watchdog_suppression_after_stop(self):
        class FailUpRunner(FakeRunner):
            def __call__(self, cmd, **kwargs):
                result = super().__call__(cmd, **kwargs)
                if "up" in cmd:
                    raise RuntimeError("boot failed")
                return result

        runner = FailUpRunner(CONFIG_JSON)
        with self.assertRaisesRegex(RuntimeError, "boot failed"):
            aipc_observer.boot_model_once(
                "/repo", "eng/new",
                {"compose_path": "models/m1/new/fp8.yml"}, 8020,
                runner=runner, cache_ram=False,
                override_path=self.override_path,
                running_model_info=dict(MODEL_INFO), catalog={"variants": {}},
            )

        self.assertFalse(aipc_observer._watchdog.deliberately_stopped)


class EntrypointOnlyComposeTests(unittest.TestCase):
    """Variants whose compose service has an entrypoint but no command
    (Strata): presets can't apply, and nothing may assume a server CLI."""

    CONFIG = json.dumps({"name": "ista-iq3s", "services": {"strata": {
        "entrypoint": ["/usr/bin/tini", "--", "/bin/sh", "/launch.sh"],
        "command": None, "image": "ghcr.io/niko1221/strata"}}})
    ENTRY = {"compose_path": "models/m/strata/compose/single/q/d.yml"}

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.override_path = os.path.join(self.tmp.name, "override.yml")
        self.repo = os.path.join(self.tmp.name, "repo")
        os.makedirs(os.path.join(self.repo, "scripts", "lib"))
        env = mock.patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("MODEL_DIR", None)

    def _save_model_dir(self, value):
        # Same contract as club-3090's resolver: print the value, or exit 1.
        body = f"echo {value}" if value else "return 1"
        with open(os.path.join(
                self.repo, "scripts/lib/club-config.sh"), "w") as f:
            f.write("club_config_get() { %s; }\n" % body)

    def _runner(self):
        fake = FakeRunner(self.CONFIG)

        def run(cmd, **kwargs):
            if "bash" in cmd:
                return aipc_observer._run(cmd, **kwargs)
            return fake(cmd, **kwargs)

        run.calls = fake.calls
        return run

    def _boot(self, **kwargs):
        runner = self._runner()
        result = aipc_observer.boot_model_once(
            self.repo, "strata/m", self.ENTRY, 8020, runner=runner,
            override_path=self.override_path, **kwargs)
        with open(self.override_path) as f:
            svc = json.load(f)["services"]["strata"]
        return result, svc, runner.calls[-1]

    def test_debug_boot_falls_back_to_baseline_and_reports_it(self):
        result, svc, up = self._boot(preset="debug", cache_ram=True)
        self.assertIn("up", up["cmd"])
        self.assertNotIn("command", svc)
        self.assertEqual(
            svc["labels"][aipc_observer.OBSERVER_PRESET_LABEL], "baseline")
        self.assertEqual(result["preset"], "baseline")
        self.assertFalse(result["cache_ram"])
        self.assertIn("metrics", result["dropped_capabilities"])
        self.assertIn("ram_cache", result["dropped_capabilities"])

    def test_boot_passes_saved_model_dir(self):
        self._save_model_dir("/home/u/models")
        _, _, up = self._boot(cache_ram=False)
        self.assertEqual(up["env"]["MODEL_DIR"], "/home/u/models")

    def test_environment_model_dir_wins_over_saved_one(self):
        self._save_model_dir("/saved")
        os.environ["MODEL_DIR"] = "/from-env"
        _, _, up = self._boot(cache_ram=False)
        self.assertEqual(up["env"]["MODEL_DIR"], "/from-env")

    def test_unset_model_dir_is_left_to_the_compose_default(self):
        self._save_model_dir(None)
        _, _, up = self._boot(cache_ram=False)
        self.assertNotIn("MODEL_DIR", up["env"])

    def test_restart_works_without_command_or_models_mount(self):
        self._save_model_dir("/home/u/models")
        info = {"container": "strata-m", "image": "img", "command": [],
                "compose_file": "/r/d.yml", "service": "strata",
                "working_dir": "/r", "host_port": "8020"}
        runner = self._runner()
        with mock.patch.dict(aipc_observer._config, model_repo=self.repo):
            result = aipc_observer.restart_model(
                "debug", model_info=info, runner=runner, cache_ram=True,
                override_path=self.override_path)
        self.assertEqual(result["preset"], "baseline")
        self.assertIn("metrics", result["dropped_capabilities"])
        self.assertEqual(
            runner.calls[-1]["env"]["MODEL_DIR"], "/home/u/models")

    def _inspect(self, cmd):
        data = {"image": "img", "cmd": cmd, "entrypoint": ["/launch.sh"],
                "labels": {}, "env": ["API_KEY=hunter2"]}
        with mock.patch.object(
                aipc_observer.subprocess, "run",
                return_value=_Completed(stdout=json.dumps(data))), \
             mock.patch.object(aipc_observer, "inspect_container_help",
                               return_value=None) as probe:
            return aipc_observer.inspect_container("c"), probe

    def test_help_is_never_run_through_a_launcher_entrypoint(self):
        info, probe = self._inspect(None)
        probe.assert_not_called()
        self.assertFalse(info["cache_ram_supported"])
        _, probe = self._inspect(["--ctx-size", "1"])
        probe.assert_called_once()

    def test_api_key_is_not_published_in_model_info(self):
        info, _ = self._inspect(None)
        self.assertNotIn("hunter2", json.dumps(info))


class EngineAuthTests(unittest.TestCase):
    """Local engines that answer 401 until they get their container's key."""

    def setUp(self):
        self.seen = seen = []
        self.key = "k1"
        test = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                auth = self.headers.get("Authorization")
                seen.append(auth)
                ok = auth == f"Bearer {test.key}"
                body = b'{"data": [{"id": "muse"}]}' if ok else b"{}"
                self.send_response(200 if ok else 401)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        self.server = http.server.ThreadingHTTPServer(
            ("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        for patch in (
            mock.patch.dict(aipc_observer._engine_api_keys, clear=True),
            mock.patch.object(aipc_observer, "detect_container",
                              return_value="strata-m"),
        ):
            patch.start()
            self.addCleanup(patch.stop)

    def _container_key(self, getter):
        return mock.patch.object(
            aipc_observer, "container_api_key", side_effect=getter)

    def test_ready_wait_and_model_name_use_the_container_key(self):
        with self._container_key(lambda name: self.key) as lookup:
            aipc_observer.wait_until_serving(
                self.port, timeout=5, interval=0.01)
            self.assertEqual(aipc_observer.detect_model(self.port), "muse")
        self.assertEqual(self.seen, [None, "Bearer k1", "Bearer k1"])
        lookup.assert_called_once()

    def test_changed_key_is_looked_up_again(self):
        with self._container_key(lambda name: self.key):
            self.assertEqual(aipc_observer.detect_model(self.port), "muse")
            self.key = "k2"
            self.assertEqual(aipc_observer.detect_model(self.port), "muse")

    def test_no_key_to_offer_reads_as_unavailable(self):
        with self._container_key(lambda name: None):
            self.assertIsNone(aipc_observer.detect_model(self.port))
        self.assertEqual(self.seen, [None])

    def test_container_api_key_reads_llama_cpp_name(self):
        for value, want in (("abc", "abc"), ("abc, def", "abc"), ("", None)):
            env = json.dumps(["LLAMA_API_KEY=" + value])
            self.assertEqual(aipc_observer.container_api_key(
                "c", runner=lambda *a, **k: env), want)

    def test_container_api_key_reads_container_env(self):
        runner = mock.Mock(return_value='["PATH=/bin", "API_KEY=abc=1"]')
        self.assertEqual(
            aipc_observer.container_api_key("c", runner=runner), "abc=1")
        runner.return_value = "null"
        self.assertIsNone(aipc_observer.container_api_key("c", runner=runner))


class CurrentRunningModelInfoTests(unittest.TestCase):
    def test_refreshes_metadata_for_container_currently_owning_port(self):
        stale = dict(MODEL_INFO)
        live = dict(MODEL_INFO)
        live.update({"container": "live-owner", "compose_file": "/live.yml"})

        result = aipc_observer.current_running_model_info(
            8020, stale, detector=lambda port: "live-owner",
            inspector=lambda name: live,
        )

        self.assertEqual(result["container"], "live-owner")
        self.assertEqual(result["compose_file"], "/live.yml")


class SwitchWorkerTests(unittest.TestCase):
    def setUp(self):
        import tempfile

        # The worker releases the module control lock; hold it like the
        # endpoint does before handing off.
        self.assertTrue(aipc_observer._control_lock.acquire(blocking=False))
        self.saved_status = aipc_observer.state.control_status
        self.saved_installed_assets = dict(aipc_observer.state.installed_assets)
        self.saved_model_info = dict(aipc_observer.state.model_info)
        self.saved_container = aipc_observer.state.container_name
        self.saved_watchdog = aipc_observer._watchdog
        aipc_observer.state.set_model_info({})
        aipc_observer.state.set_container(None)
        aipc_observer._watchdog = aipc_observer.WatchdogState()
        # Never touch the real OVERRIDE_FILE: on the deploy host it exists
        # root-owned (written by the daemon), so tests must use their own.
        tmp = tempfile.NamedTemporaryFile(suffix=".yml", delete=False)
        tmp.close()
        self.override_path = tmp.name

    def tearDown(self):
        import os

        if aipc_observer._control_lock.locked():
            aipc_observer._control_lock.release()
        aipc_observer.state.set_control_status(self.saved_status)
        aipc_observer.state.installed_assets = self.saved_installed_assets
        aipc_observer.state.set_model_info(self.saved_model_info)
        aipc_observer.state.set_container(self.saved_container)
        aipc_observer._watchdog = self.saved_watchdog
        os.unlink(self.override_path)

    def test_switch_stops_running_different_model_before_boot(self):
        runner = FakeRunner(CONFIG_JSON)
        aipc_observer.state.set_catalog(SWITCH_CATALOG)
        aipc_observer.state.set_model_info(dict(MODEL_INFO))
        aipc_observer.state.set_container(MODEL_INFO["container"])

        aipc_observer._switch_worker(
            "/repo", "eng/prod", "baseline", 8020, False, runner=runner,
            override_path=self.override_path,
            ready_waiter=lambda port: 0.0,
        )

        self.assertTrue(aipc_observer.state.control_status["ok"])
        self.assertIn("config", runner.calls[0]["cmd"])
        self.assertEqual(runner.calls[1]["cmd"][-1], "down")
        self.assertIn("up", runner.calls[2]["cmd"])

    def test_install_retry_stops_running_different_model_before_boot(self):
        runner = FakeRunner(CONFIG_JSON)
        aipc_observer.state.set_catalog(SWITCH_CATALOG)
        aipc_observer.state.set_model_info(dict(MODEL_INFO))
        aipc_observer.state.set_container(MODEL_INFO["container"])

        aipc_observer._install_worker(
            "/repo", "eng/prod", "baseline", 8020, False, True, {},
            runner=runner, override_path=self.override_path,
            ready_waiter=lambda port: 0.0,
        )

        self.assertTrue(aipc_observer.state.control_status["ok"])
        self.assertIn("scripts/setup.sh", runner.calls[0]["cmd"])
        self.assertIn("config", runner.calls[1]["cmd"])
        self.assertEqual(runner.calls[2]["cmd"][-1], "down")
        self.assertIn("up", runner.calls[3]["cmd"])

    def test_readiness_failure_clears_watchdog_suppression(self):
        runner = FakeRunner(CONFIG_JSON)
        aipc_observer.state.set_catalog(SWITCH_CATALOG)
        aipc_observer.state.set_model_info(dict(MODEL_INFO))
        aipc_observer.state.set_container(MODEL_INFO["container"])

        aipc_observer._switch_worker(
            "/repo", "eng/prod", "baseline", 8020, False, runner=runner,
            override_path=self.override_path,
            ready_waiter=lambda port: (_ for _ in ()).throw(
                RuntimeError("never became ready")
            ),
        )

        self.assertFalse(aipc_observer.state.control_status["ok"])
        self.assertFalse(aipc_observer._watchdog.deliberately_stopped)

    def test_install_retry_readiness_failure_clears_watchdog_suppression(self):
        runner = FakeRunner(CONFIG_JSON)
        aipc_observer.state.set_catalog(SWITCH_CATALOG)
        aipc_observer.state.set_model_info(dict(MODEL_INFO))
        aipc_observer.state.set_container(MODEL_INFO["container"])

        aipc_observer._install_worker(
            "/repo", "eng/prod", "baseline", 8020, False, True, {},
            runner=runner, override_path=self.override_path,
            ready_waiter=lambda port: (_ for _ in ()).throw(
                RuntimeError("never became ready")
            ),
        )

        self.assertFalse(aipc_observer.state.control_status["ok"])
        self.assertFalse(aipc_observer._watchdog.deliberately_stopped)

    def test_baseline_switch_still_reups_for_log_rotation(self):
        runner = FakeRunner(CONFIG_JSON)
        aipc_observer.state.set_catalog(SWITCH_CATALOG)
        aipc_observer._switch_worker(
            "/repo", "eng/prod", "baseline", 8020, False, runner=runner,
            info_getter=lambda port: dict(MODEL_INFO),
            override_path=self.override_path,
            ready_waiter=lambda port: 0.0,
        )
        status = aipc_observer.state.control_status
        self.assertTrue(status["done"])
        self.assertTrue(status["ok"])
        self.assertFalse(aipc_observer._control_lock.locked())
        # Single boot_model_once call: compose config + compose up
        self.assertEqual(len(runner.calls), 2)
        self.assertIn("config", runner.calls[0]["cmd"])
        up_cmd = runner.calls[1]["cmd"]
        self.assertIn("up", up_cmd)
        self.assertIn(self.override_path, up_cmd)

    def test_nvlink_mode_flows_to_override(self):
        import json

        runner = FakeRunner(CONFIG_JSON)
        aipc_observer.state.set_catalog(SWITCH_CATALOG)
        aipc_observer._switch_worker(
            "/repo", "eng/prod", "baseline", 8020, False, runner=runner,
            override_path=self.override_path,
            ready_waiter=lambda port: 0.0,
            nvlink_mode="force_off",
        )
        self.assertTrue(aipc_observer.state.control_status["ok"])
        with open(self.override_path) as f:
            override = json.load(f)
        env = override["services"]["svc"].get("environment") or {}
        self.assertEqual(env.get("NVLINK_MODE"), "force_off")

    def test_preset_switch_resolves_config_then_reups(self):
        runner = FakeRunner(CONFIG_JSON)
        aipc_observer._switch_worker(
            "/repo", "eng/prod", "insight", 8020, False, runner=runner,
            info_getter=lambda port: dict(MODEL_INFO),
            override_path=self.override_path,
            ready_waiter=lambda port: 0.0,
        )
        self.assertTrue(aipc_observer.state.control_status["ok"])
        # switch.sh + compose config + compose up.
        self.assertEqual(len(runner.calls), 3)
        self.assertIn("config", runner.calls[1]["cmd"])
        self.assertIn("up", runner.calls[2]["cmd"])

    def test_failed_switch_reports_error_and_releases_lock(self):
        def failing_runner(cmd, env=None, cwd=None, timeout=600, input_text=None):
            raise RuntimeError(
                "preflight: MODEL_DIR=/models WEIGHT_KEY=m1:autoround-int4 "
                "bash scripts/setup.sh m1"
            )

        aipc_observer._switch_worker("/repo", "eng/prod", "baseline", 8020,
                                     False, runner=failing_runner)
        status = aipc_observer.state.control_status
        self.assertTrue(status["done"])
        self.assertFalse(status["ok"])
        self.assertIn("setup.sh m1", status["detail"])
        self.assertEqual(status["install_hint"]["model"], "m1")
        self.assertEqual(status["install_hint"]["weight_key"], "m1:autoround-int4")
        self.assertEqual(status["install_hint"]["variant"], "eng/prod")
        self.assertFalse(aipc_observer._control_lock.locked())

    def test_install_worker_marks_variant_installed(self):
        runner = FakeRunner()
        aipc_observer.state.set_catalog(SWITCH_CATALOG)
        aipc_observer._install_worker(
            "/repo", "eng/prod", "baseline", 8020, False, False,
            {}, runner=runner,
        )
        status = aipc_observer.state.control_status
        self.assertTrue(status["ok"])
        self.assertEqual(status["installed_variant"], "eng/prod")
        self.assertIn("eng/prod", aipc_observer.state.installed_assets)
        self.assertEqual(
            aipc_observer.state.installed_assets["eng/prod"]["weight_key"],
            "m1:autoround-int4",
        )
        self.assertFalse(aipc_observer._control_lock.locked())

    def test_snapshot_reports_control_fields(self):
        st = aipc_observer.ObserverState()
        st.set_control_status({"action": "switch", "done": False})
        snap = st.snapshot()
        self.assertEqual(snap["control_status"]["action"], "switch")
        self.assertTrue(snap["control_busy"])


class LastStartTests(unittest.TestCase):
    """Tests for the merged install+start last_start tracking."""

    def test_start_run_clears_log_and_sets_metadata(self):
        st = aipc_observer.ObserverState()
        st.append_start_log("stale line")
        st.start_run("start", "eng/prod", "debug", True)
        self.assertEqual(st.last_start["action"], "start")
        self.assertEqual(st.last_start["variant"], "eng/prod")
        self.assertEqual(st.last_start["preset"], "debug")
        self.assertTrue(st.last_start["cache_ram"])
        self.assertIsNotNone(st.last_start["started_at"])
        self.assertIsNone(st.last_start["finished_at"])
        self.assertIsNone(st.last_start["ok"])
        # Log was cleared.
        self.assertEqual(list(st.last_start_log), [])

    def test_append_start_log_adds_lines(self):
        st = aipc_observer.ObserverState()
        st.append_start_log("line one")
        st.append_start_log("line two  ")
        self.assertEqual(list(st.last_start_log), ["line one", "line two"])

    def test_finish_run_sets_completion_fields(self):
        st = aipc_observer.ObserverState()
        st.start_run("start", "eng/prod", "debug", False)
        st.finish_run(True, "all good")
        self.assertIsNotNone(st.last_start["finished_at"])
        self.assertTrue(st.last_start["ok"])
        self.assertEqual(st.last_start["detail"], "all good")

    def test_snapshot_includes_last_start_with_log(self):
        st = aipc_observer.ObserverState()
        st.start_run("start", "eng/prod", "baseline", False)
        st.append_start_log("step 1")
        st.append_start_log("step 2")
        st.finish_run(True, "done")
        snap = st.snapshot()
        ls = snap["last_start"]
        self.assertEqual(ls["variant"], "eng/prod")
        self.assertEqual(ls["preset"], "baseline")
        self.assertEqual(ls["ok"], True)
        self.assertEqual(ls["log"], ["step 1", "step 2"])

    def test_snapshot_empty_last_start(self):
        st = aipc_observer.ObserverState()
        snap = st.snapshot()
        self.assertIn("last_start", snap)
        self.assertEqual(snap["last_start"]["log"], [])

    def test_install_worker_retry_populates_last_start(self):
        import tempfile

        self.assertTrue(aipc_observer._control_lock.acquire(blocking=False))
        tmp = tempfile.NamedTemporaryFile(suffix=".yml", delete=False)
        tmp.close()
        try:
            runner = FakeRunner(CONFIG_JSON)
            aipc_observer.state.set_catalog(SWITCH_CATALOG)
            aipc_observer._install_worker(
                "/repo", "eng/prod", "baseline", 8020, False, True,
                {}, runner=runner,
                info_getter=lambda port: dict(MODEL_INFO),
                override_path=tmp.name,
                ready_waiter=lambda port: 0.0,
            )
            ls = aipc_observer.state.last_start
            self.assertIsNotNone(ls["started_at"])
            self.assertTrue(ls["ok"])
            self.assertEqual(ls["variant"], "eng/prod")
            self.assertEqual(ls["preset"], "baseline")
            self.assertGreater(len(list(aipc_observer.state.last_start_log)), 0)
        finally:
            import os

            if aipc_observer._control_lock.locked():
                aipc_observer._control_lock.release()
            os.unlink(tmp.name)

    def test_switch_worker_failure_sets_last_start_ok_false(self):
        self.assertTrue(aipc_observer._control_lock.acquire(blocking=False))
        try:
            def failing_runner(cmd, env=None, cwd=None, timeout=600, input_text=None):
                raise RuntimeError("switch failed: no such variant")

            aipc_observer._switch_worker(
                "/repo", "eng/prod", "debug", 8020, False,
                runner=failing_runner,
            )
            ls = aipc_observer.state.last_start
            self.assertFalse(ls["ok"])
            self.assertIn("no such variant", ls["detail"])
        finally:
            if aipc_observer._control_lock.locked():
                aipc_observer._control_lock.release()

    def test_install_progress_callback_logs_every_line(self):
        """Lines inside the throttle window must still appear in last_start_log.

        The progress callback appends every raw line to last_start_log BEFORE
        the 0.75s throttle check. This test fires several lines in rapid
        succession (all within the throttle window) and verifies none are
        dropped from the log.
        """
        self.assertTrue(aipc_observer._control_lock.acquire(blocking=False))
        try:
            aipc_observer.state.set_catalog(SWITCH_CATALOG)

            def fake_rwp(cmd, env=None, cwd=None, timeout=None, on_line=None):
                for i in range(5):
                    on_line(f"download line {i}")
                return ""

            with mock.patch.object(
                aipc_observer, "_run_with_progress", fake_rwp
            ):
                aipc_observer._install_worker(
                    "/repo", "eng/prod", "baseline", 8020, False, False,
                    {}, runner=aipc_observer._run,
                )

            log = list(aipc_observer.state.last_start_log)
            # All 5 rapid lines must be present — throttling only gates
            # _set_control_status, not the log append.
            for i in range(5):
                self.assertIn(f"download line {i}", log)
        finally:
            if aipc_observer._control_lock.locked():
                aipc_observer._control_lock.release()

    def test_snapshot_log_is_a_list_not_deque(self):
        st = aipc_observer.ObserverState()
        st.start_run("start", "v", "baseline", False)
        st.append_start_log("x")
        snap = st.snapshot()
        self.assertIsInstance(snap["last_start"]["log"], list)


class DiskstatsParseTests(unittest.TestCase):
    SAMPLE = (
        "   8       0 sda 100 0 2048 50 0 0 0 0 0 0 0\n"
        "   8       1 sda1 10 0 512 5 0 0 0 0 0 0 0\n"  # partition: skipped
        " 259       0 nvme0n1 200 0 4096 60 0 0 0 0 0 0 0\n"
        " 259       1 nvme0n1p1 20 0 1024 6 0 0 0 0 0 0 0\n"  # partition: skipped
        "   7       0 loop0 1 0 8 0 0 0 0 0 0 0 0\n"  # loop: skipped
    )

    def test_sums_only_whole_disks(self):
        # (2048 + 4096) sectors * 512 bytes.
        self.assertEqual(
            aipc_observer.read_disk_read_bytes(self.SAMPLE),
            (2048 + 4096) * 512,
        )

    def test_empty_input(self):
        self.assertEqual(aipc_observer.read_disk_read_bytes(""), 0)
        self.assertEqual(aipc_observer.read_disk_read_bytes(None), 0)

    def test_meminfo_to_bytes(self):
        mem = aipc_observer.parse_meminfo(
            "MemTotal:       32000 kB\nCached:          1024 kB\n"
            "MemAvailable:    8000 kB\n"
        )
        self.assertEqual(mem["Cached"], 1024 * 1024)
        self.assertEqual(mem["MemAvailable"], 8000 * 1024)


class EngineLoadLineTests(unittest.TestCase):
    def test_vllm_weights_load(self):
        self.assertEqual(
            aipc_observer.parse_engine_load_line(
                "INFO ... Loading model weights took 12.34 seconds"),
            ("weights_load", 12.34),
        )

    def test_vllm_model_loading_gib(self):
        # Real v0.22 line: "Model loading took 13.32 GiB memory and 31.48 seconds".
        self.assertEqual(
            aipc_observer.parse_engine_load_line(
                "Model loading took 13.32 GiB memory and 31.48 seconds"),
            ("weights_load", 31.48),
        )

    def test_vllm_dynamo_compile(self):
        self.assertEqual(
            aipc_observer.parse_engine_load_line(
                "Dynamo bytecode transform time: 3.47 s"),
            ("compile", 3.47),
        )

    def test_vllm_graph_capture(self):
        self.assertEqual(
            aipc_observer.parse_engine_load_line(
                "Graph capturing finished in 2 secs, took 0.06 GiB"),
            ("cuda_graphs", 2.0),
        )

    def test_vllm_init_engine(self):
        self.assertEqual(
            aipc_observer.parse_engine_load_line(
                "init engine (profile, create kv cache, warmup model) "
                "took 87.47 s (compilation: 10.64 s)"),
            ("engine_init", 87.47),
        )

    def test_llama_load_time_ms_maps_to_weights_seconds(self):
        self.assertEqual(
            aipc_observer.parse_engine_load_line("load time =  4200.00 ms"),
            ("weights_load", 4.2),
        )

    def test_non_load_line_is_ignored(self):
        self.assertIsNone(
            aipc_observer.parse_engine_load_line("GET /v1/models 200 OK"))


class LoadProfileTests(unittest.TestCase):
    def test_phases_and_total_recorded(self):
        prof = aipc_observer.LoadProfile("switch", variant="eng/prod",
                                         preset="baseline")
        with prof.phase("switch.sh"):
            pass
        with prof.phase("ready_wait"):
            pass
        rec = prof.finalize()
        self.assertEqual(rec["trigger"], "switch")
        self.assertEqual([p["name"] for p in rec["phases"]],
                         ["switch.sh", "ready_wait"])
        self.assertTrue(all(p["duration"] is not None for p in rec["phases"]))
        self.assertTrue(rec["ok"])
        self.assertIsNotNone(rec["total"])

    def test_open_phase_reports_live_duration(self):
        prof = aipc_observer.LoadProfile("switch")
        with prof.phase("switch.sh"):
            rec = prof.as_dict()
            ph = rec["phases"][0]
            self.assertTrue(ph.get("running"))
            self.assertIsNotNone(ph["duration"])
            self.assertTrue(rec["running"])
            self.assertIsNotNone(rec["total"])

    def test_active_profile_appears_in_snapshot(self):
        prof = aipc_observer.LoadProfile("switch", variant="eng/prod")
        aipc_observer._set_active_profile(prof)
        try:
            snap = aipc_observer.state.snapshot()
            self.assertIsNotNone(snap["active_load_profile"])
            self.assertEqual(snap["active_load_profile"]["variant"], "eng/prod")
        finally:
            aipc_observer._set_active_profile(None)
        self.assertIsNone(aipc_observer.state.snapshot()["active_load_profile"])

    def test_fail_marks_not_ok(self):
        prof = aipc_observer.LoadProfile("restart")
        prof.fail("boom")
        rec = prof.finalize()
        self.assertFalse(rec["ok"])
        self.assertEqual(rec["error"], "boom")

    def test_engine_phase_keeps_largest(self):
        prof = aipc_observer.LoadProfile("switch")
        prof.add_engine_phase("weights_load", 5.0)
        prof.add_engine_phase("weights_load", 12.0)
        prof.add_engine_phase("weights_load", 8.0)
        self.assertEqual(prof.as_dict()["engine_phases"]["weights_load"], 12.0)

    def test_engine_phases_nest_under_open_phase(self):
        # Each load's in-container markers nest under whichever observer phase
        # was open when they arrived — the hierarchy the dashboard renders.
        prof = aipc_observer.LoadProfile("switch")
        with prof.phase("switch.sh"):
            prof.add_engine_phase("weights_load", 17.0)  # 1st load
            prof.add_engine_phase("engine_init", 40.0)
        with prof.phase("ready_wait"):
            prof.add_engine_phase("weights_load", 31.0)  # 2nd load
            prof.add_engine_phase("engine_init", 87.0)
        phases = {p["name"]: p for p in prof.as_dict()["phases"]}
        self.assertEqual(phases["switch.sh"]["children"]["engine_init"], 40.0)
        self.assertEqual(phases["ready_wait"]["children"]["engine_init"], 87.0)
        self.assertEqual(phases["ready_wait"]["children"]["weights_load"], 31.0)

    def test_resource_summary_diffs_disk_and_vram(self):
        prof = aipc_observer.LoadProfile("switch")
        prof.start_resources = {"t": 0.0, "disk_read_bytes": 1000,
                                "mem_cached": 2000, "vram_used_mib": 45000}
        # Switch: started with the old model resident (45000), dipped to 29000
        # when it stopped, peaked at 45400 once the new model loaded.
        prof.min_vram_mib = 29000
        prof.peak_vram_mib = 45400
        prof.end_resources = {"t": 1.0, "disk_read_bytes": 5000,
                              "mem_cached": 3000, "vram_used_mib": 45400}
        res = prof._resource_summary()
        self.assertEqual(res["disk_read_bytes"], 4000)
        self.assertEqual(res["page_cache_delta_bytes"], 1000)
        # peak - trough, not peak - start (which would be ~0).
        self.assertEqual(res["vram_delta_mib"], 16400)
        self.assertEqual(res["vram_peak_mib"], 45400)


class WaitUntilServingTests(unittest.TestCase):
    def test_returns_once_models_listed(self):
        calls = {"n": 0}

        def fake_fetch(url):
            calls["n"] += 1
            return {"data": [{"id": "m"}]} if calls["n"] >= 2 else {"data": []}

        waited = aipc_observer.wait_until_serving(
            8020, timeout=5, interval=0.01, fetch=fake_fetch)
        self.assertGreaterEqual(calls["n"], 2)
        self.assertIsNotNone(waited)

    def test_times_out_when_never_ready(self):
        with self.assertRaises(RuntimeError):
            aipc_observer.wait_until_serving(
                8020, timeout=0.05, interval=0.01, fetch=lambda url: {"data": []})


class RunningInstalledSeedTests(unittest.TestCase):
    CATALOG = {"variants": {
        "eng/prod": {"compose_path": "models/m/vllm/compose/single/prod/x.yml"},
        "eng/exp": {"compose_path": "models/m/vllm/compose/single/exp/x.yml"},
    }}

    def test_running_variant_marked_installed(self):
        st = aipc_observer.ObserverState()
        st.set_catalog(self.CATALOG)
        # No model running yet -> nothing seeded.
        self.assertEqual(st.snapshot()["installed_assets"], {})
        st.set_model_info({
            "compose_file": "/repo/models/m/vllm/compose/single/prod/x.yml",
        })
        installed = st.snapshot()["installed_assets"]
        self.assertIn("eng/prod", installed)
        self.assertEqual(installed["eng/prod"]["source"], "running")
        self.assertNotIn("eng/exp", installed)

    def test_seed_is_additive_across_switches(self):
        st = aipc_observer.ObserverState()
        st.set_catalog(self.CATALOG)
        st.set_model_info(
            {"compose_file": "/repo/models/m/vllm/compose/single/prod/x.yml"})
        # Switch to the other variant; the prior one stays marked (still on disk).
        st.set_model_info(
            {"compose_file": "/repo/models/m/vllm/compose/single/exp/x.yml"})
        installed = st.snapshot()["installed_assets"]
        self.assertIn("eng/prod", installed)
        self.assertIn("eng/exp", installed)

    def test_no_compose_file_seeds_nothing(self):
        st = aipc_observer.ObserverState()
        st.set_catalog(self.CATALOG)
        st.set_model_info({})
        self.assertEqual(st.snapshot()["installed_assets"], {})


class InstalledAssetDetectionTests(unittest.TestCase):
    CATALOG = {"variants": {
        "eng/prod": {
            "model": "m1",
            "compose_path": "models/m1/vllm/compose/single/prod/x.yml",
        },
        "eng/profile": {
            "model": "m2",
            "compose_path": "models/m2/vllm/compose/single/aq4/x.yml",
        },
        "eng/missing": {
            "model": "m3",
            "compose_path": "models/m3/vllm/compose/single/prod/x.yml",
        },
    }}

    def test_detects_existing_model_cache_assets(self):
        import os
        import tempfile

        with tempfile.TemporaryDirectory() as repo:
            model_dir = os.path.join(repo, "models-cache", "m1")
            os.makedirs(model_dir)
            with open(os.path.join(model_dir, "weights.safetensors"), "w") as f:
                f.write("x")

            found = aipc_observer.detect_installed_assets(repo, self.CATALOG)

        self.assertIn("eng/prod", found)
        self.assertEqual(found["eng/prod"]["source"], "disk")
        self.assertEqual(found["eng/prod"]["model"], "m1")
        self.assertNotIn("eng/missing", found)

    def test_detects_profile_specific_weight_key_assets(self):
        import os
        import tempfile

        with tempfile.TemporaryDirectory() as repo:
            profile_dir = os.path.join(repo, "models-cache", "m2", "aq4")
            os.makedirs(profile_dir)
            with open(os.path.join(profile_dir, "model.gguf"), "w") as f:
                f.write("x")

            found = aipc_observer.detect_installed_assets(repo, self.CATALOG)

        self.assertIn("eng/profile", found)
        self.assertEqual(found["eng/profile"]["weight_key"], "m2:aq4")

    def test_refresh_catalog_merges_disk_detected_assets_into_snapshot(self):
        import os
        import tempfile

        with tempfile.TemporaryDirectory() as repo:
            model_dir = os.path.join(repo, "models-cache", "m1")
            os.makedirs(model_dir)
            with open(os.path.join(model_dir, "weights.safetensors"), "w") as f:
                f.write("x")

            st = aipc_observer.ObserverState()
            with mock.patch.object(
                aipc_observer, "extract_catalog", return_value=self.CATALOG
            ):
                aipc_observer.refresh_catalog(
                    repo, {"head": "abc", "behind": 0}, {}, observer_state=st
                )

            installed = st.snapshot()["installed_assets"]

        self.assertIn("eng/prod", installed)
        self.assertEqual(installed["eng/prod"]["source"], "disk")


class SendNtfyTests(unittest.TestCase):
    def test_posts_to_topic_with_headers(self):
        captured = {}

        class Resp:
            status = 200

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        def fake_urlopen(req, timeout=5):
            captured["url"] = req.full_url
            captured["data"] = req.data
            captured["method"] = req.get_method()
            captured["headers"] = dict(req.header_items())
            return Resp()

        with mock.patch.object(aipc_observer.urllib.request, "urlopen", fake_urlopen):
            ok = aipc_observer.send_ntfy(
                "boom", title="host model down", priority="urgent",
                tags=["rotating_light", "warning"],
            )

        self.assertTrue(ok)
        self.assertEqual(
            captured["url"],
            f"{aipc_observer.NTFY_SERVER}/{aipc_observer.NTFY_TOPIC}",
        )
        self.assertEqual(captured["method"], "POST")
        self.assertEqual(captured["data"], b"boom")
        # urllib title-cases header keys.
        self.assertEqual(captured["headers"]["Priority"], "urgent")
        self.assertEqual(captured["headers"]["Title"], "host model down")
        self.assertEqual(
            captured["headers"]["Tags"], "rotating_light,warning"
        )

    def test_sends_token_and_never_tries_another_server(self):
        calls = []

        def boom(req, timeout=5):
            calls.append((req.full_url, dict(req.header_items()).get("Authorization")))
            raise OSError("connection refused")

        with mock.patch.object(aipc_observer, "NTFY_SERVER", "http://relay"), \
                mock.patch.object(aipc_observer, "NTFY_TOKEN", "tk_secret"), \
                mock.patch.object(aipc_observer.urllib.request, "urlopen", boom):
            self.assertFalse(aipc_observer.send_ntfy("boom", title="t"))

        self.assertEqual(calls, [(f"http://relay/{aipc_observer.NTFY_TOPIC}", "Bearer tk_secret")])

    def test_network_error_returns_false_without_raising(self):
        def boom(req, timeout=5):
            raise OSError("no route to host")

        with mock.patch.object(aipc_observer.urllib.request, "urlopen", boom):
            self.assertFalse(aipc_observer.send_ntfy("x", title="t"))


class ClassifyCrashTests(unittest.TestCase):
    def test_oom_log_signature_wins(self):
        logs = ["loading model", "ggml_cuda: CUDA out of memory trying to allocate"]
        reason = aipc_observer.classify_crash("c", logs, runner=lambda *a, **k: "")
        self.assertTrue(reason.startswith("OOM"))

    def test_oom_killed_from_inspect(self):
        reason = aipc_observer.classify_crash(
            "c", ["plain log"], runner=lambda *a, **k: "true 137"
        )
        self.assertEqual(reason, "OOM (killed)")

    def test_exit_137_from_inspect(self):
        reason = aipc_observer.classify_crash(
            "c", [], runner=lambda *a, **k: "false 137"
        )
        self.assertEqual(reason, "OOM (exit 137)")

    def test_nonzero_exit_is_crash(self):
        reason = aipc_observer.classify_crash(
            "c", [], runner=lambda *a, **k: "false 1"
        )
        self.assertEqual(reason, "crash (exit 1)")

    def test_clean_state_is_unresponsive(self):
        reason = aipc_observer.classify_crash(
            "c", ["all good"], runner=lambda *a, **k: "false 0"
        )
        self.assertEqual(reason, "unresponsive")

    def test_inspect_failure_falls_back_to_unresponsive(self):
        def boom(*a, **k):
            raise RuntimeError("No such container")

        self.assertEqual(
            aipc_observer.classify_crash("gone", [], runner=boom), "unresponsive"
        )


class ProbeModelStateTests(unittest.TestCase):
    def _probe(self, status_code, model):
        with mock.patch.object(aipc_observer, "http_status",
                               return_value=status_code), \
             mock.patch.object(aipc_observer, "detect_model",
                               return_value=model):
            return aipc_observer.probe_model_state(8020)

    def test_health_200_is_ready(self):
        # Even if /v1/models is momentarily empty, a 200 /health means ready.
        self.assertEqual(self._probe(200, None), "ready")

    def test_health_503_is_loading(self):
        self.assertEqual(self._probe(503, None), "loading")

    def test_health_unreachable_falls_back_to_models(self):
        # No /health (e.g. a build without it): /v1/models still answers.
        self.assertEqual(self._probe(None, "qwen.gguf"), "ready")

    def test_both_unreachable_is_down(self):
        self.assertEqual(self._probe(None, None), "down")


class WatchdogStateTests(unittest.TestCase):
    def setUp(self):
        self.wd = aipc_observer.WatchdogState()
        self.events = []
        self.revives = 0
        self.revive_result = (True, "preset=baseline")
        self.dump_calls = []

    def _notify(self, event, **info):
        self.events.append((event, info))

    def _classify(self):
        return "OOM (test)"

    def _revive(self):
        self.revives += 1
        return self.revive_result

    def _dump(self, **kwargs):
        self.dump_calls.append(kwargs)
        return "/tmp/crash-dump.log"

    def tick(self, now, status, control_busy=False):
        self.wd.tick(
            now, status, control_busy,
            classify=self._classify, revive=self._revive,
            notify=self._notify, dump=self._dump,
        )

    def test_never_healthy_never_alarms(self):
        # Probes fail from the start (e.g. first boot) — no crash declared.
        for now in range(0, 200, 5):
            self.tick(now, "down")
        self.assertEqual(self.events, [])
        self.assertEqual(self.revives, 0)

    def test_healthy_then_crash_alerts_and_revives_once(self):
        self.tick(0, "ready")               # establish health
        self.tick(5, "down")                # down starts, within grace
        self.tick(10, "down")               # still grace
        # Cross the grace window: confirmed crash.
        self.tick(5 + aipc_observer.WATCHDOG_DOWN_GRACE + 1, "down")
        names = [e for e, _ in self.events]
        self.assertEqual(names.count("down"), 1)
        self.assertEqual(names.count("revived"), 1)
        self.assertEqual(self.revives, 1)
        down_info = next(i for e, i in self.events if e == "down")
        self.assertEqual(down_info["reason"], "OOM (test)")

    def test_control_busy_suppresses_alarm(self):
        self.tick(0, "ready")
        # A switch is intentionally taking the model down across the window.
        for now in range(5, 5 + int(aipc_observer.WATCHDOG_DOWN_GRACE) + 20, 5):
            self.tick(now, "down", control_busy=True)
        self.assertEqual(self.events, [])
        self.assertEqual(self.revives, 0)

    def test_loading_status_suppresses_alarm(self):
        # A model still loading its weights (llama.cpp /health 503) is not a
        # crash, even past the grace window.
        self.tick(0, "ready")
        for now in range(5, 5 + int(aipc_observer.WATCHDOG_DOWN_GRACE) + 20, 5):
            self.tick(now, "loading")
        self.assertEqual(self.events, [])
        self.assertEqual(self.revives, 0)

    def test_deliberately_stopped_suppresses_alarm(self):
        self.tick(0, "ready")
        self.wd.mark_deliberately_stopped()
        for now in range(5, 5 + int(aipc_observer.WATCHDOG_DOWN_GRACE) + 20, 5):
            self.tick(now, "down")
        self.assertEqual(self.events, [])
        self.assertEqual(self.revives, 0)
        self.assertTrue(self.wd.deliberately_stopped)
        self.assertIsNone(self.wd.down_since)

    def test_deliberately_stopped_clears_on_recovery(self):
        self.tick(0, "ready")
        self.wd.mark_deliberately_stopped()
        self.tick(5, "ready")
        self.assertFalse(self.wd.deliberately_stopped)
        self.assertTrue(self.wd.seen_healthy)
        self.assertTrue(self.wd.armed)
        self.assertEqual(self.wd.attempts, 0)

    def test_deliberately_stopped_in_summary(self):
        self.wd.mark_deliberately_stopped()
        self.assertTrue(self.wd.summary()["deliberately_stopped"])

    def test_crash_loop_gives_up_after_max_attempts(self):
        self.revive_result = (False, "still OOM")
        self.tick(0, "ready")
        now = 5
        # Drive enough failing-down ticks to exhaust retries + backoff.
        for _ in range(400):
            now += 5
            self.tick(now, "down")
            if any(e == "gave_up" for e, _ in self.events):
                break
        self.assertEqual(self.revives, aipc_observer.MAX_REVIVE_ATTEMPTS)
        names = [e for e, _ in self.events]
        self.assertEqual(names.count("down"), 1)
        self.assertEqual(names.count("gave_up"), 1)
        self.assertEqual(names.count("revive_failed"),
                         aipc_observer.MAX_REVIVE_ATTEMPTS)

    def test_recovery_rearms_for_next_episode(self):
        self.tick(0, "ready")
        self.tick(5, "down")                # down-clock starts
        self.tick(5 + aipc_observer.WATCHDOG_DOWN_GRACE + 1, "down")
        self.assertEqual([e for e, _ in self.events].count("down"), 1)
        # Model recovers, then crashes again later — should alert a second time.
        self.tick(1000, "ready")
        self.assertEqual(self.wd.attempts, 0)
        self.assertTrue(self.wd.armed)
        self.tick(2000, "down")             # down-clock starts again
        self.tick(2000 + aipc_observer.WATCHDOG_DOWN_GRACE + 1, "down")
        self.assertEqual([e for e, _ in self.events].count("down"), 2)

    def test_dump_called_once_per_crash_episode(self):
        # dump fires exactly once when the crash is confirmed (armed=True),
        # not on subsequent revive attempts within the same episode.
        self.tick(0, "ready")
        self.tick(5, "down")
        self.tick(5 + aipc_observer.WATCHDOG_DOWN_GRACE + 1, "down")
        self.assertEqual(len(self.dump_calls), 1)
        # Drive more down ticks to trigger revive attempts 2 and 3.
        now = 5 + aipc_observer.WATCHDOG_DOWN_GRACE + 2
        for _ in range(400):
            now += 5
            self.tick(now, "down")
        # Still only one dump call — revives 2/3 must NOT dump again.
        self.assertEqual(len(self.dump_calls), 1)

    def test_dump_called_again_in_new_episode(self):
        # After recovery, a new crash episode should trigger another dump.
        self.tick(0, "ready")
        self.tick(5, "down")
        self.tick(5 + aipc_observer.WATCHDOG_DOWN_GRACE + 1, "down")
        self.assertEqual(len(self.dump_calls), 1)
        self.tick(1000, "ready")            # recovery resets
        self.tick(2000, "down")
        self.tick(2000 + aipc_observer.WATCHDOG_DOWN_GRACE + 1, "down")
        self.assertEqual(len(self.dump_calls), 2)

    def test_dump_not_called_before_first_health(self):
        for now in range(0, 200, 5):
            self.tick(now, "down")
        self.assertEqual(len(self.dump_calls), 0)

    def test_dump_not_called_during_loading(self):
        self.tick(0, "ready")
        for now in range(5, 5 + int(aipc_observer.WATCHDOG_DOWN_GRACE) + 20, 5):
            self.tick(now, "loading")
        self.assertEqual(len(self.dump_calls), 0)

    def test_dump_not_called_when_control_busy(self):
        self.tick(0, "ready")
        for now in range(5, 5 + int(aipc_observer.WATCHDOG_DOWN_GRACE) + 20, 5):
            self.tick(now, "down", control_busy=True)
        self.assertEqual(len(self.dump_calls), 0)

    def test_dump_not_called_after_deliberate_stop(self):
        self.tick(0, "ready")
        self.wd.mark_deliberately_stopped()
        for now in range(5, 5 + int(aipc_observer.WATCHDOG_DOWN_GRACE) + 20, 5):
            self.tick(now, "down")
        self.assertEqual(len(self.dump_calls), 0)

    def test_summary_exposes_last_dump(self):
        self.tick(0, "ready")
        self.assertIsNone(self.wd.summary().get("last_dump"))
        self.tick(5, "down")
        self.tick(5 + aipc_observer.WATCHDOG_DOWN_GRACE + 1, "down")
        self.assertEqual(self.wd.summary()["last_dump"], "/tmp/crash-dump.log")

    def test_down_notification_includes_dump_path(self):
        self.tick(0, "ready")
        self.tick(5, "down")
        self.tick(5 + aipc_observer.WATCHDOG_DOWN_GRACE + 1, "down")
        down_info = next(i for e, i in self.events if e == "down")
        self.assertEqual(down_info["dump"], "/tmp/crash-dump.log")


class DumpCrashLogsTests(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmpdir.cleanup)

    def test_happy_path_writes_file_with_docker_logs(self):
        from unittest import mock
        fake_output = "line 1\nline 2\nline 3\n"
        with mock.patch("subprocess.run", return_value=mock.Mock(stdout=fake_output)):
            path = aipc_observer.dump_crash_logs(
                "my-container", [], reason="OOM", model="llama3",
                dump_dir=self.tmpdir.name,
            )
        self.assertIsNotNone(path)
        self.assertTrue(path.endswith("my-container.log"))
        content = open(path).read()
        self.assertIn("Container: my-container", content)
        self.assertIn("Reason: OOM", content)
        self.assertIn("Model: llama3", content)
        self.assertIn("Source: docker-logs", content)
        self.assertIn(fake_output, content)

    def test_fallback_to_ring_buffer_on_docker_failure(self):
        from unittest import mock
        buffered = ["ring line 1", "ring line 2"]
        with mock.patch("subprocess.run", side_effect=TimeoutError("timeout")):
            path = aipc_observer.dump_crash_logs(
                "my-container", buffered, reason="crash",
                dump_dir=self.tmpdir.name,
            )
        self.assertIsNotNone(path)
        content = open(path).read()
        self.assertIn("Source: ring-buffer", content)
        self.assertIn("ring line 1", content)
        self.assertIn("ring line 2", content)

    def test_fallback_to_ring_buffer_on_empty_docker_output(self):
        from unittest import mock
        buffered = ["ring line 1"]
        with mock.patch("subprocess.run", return_value=mock.Mock(stdout="")):
            path = aipc_observer.dump_crash_logs(
                "my-container", buffered,
                dump_dir=self.tmpdir.name,
            )
        self.assertIsNotNone(path)
        content = open(path).read()
        self.assertIn("Source: ring-buffer", content)
        self.assertIn("ring line 1", content)

    def test_fallback_when_container_name_none(self):
        from unittest import mock
        buffered = ["fallback line"]
        with mock.patch("subprocess.run", return_value=mock.Mock(stdout="docker output")):
            path = aipc_observer.dump_crash_logs(
                None, buffered,
                dump_dir=self.tmpdir.name,
            )
        self.assertIsNotNone(path)
        self.assertTrue(path.endswith("unknown.log"))
        content = open(path).read()
        # container_name is None so docker command is skipped → ring-buffer fallback
        self.assertIn("Source: ring-buffer", content)
        self.assertIn("fallback line", content)

    def test_retention_prunes_oldest_dumps(self):
        from unittest import mock
        # Create more dump files than CRASH_DUMP_KEEP allows
        for i in range(aipc_observer.CRASH_DUMP_KEEP + 5):
            fpath = os.path.join(
                self.tmpdir.name,
                f"20260101-00000{i:02d}-old.log",
            )
            with open(fpath, "w") as f:
                f.write(f"old dump {i}\n")
        # Now write a new dump (mock subprocess to avoid real docker)
        with mock.patch("subprocess.run", return_value=mock.Mock(stdout="new")):
            aipc_observer.dump_crash_logs(
                "new", [], dump_dir=self.tmpdir.name,
            )
        remaining = [f for f in os.listdir(self.tmpdir.name) if f.endswith(".log")]
        self.assertLessEqual(len(remaining), aipc_observer.CRASH_DUMP_KEEP)

    def test_never_raises_on_unwritable_dir(self):
        result = aipc_observer.dump_crash_logs(
            "c", [], dump_dir="/nonexistent/dir/that/does/not/exist",
        )
        self.assertIsNone(result)


class DashboardHtmlTests(unittest.TestCase):
    def test_summary_renderer_does_not_depend_on_implicit_id_globals(self):
        html = aipc_observer.DASHBOARD_HTML

        self.assertIn("document.getElementById('gpuTemp')", html)
        self.assertIn("document.getElementById('memTemp')", html)
        self.assertIn("document.getElementById('avgTps')", html)
        self.assertIn("document.getElementById('avgPromptTps')", html)
        self.assertNotRegex(html, r"(?<![A-Za-z0-9_$])gpuTemp\.")
        self.assertNotRegex(html, r"(?<![A-Za-z0-9_$])memTemp\.")
        self.assertNotRegex(html, r"(?<![A-Za-z0-9_$])avgTps\.")
        self.assertNotRegex(html, r"(?<![A-Za-z0-9_$])avgPromptTps\.")


if __name__ == "__main__":
    unittest.main()
