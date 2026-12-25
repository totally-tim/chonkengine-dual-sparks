#!/usr/bin/env python3
"""End-to-end verification suite against a running chonkengine-serve instance."""
import argparse
import base64
import concurrent.futures
import json
import struct
import time
import urllib.request
import zlib


def make_red_blue_png(w: int = 224, h: int = 224) -> str:
    rows = []
    for _ in range(h):
        row = bytearray([0])
        for x in range(w):
            row.extend([235, 30, 30] if x < w // 2 else [30, 60, 235])
        rows.append(bytes(row))
    raw_img = b"".join(rows)

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw_img))
        + chunk(b"IEND", b"")
    )
    return base64.b64encode(png).decode()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8002")
    ap.add_argument("--model", default="mistral-5-nano")
    args = ap.parse_args()
    base = args.base_url.rstrip("/")

    def req(path: str, body=None, timeout: int = 180):
        data = json.dumps(body).encode() if body is not None else None
        r = urllib.request.Request(
            base + path,
            data=data,
            headers={"Content-Type": "application/json"} if data else {},
        )
        t0 = time.monotonic()
        with urllib.request.urlopen(r, timeout=timeout) as resp:
            return json.loads(resp.read().decode()), time.monotonic() - t0

    models, _ = req("/v1/models")
    info, _ = req("/get_server_info")
    print(f"[1] models={[m['id'] for m in models['data']]} ctx={info['context_length']}")

    # 2. Streaming + reasoning separation
    body = {
        "model": args.model,
        "messages": [{"role": "user", "content": "What is 29 * 31? Show the final number."}],
        "reasoning_effort": "low",
        "temperature": 0.0,
        "max_tokens": 256,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    r = urllib.request.Request(
        base + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    rc, cc, usage = "", "", None
    with urllib.request.urlopen(r, timeout=120) as resp:
        for line in resp:
            s = line.decode().strip()
            if not s.startswith("data: ") or s == "data: [DONE]":
                continue
            d = json.loads(s[6:])
            if d.get("usage"):
                usage = d["usage"]
            for ch in d.get("choices", []):
                delta = ch.get("delta", {})
                rc += delta.get("reasoning_content") or ""
                cc += delta.get("content") or ""
    print(f"[2] streaming ({time.monotonic() - t0:.2f}s, usage={usage}): content={cc!r}")
    assert "899" in cc

    # 3. Forced tool_choice
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get the current weather for a city.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                    },
                    "required": ["city"],
                },
            },
        }
    ]
    d, dt = req(
        "/v1/chat/completions",
        {
            "model": args.model,
            "messages": [{"role": "user", "content": "Weather in Munich in celsius?"}],
            "tools": tools,
            "tool_choice": {"type": "function", "function": {"name": "get_weather"}},
            "reasoning_effort": "low",
            "temperature": 0.0,
            "max_tokens": 256,
        },
    )
    tc = d["choices"][0]["message"].get("tool_calls") or []
    print(f"[3] tool_call ({dt:.2f}s): {tc}")
    assert tc and tc[0]["function"]["name"] == "get_weather"

    # 4. Thinking-safe JSON Schema
    schema = {
        "type": "object",
        "properties": {
            "capital": {"type": "string"},
            "population_millions": {"type": "number"},
            "in_europe": {"type": "boolean"},
        },
        "required": ["capital", "population_millions", "in_europe"],
        "additionalProperties": False,
    }
    d, dt = req(
        "/v1/chat/completions",
        {
            "model": args.model,
            "messages": [{"role": "user", "content": "Give info about France."}],
            "reasoning_effort": "low",
            "temperature": 0.0,
            "max_tokens": 256,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "country_info", "strict": True, "schema": schema},
            },
        },
    )
    parsed = json.loads(d["choices"][0]["message"]["content"])
    print(f"[4] json_schema ({dt:.2f}s): {parsed}")
    assert parsed["capital"].lower() == "paris" and parsed["in_europe"] is True

    # 5. Pixtral 30-layer Vision
    png_b64 = make_red_blue_png()
    d, dt = req(
        "/v1/chat/completions",
        {
            "model": args.model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png_b64}"}},
                        {"type": "text", "text": "What two colors are on the left and right halves?"},
                    ],
                }
            ],
            "reasoning_effort": "low",
            "temperature": 0.0,
            "max_tokens": 256,
        },
    )
    vc = d["choices"][0]["message"].get("content") or ""
    print(f"[5] pixtral vision ({dt:.2f}s): {vc!r}")
    assert "red" in vc.lower() and "blue" in vc.lower()

    # 6 & 7. Sparse DSA needle (>2048 tokens) + Radix prefix cache hit
    filler = "Archival log entry documenting standard telemetry checks in sector seven. " * 300
    needle = " IMPORTANT FACT: The vault access code is SAPPHIRE-7492-ORBIT. "
    haystack = filler[: len(filler) // 3] + needle + filler[len(filler) // 3 :]
    d1, dt1 = req(
        "/v1/chat/completions",
        {
            "model": args.model,
            "messages": [{"role": "user", "content": haystack + "\n\nWhat is the vault access code?"}],
            "reasoning_effort": "low",
            "temperature": 0.0,
            "max_tokens": 128,
        },
    )
    c1 = d1["choices"][0]["message"]["content"]
    print(f"[6] sparse DSA needle ({d1['usage']['prompt_tokens']} toks, {dt1:.2f}s): {c1!r}")
    assert "SAPPHIRE-7492-ORBIT" in c1

    d2, dt2 = req(
        "/v1/chat/completions",
        {
            "model": args.model,
            "messages": [
                {
                    "role": "user",
                    "content": haystack + "\n\nRepeat only the numeric digits from the vault access code.",
                }
            ],
            "reasoning_effort": "low",
            "temperature": 0.0,
            "max_tokens": 128,
        },
    )
    c2 = d2["choices"][0]["message"]["content"]
    cached = (d2["usage"].get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    print(f"[7] radix prefix cache ({dt2:.2f}s, cached={cached}): {c2!r}")
    assert "7492" in c2 and cached > 0

    # 8. Concurrent batching B=4
    prompts = [
        "What is 12 + 34? Just the number.",
        "What is the capital of Japan? One word.",
        "What is 7 * 8? Just the number.",
        "What is the chemical symbol for gold? One word.",
    ]

    def call_one(p: str):
        resp, _ = req(
            "/v1/chat/completions",
            {
                "model": args.model,
                "messages": [{"role": "user", "content": p}],
                "reasoning_effort": "low",
                "temperature": 0.0,
                "max_tokens": 128,
            },
        )
        return resp["choices"][0]["message"]["content"]

    t0 = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        outs = list(ex.map(call_one, prompts))
    print(f"[8] concurrent B=4 ({time.monotonic() - t0:.2f}s): {[o.strip() for o in outs]}")
    assert "46" in outs[0] and "tokyo" in outs[1].lower() and "56" in outs[2] and "au" in outs[3].lower()

    # 9. tool_choice "none" renders the same prompt as "auto" and returns no tool call
    final_round = {
        "model": args.model,
        "messages": [
            {"role": "user", "content": "Weather in Munich in celsius?"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call00001",
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "arguments": json.dumps({"city": "Munich", "unit": "celsius"}),
                        },
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call00001", "content": "4 degrees celsius, light rain"},
        ],
        "tools": tools,
        "reasoning_effort": "low",
        "temperature": 0.0,
        "max_tokens": 128,
    }
    d_auto, _ = req("/v1/chat/completions", {**final_round, "tool_choice": "auto"})
    d_none, dt = req("/v1/chat/completions", {**final_round, "tool_choice": "none"})
    none_msg = d_none["choices"][0]["message"]
    print(
        f"[9] tool_choice none ({dt:.2f}s, prompt_tokens auto={d_auto['usage']['prompt_tokens']} "
        f"none={d_none['usage']['prompt_tokens']}): {none_msg.get('content')!r}"
    )
    assert d_none["usage"]["prompt_tokens"] == d_auto["usage"]["prompt_tokens"]
    assert not none_msg.get("tool_calls")

    # 10. Forced tool_choice & allowed_tools preserve [AVAILABLE_TOOLS] prompt prefix
    two_tools = tools + [
        {
            "type": "function",
            "function": {
                "name": "get_time",
                "description": "Get the current local time for a city.",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }
    ]
    base_two = {
        "model": args.model,
        "messages": [{"role": "user", "content": "Weather in Munich in celsius?"}],
        "tools": two_tools,
        "reasoning_effort": "low",
        "temperature": 0.0,
        "max_tokens": 128,
    }
    d_two_auto, _ = req("/v1/chat/completions", {**base_two, "tool_choice": "auto"})
    d_two_forced, _ = req(
        "/v1/chat/completions",
        {**base_two, "tool_choice": {"type": "function", "function": {"name": "get_weather"}}},
    )
    print(
        f"[10] forced tool prefix parity: auto_pt={d_two_auto['usage']['prompt_tokens']} "
        f"forced_pt={d_two_forced['usage']['prompt_tokens']}"
    )
    assert d_two_forced["usage"]["prompt_tokens"] == d_two_auto["usage"]["prompt_tokens"]
    assert d_two_forced["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "get_weather"

    # 11. thinking_budget enforcement produces non-empty content under high effort
    d_tb, dt = req(
        "/v1/chat/completions",
        {
            "model": args.model,
            "messages": [{"role": "user", "content": "Prove whether 17 is prime in one sentence."}],
            "reasoning_effort": "high",
            "thinking_budget": 24,
            "temperature": 0.0,
            "max_tokens": 256,
        },
    )
    tb_content = d_tb["choices"][0]["message"].get("content") or ""
    print(f"[11] thinking_budget=24 ({dt:.2f}s): content={tb_content!r}")
    assert len(tb_content.strip()) > 0

    # 12. OpenAI stop strings do not abort inside [THINK] reasoning
    d_stop, dt = req(
        "/v1/chat/completions",
        {
            "model": args.model,
            "messages": [{"role": "user", "content": "Think carefully, then write two paragraphs about cats."}],
            "reasoning_effort": "low",
            "stop": ["\n\n"],
            "temperature": 0.0,
            "max_tokens": 256,
        },
    )
    stop_content = d_stop["choices"][0]["message"].get("content") or ""
    print(f"[12] stop outside reasoning ({dt:.2f}s): content={stop_content[:80]!r}")
    assert len(stop_content.strip()) > 0

    # 13. Pragmatic reasoning_effort aliases ("medium", "none")
    d_med, _ = req(
        "/v1/chat/completions",
        {
            "model": args.model,
            "messages": [{"role": "user", "content": "2+2=? One digit."}],
            "reasoning_effort": "medium",
            "temperature": 0.0,
            "max_tokens": 64,
        },
    )
    d_off, _ = req(
        "/v1/chat/completions",
        {
            "model": args.model,
            "messages": [{"role": "user", "content": "2+2=? One digit."}],
            "reasoning_effort": "none",
            "temperature": 0.0,
            "max_tokens": 64,
        },
    )
    print(
        f"[13] effort aliases: medium={d_med['choices'][0]['message'].get('content')!r} "
        f"none_rc={d_off['choices'][0]['message'].get('reasoning_content')!r}"
    )
    assert "4" in (d_med["choices"][0]["message"].get("content") or "")
    assert not (d_off["choices"][0]["message"].get("reasoning_content") or "")

    # 14. Incremental SSE tool_calls deltas + timings_per_token=true
    sse_tc_body = {
        "model": args.model,
        "messages": [{"role": "user", "content": "Weather in Munich in celsius?"}],
        "tools": tools,
        "tool_choice": {"type": "function", "function": {"name": "get_weather"}},
        "reasoning_effort": "none",
        "temperature": 0.0,
        "max_tokens": 128,
        "stream": True,
        "timings_per_token": True,
    }
    r = urllib.request.Request(
        base + "/v1/chat/completions",
        data=json.dumps(sse_tc_body).encode(),
        headers={"Content-Type": "application/json"},
    )
    tc_chunks = 0
    tc_args = ""
    with urllib.request.urlopen(r, timeout=120) as resp:
        for line in resp:
            s = line.decode().strip()
            if not s.startswith("data: ") or s == "data: [DONE]":
                continue
            ev = json.loads(s[6:])
            for ch in ev.get("choices", []):
                for tc_d in ch.get("delta", {}).get("tool_calls") or []:
                    tc_chunks += 1
                    tc_args += (tc_d.get("function") or {}).get("arguments") or ""
    print(f"[14] incremental SSE tool_calls + timings_per_token: chunks={tc_chunks} args={tc_args!r}")
    assert tc_chunks >= 1 and "Munich" in tc_args

    # 15. Pixtral vision with [text, image] order (force_img_first)
    d_v2, dt = req(
        "/v1/chat/completions",
        {
            "model": args.model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "What two colors are on the left and right halves?"},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png_b64}"}},
                    ],
                }
            ],
            "reasoning_effort": "low",
            "temperature": 0.0,
            "max_tokens": 256,
        },
    )
    vc2 = d_v2["choices"][0]["message"].get("content") or ""
    print(f"[15] pixtral [text, image] force_img_first ({dt:.2f}s): {vc2!r}")
    assert "red" in vc2.lower() and "blue" in vc2.lower()

    print("ALL E2E VERIFICATION TESTS PASSED!")


if __name__ == "__main__":
    main()
