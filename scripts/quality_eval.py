#!/usr/bin/env python3
"""Comprehensive multi-domain quality & speed evaluation suite for Mistral 5 Nano on chonkengine.

Evaluates a live OpenAI-compatible chonkengine-serve endpoint across 7 verified domains:
  1. math_cot      (40 multi-step arithmetic/algebra/combinatorics/word problems, exact numeric check)
  2. python_code   (30 algorithmic Python coding tasks verified via isolated subprocess unit tests)
  3. stem_logic    (30 hard STEM / CS / formal logic exact-answer questions)
  4. tool_calling  (20 single, multi-tool, required, and forced function calling tasks)
  5. json_schema   (20 thinking-safe strict JSON Schema tasks with semantic + schema validation)
  6. long_context  (12 multi-needle retrieval tasks across 4K, 12K, 24K, 48K tokens -> Sparse DSA!)
  7. pixtral_vis   (12 programmatic Pixtral vision tasks: color quadrants, bar charts, counting, stripes)

Runs tasks concurrently (`--concurrency`) for fast throughput on RTX PRO 6000 (96 GB) or dual Sparks,
records per-domain accuracy, token counts, TTFT, decode tok/s, and saves detailed JSON results.
"""
import argparse
import base64
import concurrent.futures
import json
import math
import os
import re
import struct
import subprocess
import sys
import tempfile
import time
import urllib.request
import zlib
from dataclasses import dataclass, field
from typing import Any, Callable


# ---------------------------------------------------------------------------
# HTTP Client
# ---------------------------------------------------------------------------
def call_chat(base_url: str, payload: dict[str, Any], timeout: int = 300) -> tuple[dict[str, Any], float]:
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode()
    return json.loads(raw), time.monotonic() - t0


def extract_final_number(text: str) -> str | None:
    if not text:
        return None
    # Prefer \boxed{...} or "Answer: X" or last number
    m = re.findall(r"\\boxed\{([^{}]+)\}", text)
    if m:
        s = m[-1].replace(",", "").replace("$", "").strip()
        nums = re.findall(r"-?\d+(?:\.\d+)?(?:/\d+)?", s)
        if nums:
            return nums[-1]
    nums = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?", text)
    if not nums:
        return None
    return nums[-1].replace(",", "")


def num_close(got: str | None, expected: float, tol: float = 1e-3) -> bool:
    if got is None:
        return False
    try:
        if "/" in got:
            a, b = got.split("/", 1)
            val = float(a) / float(b)
        else:
            val = float(got)
        return abs(val - expected) <= tol * max(1.0, abs(expected))
    except Exception:
        return False


def extract_python_code(text: str) -> str:
    if not text:
        return ""
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.S | re.I)
    if blocks:
        return blocks[-1].strip()
    return text.strip()


def run_python_tests(code: str, test_code: str, timeout: float = 5.0) -> tuple[bool, str]:
    full = f"{code}\n\n{test_code}\nprint('__ALL_PASS__')\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(full)
        fname = tf.name
    try:
        p = subprocess.run(
            [sys.executable, fname],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        ok = p.returncode == 0 and "__ALL_PASS__" in p.stdout
        return ok, (p.stderr or p.stdout)[-200:]
    except subprocess.TimeoutExpired:
        return False, "timeout"
    finally:
        try:
            os.unlink(fname)
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Programmatic PNG builder for Pixtral Vision Evals
# ---------------------------------------------------------------------------
def make_png_from_pixels(w: int, h: int, pixel_fn: Callable[[int, int], tuple[int, int, int]]) -> str:
    rows = []
    for y in range(h):
        row = bytearray([0])
        for x in range(w):
            r, g, b = pixel_fn(x, y)
            row.extend([r, g, b])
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


# ---------------------------------------------------------------------------
# Benchmark Generators (164 deterministic, self-contained tasks!)
# ---------------------------------------------------------------------------
def build_math_tasks() -> list[dict[str, Any]]:
    raw = [
        ("A store buys 18 crates of apples at $24 per crate. Each crate has 36 apples. 48 apples are bruised and discarded, and the remaining apples are sold at $1.25 each. What is the net profit in dollars?", 318.0),
        ("Find the sum of all positive integers n <= 100 that are divisible by 3 or 5.", 2418.0),
        ("Two trains leave stations 540 km apart at the same time heading toward each other at 85 km/h and 95 km/h. A bird flies back and forth between them at 130 km/h until they meet. How many km does the bird fly?", 390.0),
        ("How many 4-digit positive integers have strictly increasing digits from left to right (e.g. 1359)?", 126.0),
        ("Compute 17^3 - 13^3.", 2716.0),
        ("A cylindrical tank has radius 4 m and height 15 m. If water flows in at 12*pi cubic meters per hour, how many hours to fill it completely?", 20.0),
        ("If f(x) = 3x^2 - 5x + 7, what is f(f(2))?", 205.0),
        ("What is the remainder when 7^100 is divided by 10?", 1.0),
        ("In a class of 45 students, 28 study French, 23 study German, and 9 study neither. How many study both?", 15.0),
        ("A fair 6-sided die is rolled twice. What is the probability (as a percentage rounded to 1 decimal place, e.g. 16.7) that the sum is at least 10?", 16.7),
        ("Find the least positive integer x such that x ≡ 2 (mod 3), x ≡ 3 (mod 5), and x ≡ 2 (mod 7).", 23.0),
        ("A geometric sequence has first term 5 and 5th term 405 (positive ratio). What is the sum of the first 6 terms?", 1820.0),
        ("How many distinct permutations of the letters in MISSISSIPPI exist?", 34650.0),
        ("An investment grows by 20% in year 1, falls by 25% in year 2, and grows by 50% in year 3. Starting from $800, what is the final dollar value?", 1080.0),
        ("Solve for x: 2^(2x+1) = 128.", 3.0),
        ("What is the sum of the interior angles (in degrees) of a 14-sided polygon?", 2160.0),
        ("Pipe A fills a pool in 6 hours, Pipe B fills it in 8 hours, and Drain C empties it in 12 hours. Starting empty, how many hours to fill the pool with all three open? Give an exact decimal.", 4.8),
        ("How many trailing zeros are in 125! (125 factorial)?", 31.0),
        ("The average of 9 numbers is 42. If one number is removed, the average of the remaining 8 numbers is 39. What number was removed?", 66.0),
        ("Find the largest prime factor of 2025.", 5.0),
        ("A right triangle has legs of length 20 and 21. What is the length of its hypotenuse?", 29.0),
        ("How many subsets of {1, 2, 3, 4, 5, 6, 7, 8} have size at least 6?", 37.0),
        ("Evaluate the determinant of [[3, 1, 2], [0, 4, -1], [2, 5, 1]].", 9.0),
        ("If log_2(x) + log_2(x - 6) = 4, find x.", 8.0),
        ("A rectangle has perimeter 62 and area 228. What is the length of its longer side?", 19.0),
        ("How many positive divisors does 720 have?", 30.0),
        ("What is the 15th Fibonacci number where F(1)=1, F(2)=1, F(3)=2?", 610.0),
        ("Compute the sum of the first 50 odd positive integers.", 2500.0),
        ("Three painters can paint 3 houses in 3 days. Working at the same constant rate, how many houses can 9 painters paint in 12 days?", 36.0),
        ("What is the smallest positive integer divisible by every integer from 1 to 10?", 2520.0),
        ("If x + 1/x = 5, what is x^3 + 1/x^3?", 110.0),
        ("A committee of 4 is chosen from 6 men and 5 women. How many committees have exactly 2 men and 2 women?", 150.0),
        ("Find the area of the triangle with vertices (0,0), (6,2), and (2,8).", 22.0),
        ("What is the greatest common divisor of 1071 and 462?", 21.0),
        ("A clock shows 3:20. What is the smaller angle in degrees between the hour and minute hands?", 20.0),
        ("Compute 1 + 2 + 4 + 8 + ... + 1024.", 2047.0),
        ("If 3a + 2b = 29 and 5a - 3b = 23, what is a + b?", 11.0),
        ("How many integers between 100 and 999 inclusive are palindromes?", 90.0),
        ("A sphere has surface area 144*pi. What is its volume divided by pi?", 288.0),
        ("What is the coefficient of x^3 in the expansion of (2x - 1)^5?", 80.0),
        # 10 harder multi-step competition-style math problems (stress long CoT & quantization fidelity)
        ("Find the number of ordered triples of positive integers (a, b, c) such that a + b + c = 20 and a < b < c.", 24.0),
        ("What is the remainder when 3^2025 is divided by 100?", 43.0),
        ("How many positive integers n <= 1000 are divisible by neither 2, nor 3, nor 5?", 266.0),
        ("Let S be the sum of all positive integers n such that n^2 + 12n - 2007 is a perfect square. Find S.", 1464.0),
        ("A sequence satisfies a_1 = 1, a_2 = 2, and a_{n+2} = a_{n+1} + 2*a_n for n >= 1. What is a_10?", 512.0),
        ("Find the number of 5-digit positive integers whose digits are all odd and strictly non-decreasing (e.g. 11359).", 126.0),
        ("Two fair 10-sided dice (numbered 1 to 10) are rolled. What is the number of outcomes where the product of the two numbers is a multiple of 6?", 35.0),
        ("What is the sum of all integer solutions x to |x^2 - 7x + 10| = 2?", 7.0),
        ("In a convex 12-gon, how many diagonals are there?", 54.0),
        ("Compute the exact integer value of floor(1000 / 7) + floor(1000 / 11) - floor(1000 / 77).", 220.0),
    ]
    tasks = []
    for i, (q, ans) in enumerate(raw):
        tasks.append({
            "id": f"math_{i:02d}",
            "domain": "math_cot",
            "prompt": f"{q}\nPut your final numeric answer inside \\boxed{{...}}.",
            "expected": ans,
        })
    return tasks


def build_coding_tasks() -> list[dict[str, Any]]:
    raw = [
        ("two_sum", "Write a Python function `two_sum(nums: list[int], target: int) -> tuple[int, int]` returning sorted indices (i, j) with i < j such that nums[i] + nums[j] == target.",
         "assert two_sum([2,7,11,15], 9) == (0,1)\nassert two_sum([3,2,4], 6) == (1,2)\nassert two_sum([-5,1,8,3], -2) == (0,3)"),
        ("longest_pal", "Write a Python function `longest_palindrome_len(s: str) -> int` returning the length of the longest palindromic substring of s.",
         "assert longest_palindrome_len('babad') == 3\nassert longest_palindrome_len('cbbd') == 2\nassert longest_palindrome_len('abacdfgdcaba') == 3\nassert longest_palindrome_len('racecar') == 7"),
        ("merge_intervals", "Write a Python function `merge_intervals(intervals: list[list[int]]) -> list[list[int]]` that merges all overlapping intervals and returns them sorted by start.",
         "assert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]\nassert merge_intervals([[1,4],[4,5]]) == [[1,5]]\nassert merge_intervals([]) == []"),
        ("coin_change", "Write a Python function `min_coins(coins: list[int], amount: int) -> int` returning the fewest coins needed to make amount, or -1 if impossible.",
         "assert min_coins([1,2,5], 11) == 3\nassert min_coins([2], 3) == -1\nassert min_coins([1], 0) == 0\nassert min_coins([1,3,4], 6) == 2"),
        ("valid_parens", "Write a Python function `is_valid_brackets(s: str) -> bool` checking balanced (), [], {} brackets.",
         "assert is_valid_brackets('({[]})') is True\nassert is_valid_brackets('([)]') is False\nassert is_valid_brackets('') is True\nassert is_valid_brackets('(((') is False"),
        ("lis", "Write a Python function `lis_length(nums: list[int]) -> int` returning the length of the longest strictly increasing subsequence in O(n log n).",
         "assert lis_length([10,9,2,5,3,7,101,18]) == 4\nassert lis_length([0,1,0,3,2,3]) == 4\nassert lis_length([7,7,7]) == 1\nassert lis_length([]) == 0"),
        ("edit_dist", "Write a Python function `edit_distance(a: str, b: str) -> int` returning the Levenshtein edit distance.",
         "assert edit_distance('horse', 'ros') == 3\nassert edit_distance('intention', 'execution') == 5\nassert edit_distance('', 'abc') == 3"),
        ("topo_sort", "Write a Python function `has_cycle(n: int, edges: list[tuple[int, int]]) -> bool` returning True iff the directed graph on 0..n-1 has a cycle.",
         "assert has_cycle(3, [(0,1),(1,2)]) is False\nassert has_cycle(3, [(0,1),(1,2),(2,0)]) is True\nassert has_cycle(4, [(0,1),(2,3),(3,2)]) is True"),
        ("dijkstra", "Write a Python function `shortest_path(n: int, edges: list[tuple[int, int, int]], src: int, dst: int) -> int` on a directed non-negative weighted graph, returning -1 if unreachable.",
         "assert shortest_path(4, [(0,1,4),(0,2,1),(2,1,2),(1,3,1)], 0, 3) == 4\nassert shortest_path(3, [(0,1,5)], 0, 2) == -1"),
        ("rle", "Write a Python function `rle_encode(s: str) -> str` encoding consecutive runs as `<char><count>`, e.g. 'aaabbc' -> 'a3b2c1', '' -> ''.",
         "assert rle_encode('aaabbc') == 'a3b2c1'\nassert rle_encode('') == ''\nassert rle_encode('a') == 'a1'"),
        ("lru", "Write a Python class `LRUCache(capacity: int)` with `get(key: int) -> int` (-1 if missing) and `put(key: int, value: int) -> None`.",
         "c=LRUCache(2); c.put(1,1); c.put(2,2); assert c.get(1)==1; c.put(3,3); assert c.get(2)==-1; c.put(4,4); assert c.get(1)==-1 and c.get(3)==3 and c.get(4)==4"),
        ("subarray_sum", "Write a Python function `count_subarrays_with_sum(nums: list[int], k: int) -> int` handling negative numbers too.",
         "assert count_subarrays_with_sum([1,1,1], 2) == 2\nassert count_subarrays_with_sum([1,2,3], 3) == 2\nassert count_subarrays_with_sum([1,-1,0], 0) == 3"),
        ("kth_largest", "Write a Python function `kth_largest(nums: list[int], k: int) -> int` returning the kth largest element (1-indexed).",
         "assert kth_largest([3,2,1,5,6,4], 2) == 5\nassert kth_largest([3,2,3,1,2,4,5,5,6], 4) == 4"),
        ("word_break", "Write a Python function `word_break(s: str, word_dict: list[str]) -> bool`.",
         "assert word_break('leetcode', ['leet','code']) is True\nassert word_break('applepenapple', ['apple','pen']) is True\nassert word_break('catsandog', ['cats','dog','sand','and','cat']) is False"),
        ("roman_to_int", "Write a Python function `roman_to_int(s: str) -> int`.",
         "assert roman_to_int('III') == 3\nassert roman_to_int('LVIII') == 58\nassert roman_to_int('MCMXCIV') == 1994"),
        ("eval_rpn", "Write a Python function `eval_rpn(tokens: list[str]) -> int` with integer division truncating toward zero.",
         "assert eval_rpn(['2','1','+','3','*']) == 9\nassert eval_rpn(['4','13','5','/','+']) == 6\nassert eval_rpn(['10','6','9','3','+','-11','*','/','*','17','+','5','+']) == 22"),
        ("max_subarray", "Write a Python function `max_subarray_sum(nums: list[int]) -> int` (non-empty subarray).",
         "assert max_subarray_sum([-2,1,-3,4,-1,2,1,-5,4]) == 6\nassert max_subarray_sum([-5,-2,-8]) == -2"),
        ("spiral_matrix", "Write a Python function `spiral_order(matrix: list[list[int]]) -> list[int]`.",
         "assert spiral_order([[1,2,3],[4,5,6],[7,8,9]]) == [1,2,3,6,9,8,7,4,5]\nassert spiral_order([[1,2,3,4],[5,6,7,8]]) == [1,2,3,4,8,7,6,5]"),
        ("next_perm", "Write a Python function `next_permutation(nums: list[int]) -> list[int]` returning the next lexicographical permutation (wrapping to sorted ascending if last).",
         "assert next_permutation([1,2,3]) == [1,3,2]\nassert next_permutation([3,2,1]) == [1,2,3]\nassert next_permutation([1,1,5]) == [1,5,1]"),
        ("trapping_rain", "Write a Python function `trap_water(height: list[int]) -> int`.",
         "assert trap_water([0,1,0,2,1,0,1,3,2,1,2,1]) == 6\nassert trap_water([4,2,0,3,2,5]) == 9"),
        ("median_two", "Write a Python function `median_sorted_arrays(a: list[int], b: list[int]) -> float`.",
         "assert abs(median_sorted_arrays([1,3], [2]) - 2.0) < 1e-6\nassert abs(median_sorted_arrays([1,2], [3,4]) - 2.5) < 1e-6"),
        ("group_anagrams", "Write a Python function `count_anagram_groups(words: list[str]) -> int` returning the number of distinct anagram groups.",
         "assert count_anagram_groups(['eat','tea','tan','ate','nat','bat']) == 3\nassert count_anagram_groups(['']) == 1"),
        ("min_window", "Write a Python function `min_window_sub(s: str, t: str) -> str` returning the minimum window in s containing all chars of t (with multiplicity), or '' if none.",
         "assert min_window_sub('ADOBECODEBANC', 'ABC') == 'BANC'\nassert min_window_sub('a', 'aa') == ''"),
        ("n_queens", "Write a Python function `count_n_queens(n: int) -> int` returning the number of distinct N-Queens solutions.",
         "assert count_n_queens(1) == 1\nassert count_n_queens(4) == 2\nassert count_n_queens(8) == 92"),
        ("lcs", "Write a Python function `lcs_length(a: str, b: str) -> int` returning the longest common subsequence length.",
         "assert lcs_length('abcde', 'ace') == 3\nassert lcs_length('abc', 'def') == 0\nassert lcs_length('aggtab', 'gxtxayb') == 4"),
        ("decode_ways", "Write a Python function `num_decodings(s: str) -> int` where '1'->A .. '26'->Z.",
         "assert num_decodings('12') == 2\nassert num_decodings('226') == 3\nassert num_decodings('06') == 0\nassert num_decodings('10') == 1"),
        ("trie", "Write a Python class `Trie` with `insert(word: str)`, `search(word: str) -> bool`, `starts_with(prefix: str) -> bool`.",
         "t=Trie(); t.insert('apple'); assert t.search('apple') is True and t.search('app') is False and t.starts_with('app') is True; t.insert('app'); assert t.search('app') is True"),
        ("jump_game", "Write a Python function `min_jumps(nums: list[int]) -> int` returning the minimum jumps from index 0 to the last index (always reachable).",
         "assert min_jumps([2,3,1,1,4]) == 2\nassert min_jumps([2,3,0,1,4]) == 2\nassert min_jumps([0]) == 0"),
        ("islands", "Write a Python function `num_islands(grid: list[list[str]]) -> int` counting 4-connected '1' islands.",
         "assert num_islands([['1','1','0'],['1','0','0'],['0','0','1']]) == 2\nassert num_islands([['0','0'],['0','0']]) == 0"),
        ("knapsack", "Write a Python function `knapsack_01(weights: list[int], values: list[int], cap: int) -> int`.",
         "assert knapsack_01([1,3,4,5], [1,4,5,7], 7) == 9\nassert knapsack_01([2,3,4], [3,4,5], 5) == 7"),
    ]
    return [
        {
            "id": f"code_{name}",
            "domain": "python_code",
            "prompt": f"{desc}\nReturn only clean Python code inside a ```python code block.",
            "tests": tests,
        }
        for name, desc, tests in raw
    ]


def build_stem_logic_tasks() -> list[dict[str, Any]]:
    raw = [
        ("In a standard TCP 3-way handshake, which flags are set on the second packet sent by the server? Reply with ONLY the option letter: A) SYN B) SYN-ACK C) ACK D) FIN-ACK", "B"),
        ("What is the worst-case time complexity of quicksort with Lomuto partition on an already-sorted array? Reply with ONLY the option letter: A) O(n) B) O(n log n) C) O(n^2) D) O(2^n)", "C"),
        ("If P -> Q and ~Q are both true, what follows by modus tollens? Reply with ONLY the option letter: A) P B) ~P C) Q D) P and Q", "B"),
        ("Which data structure supports O(1) amortized push, pop, and get-minimum? Reply with ONLY the option letter: A) Binary heap B) Min-stack (auxiliary min stack) C) Balanced BST D) Skip list", "B"),
        ("An ideal gas undergoes isothermal expansion at constant temperature T. Its internal energy U: Reply with ONLY the option letter: A) Increases B) Decreases C) Stays constant D) Becomes zero", "C"),
        ("In IEEE-754 binary32 (float32), how many bits are used for the exponent field? Reply with ONLY the option letter: A) 5 B) 8 C) 11 D) 23", "B"),
        ("In BF16 (bfloat16), how many significand (explicit mantissa) bits exist? Reply with ONLY the option letter: A) 7 B) 10 C) 8 D) 3", "A"),
        ("In OCP MXFP8 E4M3 with UE8M0 block scaling, how many elements share one scale factor? Reply with ONLY the option letter: A) 16 B) 32 C) 64 D) 128", "B"),
        ("Which sorting algorithm is NOT comparison-based and runs in O(n + k)? Reply with ONLY the option letter: A) Merge sort B) Heapsort C) Counting sort D) Timsort", "C"),
        ("A binary tree has 15 nodes. What is its minimum possible height (root at height 0)? Reply with ONLY the option letter: A) 2 B) 3 C) 4 D) 5", "B"),
        ("All Bloops are Razzies. All Razzies are Lazzies. Therefore all Bloops are definitely Lazzies. True or False? Reply with ONLY A) True B) False", "A"),
        ("Some A are B. All B are C. Does it follow that all A are C? Reply with ONLY A) Yes B) No", "B"),
        ("In Git, which command creates a new commit that undoes the changes of an earlier commit without rewriting history? Reply with ONLY A) git reset --hard B) git revert C) git rebase D) git clean", "B"),
        ("What is the pH of a 0.001 M strong monoprotic acid (HCl) aqueous solution at 25°C? Reply with ONLY A) 1 B) 2 C) 3 D) 11", "C"),
        ("In a CUDA warp on NVIDIA GPUs, how many threads execute in SIMT lockstep? Reply with ONLY A) 16 B) 32 C) 64 D) 128", "B"),
        ("Which HTTP status code indicates 'Too Many Requests'? Reply with ONLY A) 403 B) 408 C) 422 D) 429", "D"),
        ("In SQL, which isolation level prevents phantom reads according to the ANSI SQL-92 standard? Reply with ONLY A) Read Uncommitted B) Read Committed C) Repeatable Read D) Serializable", "D"),
        ("What is the derivative of ln(x^3) with respect to x (for x > 0)? Reply with ONLY A) 1/x^3 B) 3/x C) 3x^2 D) 1/(3x)", "B"),
        ("Two fair coins are tossed. Given that at least one is Heads, what is the probability both are Heads? Reply with ONLY A) 1/2 B) 1/3 C) 1/4 D) 2/3", "B"),
        ("Which enzyme synthesizes mRNA from a DNA template during transcription? Reply with ONLY A) DNA ligase B) RNA polymerase C) Helicase D) Reverse transcriptase", "B"),
        ("In Big-O notation, what is the solution to the recurrence T(n) = 2T(n/2) + n? Reply with ONLY A) O(n) B) O(n log n) C) O(n^2) D) O(log n)", "B"),
        ("A 3-bit two's complement signed integer can represent values in what range? Reply with ONLY A) -3 to 3 B) -4 to 3 C) -4 to 4 D) 0 to 7", "B"),
        ("Which OSI layer is responsible for end-to-end reliable transport (e.g., TCP)? Reply with ONLY A) Layer 2 B) Layer 3 C) Layer 4 D) Layer 5", "C"),
        ("In linear algebra, a square matrix A is orthogonal if A^T A equals: Reply with ONLY A) 0 B) I C) A D) -I", "B"),
        ("What is the escape velocity ratio if a planet has the same radius as Earth but 4 times Earth's mass? Reply with ONLY A) 1x B) 2x C) 4x D) 16x", "B"),
        ("In Linux virtual memory, what maps virtual page numbers to physical frame numbers in hardware? Reply with ONLY A) ALU B) TLB C) DMA D) IRQ", "B"),
        ("If a hash table uses separate chaining with uniform hashing and load factor alpha, what is the expected unsuccessful search time? Reply with ONLY A) O(1 + alpha) B) O(log n) C) O(n) D) O(alpha^2)", "A"),
        ("Which normal form eliminates transitive dependencies of non-key attributes on candidate keys? Reply with ONLY A) 1NF B) 2NF C) 3NF D) UNF", "C"),
        ("In Bayesian inference, P(A|B) = P(B|A)P(A) / P(B). What is P(A) called? Reply with ONLY A) Likelihood B) Posterior C) Prior D) Evidence", "C"),
        ("Which C++20 keyword specifies a function must be evaluated at compile time? Reply with ONLY A) constexpr B) consteval C) constinit D) inline", "B"),
    ]
    return [
        {"id": f"stem_{i:02d}", "domain": "stem_logic", "prompt": q, "expected": ans}
        for i, (q, ans) in enumerate(raw)
    ]


def build_tool_tasks() -> list[dict[str, Any]]:
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get current weather for a city.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                    },
                    "required": ["city"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "search_flights",
                "description": "Search one-way flights between airports.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "origin": {"type": "string"},
                        "destination": {"type": "string"},
                        "date": {"type": "string"},
                        "passengers": {"type": "integer"},
                    },
                    "required": ["origin", "destination", "date"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "convert_currency",
                "description": "Convert an amount between two ISO currencies.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "amount": {"type": "number"},
                        "from_currency": {"type": "string"},
                        "to_currency": {"type": "string"},
                    },
                    "required": ["amount", "from_currency", "to_currency"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "create_calendar_event",
                "description": "Schedule a calendar meeting.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "title": {"type": "string"},
                        "date": {"type": "string"},
                        "duration_minutes": {"type": "integer"},
                    },
                    "required": ["title", "date"],
                },
            },
        },
    ]
    cases = [
        ("What's the weather in Berlin in celsius?", "auto", "get_weather", lambda a: "berlin" in a.get("city", "").lower() and a.get("unit") == "celsius"),
        ("Check the weather in New York in fahrenheit.", "auto", "get_weather", lambda a: "new york" in a.get("city", "").lower() and a.get("unit") == "fahrenheit"),
        ("Find flights from MUC to SFO on 2026-07-15 for 2 passengers.", "auto", "search_flights", lambda a: a.get("origin", "").upper() == "MUC" and a.get("destination", "").upper() == "SFO" and a.get("passengers") == 2),
        ("Convert 250 EUR to USD.", "auto", "convert_currency", lambda a: abs(float(a.get("amount", 0)) - 250) < 0.01 and a.get("from_currency", "").upper() == "EUR" and a.get("to_currency", "").upper() == "USD"),
        ("Schedule a 45-minute 'Architecture Review' meeting on 2026-08-01.", "auto", "create_calendar_event", lambda a: "architecture" in a.get("title", "").lower() and a.get("duration_minutes") == 45),
        ("How warm is it in Tokyo right now?", {"type": "function", "function": {"name": "get_weather"}}, "get_weather", lambda a: "tokyo" in a.get("city", "").lower()),
        ("I need to fly from FRA to NRT on 2026-09-10.", "required", "search_flights", lambda a: "FRA" in a.get("origin", "").upper() and "NRT" in a.get("destination", "").upper()),
        ("How much is 1000 JPY in GBP?", "required", "convert_currency", lambda a: abs(float(a.get("amount", 0)) - 1000) < 0.01 and a.get("from_currency", "").upper() == "JPY"),
        ("Book a 30 minute 'Standup' on 2026-10-05.", {"type": "function", "function": {"name": "create_calendar_event"}}, "create_calendar_event", lambda a: "standup" in a.get("title", "").lower() and a.get("duration_minutes") == 30),
        ("Weather check for Zurich in celsius please.", "auto", "get_weather", lambda a: "zurich" in a.get("city", "").lower() or "zürich" in a.get("city", "").lower()),
        ("Search flights from LHR to JFK on 2026-11-20 for 1 person.", "auto", "search_flights", lambda a: a.get("origin", "").upper() == "LHR" and a.get("destination", "").upper() == "JFK"),
        ("Change 99.5 USD into CHF.", "auto", "convert_currency", lambda a: abs(float(a.get("amount", 0)) - 99.5) < 0.1 and a.get("to_currency", "").upper() == "CHF"),
        ("Create event 'Demo Day' on 2026-12-01 for 60 minutes.", "auto", "create_calendar_event", lambda a: "demo" in a.get("title", "").lower() and a.get("duration_minutes") == 60),
        ("Tell me the weather in Sydney (celsius).", "required", "get_weather", lambda a: "sydney" in a.get("city", "").lower()),
        ("Look up flights from CDG to SIN on 2026-06-12 for 3 people.", "auto", "search_flights", lambda a: a.get("origin", "").upper() == "CDG" and a.get("destination", "").upper() == "SIN" and a.get("passengers") == 3),
        ("Convert 500 GBP to EUR.", {"type": "function", "function": {"name": "convert_currency"}}, "convert_currency", lambda a: abs(float(a.get("amount", 0)) - 500) < 0.01 and a.get("from_currency", "").upper() == "GBP"),
        ("Schedule 'Sprint Planning' on 2026-05-04 lasting 90 minutes.", "required", "create_calendar_event", lambda a: "sprint" in a.get("title", "").lower() and a.get("duration_minutes") == 90),
        ("Weather in Austin in fahrenheit.", "auto", "get_weather", lambda a: "austin" in a.get("city", "").lower() and a.get("unit") == "fahrenheit"),
        ("Flights from AMS to BOS on 2026-08-22.", "auto", "search_flights", lambda a: a.get("origin", "").upper() == "AMS" and a.get("destination", "").upper() == "BOS"),
        ("Just explain what a prime number is — do NOT call any tools.", "none", None, lambda a: True),
    ]
    return [
        {"id": f"tool_{i:02d}", "domain": "tool_calling", "prompt": p, "tools": tools, "tool_choice": tc, "expected_fn": fn, "check": chk}
        for i, (p, tc, fn, chk) in enumerate(cases)
    ]


def build_json_schema_tasks() -> list[dict[str, Any]]:
    cases = [
        ("Give capital and continent of Germany.",
         {"type": "object", "properties": {"capital": {"type": "string"}, "continent": {"type": "string", "enum": ["Europe", "Asia", "Africa", "Americas", "Oceania"]}}, "required": ["capital", "continent"], "additionalProperties": False},
         lambda j: j["capital"].lower() == "berlin" and j["continent"] == "Europe"),
        ("Return the first 5 prime numbers in ascending order.",
         {"type": "object", "properties": {"primes": {"type": "array", "items": {"type": "integer"}, "minItems": 5, "maxItems": 5}}, "required": ["primes"], "additionalProperties": False},
         lambda j: j["primes"] == [2, 3, 5, 7, 11]),
        ("Compute 14 * 15 and state whether the result is even.",
         {"type": "object", "properties": {"product": {"type": "integer"}, "is_even": {"type": "boolean"}}, "required": ["product", "is_even"], "additionalProperties": False},
         lambda j: j["product"] == 210 and j["is_even"] is True),
        ("Give the chemical symbol and atomic number of Oxygen.",
         {"type": "object", "properties": {"symbol": {"type": "string"}, "atomic_number": {"type": "integer"}}, "required": ["symbol", "atomic_number"], "additionalProperties": False},
         lambda j: j["symbol"] == "O" and j["atomic_number"] == 8),
        ("Classify sentiment of 'The latency dropped in half and everything works flawlessly!'",
         {"type": "object", "properties": {"sentiment": {"type": "string", "enum": ["positive", "neutral", "negative"]}, "confidence": {"type": "number"}}, "required": ["sentiment", "confidence"], "additionalProperties": False},
         lambda j: j["sentiment"] == "positive" and 0.0 <= j["confidence"] <= 1.0),
        ("Extract name, age, and city from: 'Dr. Elena Rostova, aged 38, lives in Vienna.'",
         {"type": "object", "properties": {"name": {"type": "string"}, "age": {"type": "integer"}, "city": {"type": "string"}}, "required": ["name", "age", "city"], "additionalProperties": False},
         lambda j: "rostova" in j["name"].lower() and j["age"] == 38 and "vienna" in j["city"].lower()),
        ("Give info about Japan (capital, island_nation boolean, currency_code).",
         {"type": "object", "properties": {"capital": {"type": "string"}, "island_nation": {"type": "boolean"}, "currency_code": {"type": "string"}}, "required": ["capital", "island_nation", "currency_code"], "additionalProperties": False},
         lambda j: j["capital"].lower() == "tokyo" and j["island_nation"] is True and j["currency_code"].upper() == "JPY"),
        ("Return nested author and book metadata for '1984' by George Orwell (1949).",
         {"type": "object", "properties": {"book": {"type": "object", "properties": {"title": {"type": "string"}, "year": {"type": "integer"}}, "required": ["title", "year"], "additionalProperties": False}, "author": {"type": "string"}}, "required": ["book", "author"], "additionalProperties": False},
         lambda j: j["book"]["title"] == "1984" and j["book"]["year"] == 1949 and "orwell" in j["author"].lower()),
        ("Return RGB integers for pure green.",
         {"type": "object", "properties": {"r": {"type": "integer"}, "g": {"type": "integer"}, "b": {"type": "integer"}}, "required": ["r", "g", "b"], "additionalProperties": False},
         lambda j: j["r"] == 0 and j["g"] == 255 and j["b"] == 0),
        ("List the 3 primary colors of light (additive RGB) as lowercase strings.",
         {"type": "object", "properties": {"colors": {"type": "array", "items": {"type": "string"}, "minItems": 3, "maxItems": 3}}, "required": ["colors"], "additionalProperties": False},
         lambda j: set(c.lower() for c in j["colors"]) == {"red", "green", "blue"}),
        ("Compute 2^10 and 2^12.",
         {"type": "object", "properties": {"pow10": {"type": "integer"}, "pow12": {"type": "integer"}}, "required": ["pow10", "pow12"], "additionalProperties": False},
         lambda j: j["pow10"] == 1024 and j["pow12"] == 4096),
        ("Identify the HTTP method for reading a resource and its idempotency.",
         {"type": "object", "properties": {"method": {"type": "string", "enum": ["GET", "POST", "PUT", "DELETE"]}, "idempotent": {"type": "boolean"}}, "required": ["method", "idempotent"], "additionalProperties": False},
         lambda j: j["method"] == "GET" and j["idempotent"] is True),
        ("Give the boiling point of water at 1 atm in both Celsius and Fahrenheit.",
         {"type": "object", "properties": {"celsius": {"type": "number"}, "fahrenheit": {"type": "number"}}, "required": ["celsius", "fahrenheit"], "additionalProperties": False},
         lambda j: abs(j["celsius"] - 100) < 0.1 and abs(j["fahrenheit"] - 212) < 0.1),
        ("Extract two items with qty from: 'Order: 3 laptops and 5 monitors.'",
         {"type": "object", "properties": {"items": {"type": "array", "items": {"type": "object", "properties": {"name": {"type": "string"}, "qty": {"type": "integer"}}, "required": ["name", "qty"], "additionalProperties": False}, "minItems": 2, "maxItems": 2}}, "required": ["items"], "additionalProperties": False},
         lambda j: sum(x["qty"] for x in j["items"]) == 8),
        ("Return null for error and status 'ok' for a healthy check.",
         {"type": "object", "properties": {"status": {"type": "string", "enum": ["ok", "fail"]}, "error": {"type": "null"}}, "required": ["status", "error"], "additionalProperties": False},
         lambda j: j["status"] == "ok" and j["error"] is None),
        ("How many days are in February in the leap year 2024 vs 2025?",
         {"type": "object", "properties": {"days_2024": {"type": "integer"}, "days_2025": {"type": "integer"}}, "required": ["days_2024", "days_2025"], "additionalProperties": False},
         lambda j: j["days_2024"] == 29 and j["days_2025"] == 28),
        ("Give planet name and order_from_sun for the 4th planet from the Sun.",
         {"type": "object", "properties": {"planet": {"type": "string"}, "order_from_sun": {"type": "integer"}}, "required": ["planet", "order_from_sun"], "additionalProperties": False},
         lambda j: j["planet"].lower() == "mars" and j["order_from_sun"] == 4),
        ("Convert 'hello world' to uppercase and give its character length.",
         {"type": "object", "properties": {"upper": {"type": "string"}, "length": {"type": "integer"}}, "required": ["upper", "length"], "additionalProperties": False},
         lambda j: j["upper"] == "HELLO WORLD" and j["length"] == 11),
        ("Identify the language of 'Bonjour tout le monde' as an ISO 639-1 code.",
         {"type": "object", "properties": {"iso_code": {"type": "string", "enum": ["en", "de", "fr", "es"]}}, "required": ["iso_code"], "additionalProperties": False},
         lambda j: j["iso_code"] == "fr"),
        ("Return the sum and product of [3, 4, 5].",
         {"type": "object", "properties": {"sum": {"type": "integer"}, "product": {"type": "integer"}}, "required": ["sum", "product"], "additionalProperties": False},
         lambda j: j["sum"] == 12 and j["product"] == 60),
    ]
    return [
        {"id": f"json_{i:02d}", "domain": "json_schema", "prompt": p, "schema": s, "check": chk}
        for i, (p, s, chk) in enumerate(cases)
    ]


def build_long_context_tasks() -> list[dict[str, Any]]:
    # 12 multi-needle retrieval tasks across 4K, 12K, 24K, 48K tokens!
    configs = [
        (4000, 0.15, "COBALT-4821-DELTA"),
        (4000, 0.50, "AMBER-9304-PULSE"),
        (4000, 0.85, "QUARTZ-1178-NOVA"),
        (12000, 0.15, "TITAN-6642-VECTOR"),
        (12000, 0.50, "ONYX-3519-MATRIX"),
        (12000, 0.85, "BERYL-8027-PRISM"),
        (24000, 0.15, "ZIRCON-5290-ORBIT"),
        (24000, 0.50, "JASPER-7741-SOLAR"),
        (24000, 0.85, "TOPAZ-2468-QUASAR"),
        (48000, 0.15, "GARNET-9913-COMET"),
        (48000, 0.50, "OPAL-4052-NEBULA"),
        (48000, 0.85, "AGATE-6184-PULSAR"),
    ]
    base_sentence = "Telemetry archive record confirming nominal voltage, thermal stability, and optical link integrity across storage bay sector. "
    tasks = []
    for i, (target_toks, frac, code) in enumerate(configs):
        # ~19 tokens per base_sentence
        reps = max(10, target_toks // 19)
        pos = int(reps * frac)
        parts = [f"[LOG {k:05d}] {base_sentence}" for k in range(reps)]
        parts.insert(pos, f"\n[TELEMETRY MARKER] The station calibration identifier is {code}. Record this exact token.\n")
        doc = "".join(parts)
        tasks.append({
            "id": f"ctx_{target_toks//1000}k_{int(frac*100)}",
            "domain": "long_context",
            "prompt": doc + "\n\nQuestion: What is the exact station calibration identifier recorded in the telemetry marker above? Reply with ONLY the identifier.",
            "expected": code,
        })
    return tasks


def build_vision_tasks() -> list[dict[str, Any]]:
    RED, GREEN, BLUE, YELLOW, WHITE, BLACK = (235, 30, 30), (30, 200, 50), (30, 60, 235), (240, 220, 30), (245, 245, 245), (20, 20, 20)
    tasks = []

    def add(name, png, prompt, check):
        tasks.append({"id": f"vis_{name}", "domain": "pixtral_vis", "png": png, "prompt": prompt, "check": check})

    # 1-4: Left/Right & Top/Bottom color splits
    add("lr_rb", make_png_from_pixels(224, 224, lambda x, y: RED if x < 112 else BLUE),
        "What color is on the LEFT half and what color is on the RIGHT half? Answer briefly.",
        lambda s: "red" in s.lower() and "blue" in s.lower())
    add("tb_gy", make_png_from_pixels(224, 224, lambda x, y: GREEN if y < 112 else YELLOW),
        "What color is on the TOP half and what color is on the BOTTOM half? Answer briefly.",
        lambda s: "green" in s.lower() and "yellow" in s.lower())
    add("lr_bw", make_png_from_pixels(224, 224, lambda x, y: BLACK if x < 112 else WHITE),
        "Is the left side black or white? Answer with one word.",
        lambda s: "black" in s.lower())
    add("solid_green", make_png_from_pixels(196, 196, lambda x, y: GREEN),
        "What single solid color fills this entire image? Answer with one word.",
        lambda s: "green" in s.lower())

    # 5-6: 4-quadrant grids
    add("quad_tl_red", make_png_from_pixels(224, 224, lambda x, y: RED if (x < 112 and y < 112) else (BLUE if (x >= 112 and y < 112) else (GREEN if (x < 112 and y >= 112) else YELLOW))),
        "Which corner (top-left, top-right, bottom-left, or bottom-right) is YELLOW?",
        lambda s: "bottom" in s.lower() and "right" in s.lower())
    add("quad_tr_blue", make_png_from_pixels(224, 224, lambda x, y: RED if (x < 112 and y < 112) else (BLUE if (x >= 112 and y < 112) else (GREEN if (x < 112 and y >= 112) else YELLOW))),
        "Which corner (top-left, top-right, bottom-left, or bottom-right) is GREEN?",
        lambda s: "bottom" in s.lower() and "left" in s.lower())

    # 7-8: Centered circle vs square
    add("red_circle", make_png_from_pixels(224, 224, lambda x, y: RED if (x - 112) ** 2 + (y - 112) ** 2 < 65 ** 2 else WHITE),
        "What shape (circle or square) and what color is in the center of this white image?",
        lambda s: "circle" in s.lower() and "red" in s.lower())
    add("blue_square", make_png_from_pixels(224, 224, lambda x, y: BLUE if (60 <= x <= 164 and 60 <= y <= 164) else WHITE),
        "What shape (circle or square) and what color is in the center of this white image?",
        lambda s: "square" in s.lower() and "blue" in s.lower())

    # 9-10: Counting vertical colored bars (3 bars vs 4 bars)
    def bars_png(n_bars):
        def px(x, y):
            if y < 30 or y > 194:
                return WHITE
            stride = 224 // (n_bars * 2 + 1)
            idx = x // stride
            return BLUE if (idx % 2 == 1 and idx // 2 < n_bars) else WHITE
        return make_png_from_pixels(224, 224, px)

    add("count_3bars", bars_png(3), "How many vertical blue bars are shown on the white background? Reply with just the number.",
        lambda s: "3" in s or "three" in s.lower())
    add("count_4bars", bars_png(4), "How many vertical blue bars are shown on the white background? Reply with just the number.",
        lambda s: "4" in s or "four" in s.lower())

    # 11-12: Bar chart height comparison (tallest bar!)
    def chart_png(heights):
        # 3 bars: Red (left), Green (middle), Blue (right)
        colors = [RED, GREEN, BLUE]
        def px(x, y):
            for idx, h in enumerate(heights):
                x0 = 28 + idx * 64
                if x0 <= x < x0 + 40 and y >= 210 - h and y <= 210:
                    return colors[idx]
            return WHITE
        return make_png_from_pixels(224, 224, px)

    add("chart_green_tallest", chart_png([70, 175, 110]),
        "There are three colored bars (red, green, blue). Which color bar is the TALLEST? Reply with one word.",
        lambda s: "green" in s.lower())
    add("chart_red_tallest", chart_png([180, 65, 100]),
        "There are three colored bars (red, green, blue). Which color bar is the TALLEST? Reply with one word.",
        lambda s: "red" in s.lower())
    return tasks


# ---------------------------------------------------------------------------
# Task Executor
# ---------------------------------------------------------------------------
def run_task(task: dict[str, Any], base_url: str, model: str, effort: str,
             temperature: float, top_p: float, min_p: float, seed: int | None,
             thinking_budget: int | None = None) -> dict[str, Any]:
    dom = task["domain"]
    high_or_max = effort in ("high", "max")
    max_toks = (8192 if high_or_max else 1024) if dom in ("math_cot", "python_code") else (
        2048 if high_or_max else 512
    )
    payload: dict[str, Any] = {
        "model": model,
        "reasoning_effort": effort,
        "temperature": temperature,
        "top_p": top_p,
        "min_p": min_p,
        "max_tokens": max_toks,
    }
    if seed is not None:
        payload["seed"] = seed
    if thinking_budget is not None:
        payload["thinking_budget"] = thinking_budget
    if dom == "pixtral_vis":
        payload["messages"] = [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{task['png']}"}},
                {"type": "text", "text": task["prompt"]},
            ],
        }]
    else:
        payload["messages"] = [{"role": "user", "content": task["prompt"]}]

    if dom == "tool_calling":
        payload["tools"] = task["tools"]
        payload["tool_choice"] = task["tool_choice"]
    elif dom == "json_schema":
        payload["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": task["id"], "strict": True, "schema": task["schema"]},
        }

    try:
        resp, dt = call_chat(base_url, payload, timeout=300)
    except Exception as exc:
        return {"id": task["id"], "domain": dom, "pass": False, "error": str(exc), "latency_s": 0.0, "completion_tokens": 0}

    ch = resp["choices"][0]
    msg = ch["message"]
    content = msg.get("content") or ""
    usage = resp.get("usage") or {}
    comp_toks = int(usage.get("completion_tokens", 0))
    prompt_toks = int(usage.get("prompt_tokens", 0))

    passed = False
    detail = ""
    if dom == "math_cot":
        got = extract_final_number(content)
        passed = num_close(got, task["expected"])
        detail = f"got={got} exp={task['expected']}"
    elif dom == "python_code":
        code = extract_python_code(content)
        passed, err = run_python_tests(code, task["tests"])
        detail = "ok" if passed else err
    elif dom == "stem_logic":
        m = re.findall(r"\b([A-D])\b", content.strip())
        got = m[-1] if m else (content.strip()[:1].upper())
        passed = got == task["expected"]
        detail = f"got={got} exp={task['expected']}"
    elif dom == "tool_calling":
        tcs = msg.get("tool_calls") or []
        if task["expected_fn"] is None:
            passed = len(tcs) == 0 and len(content.strip()) > 10
            detail = f"tcs={len(tcs)}"
        else:
            if tcs and tcs[0]["function"]["name"] == task["expected_fn"]:
                try:
                    args = json.loads(tcs[0]["function"]["arguments"])
                    passed = bool(task["check"](args))
                    detail = f"args={args}"
                except Exception as exc:
                    detail = f"bad_args:{exc}"
            else:
                detail = f"got_tc={tcs}"
    elif dom == "json_schema":
        try:
            obj = json.loads(content)
            passed = bool(task["check"](obj))
            detail = f"json={obj}"
        except Exception as exc:
            detail = f"bad_json:{exc} raw={content[:80]!r}"
    elif dom == "long_context":
        passed = task["expected"] in content
        detail = f"got={content[:60]!r} exp={task['expected']}"
    elif dom == "pixtral_vis":
        passed = bool(task["check"](content))
        detail = f"got={content[:60]!r}"

    return {
        "id": task["id"],
        "domain": dom,
        "pass": passed,
        "detail": detail,
        "latency_s": round(dt, 3),
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8002")
    ap.add_argument("--model", default="mistral-5-nano")
    ap.add_argument("--label", required=True)
    ap.add_argument("--effort", default="low")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--min-p", type=float, default=0.005)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-seed", action="store_true", help="omit seed to exercise unseeded stochastic sampling")
    ap.add_argument("--recommended-sampling", action="store_true",
                    help="use Mistral 5 recommended sampling (temp=1.0, top_p=1.0, min_p=0.005, unseeded)")
    ap.add_argument("--thinking-budget", type=int, default=None,
                    help="optional thinking_budget token cap per request")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--domains", default="all", help="comma-separated or 'all'")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.recommended_sampling:
        args.temperature = 1.0
        args.top_p = 1.0
        args.min_p = 0.005
        args.no_seed = True

    all_tasks = (
        build_math_tasks()
        + build_coding_tasks()
        + build_stem_logic_tasks()
        + build_tool_tasks()
        + build_json_schema_tasks()
        + build_long_context_tasks()
        + build_vision_tasks()
    )
    if args.domains != "all":
        keep = set(args.domains.split(","))
        all_tasks = [t for t in all_tasks if t["domain"] in keep]

    # Run short tasks concurrently, long_context sequentially (to avoid memory spikes at 48K).
    short_tasks = [t for t in all_tasks if t["domain"] != "long_context"]
    long_tasks = [t for t in all_tasks if t["domain"] == "long_context"]

    t0 = time.monotonic()
    results: list[dict[str, Any]] = []
    eff_seed = None if args.no_seed else args.seed
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        futs = [
            ex.submit(run_task, t, args.base_url, args.model, args.effort,
                      args.temperature, args.top_p, args.min_p, eff_seed,
                      args.thinking_budget)
            for t in short_tasks
        ]
        for f in concurrent.futures.as_completed(futs):
            results.append(f.result())

    for t in long_tasks:
        results.append(run_task(t, args.base_url, args.model, args.effort,
                                args.temperature, args.top_p, args.min_p, eff_seed,
                                args.thinking_budget))

    wall_s = time.monotonic() - t0
    by_dom: dict[str, list[dict[str, Any]]] = {}
    for r in results:
        by_dom.setdefault(r["domain"], []).append(r)

    summary: dict[str, Any] = {
        "label": args.label,
        "effort": args.effort,
        "temperature": args.temperature,
        "min_p": args.min_p,
        "wall_seconds": round(wall_s, 2),
        "total_passed": sum(1 for r in results if r["pass"]),
        "total_tasks": len(results),
        "total_accuracy": round(100.0 * sum(1 for r in results if r["pass"]) / max(1, len(results)), 2),
        "total_completion_tokens": sum(r["completion_tokens"] for r in results),
        "domains": {},
    }
    print(f"\n=== EVAL SUMMARY [{args.label}] ({summary['total_passed']}/{summary['total_tasks']} = {summary['total_accuracy']:.2f}% in {wall_s:.1f}s) ===")
    for dom in ["math_cot", "python_code", "stem_logic", "tool_calling", "json_schema", "long_context", "pixtral_vis"]:
        if dom not in by_dom:
            continue
        rs = by_dom[dom]
        p = sum(1 for r in rs if r["pass"])
        acc = 100.0 * p / len(rs)
        toks = sum(r["completion_tokens"] for r in rs)
        summary["domains"][dom] = {"passed": p, "total": len(rs), "accuracy": round(acc, 2), "completion_tokens": toks}
        fails = [r["id"] + ":" + r.get("detail", r.get("error", "")) for r in rs if not r["pass"]][:3]
        print(f"  {dom:14s}: {p:2d}/{len(rs):2d} ({acc:5.1f}%)  toks={toks:6d}  sample_fails={fails}")

    with open(args.out, "w") as f:
        json.dump({"summary": summary, "results": results}, f, indent=2)
    print(f"Saved full results to {args.out}")


if __name__ == "__main__":
    main()
