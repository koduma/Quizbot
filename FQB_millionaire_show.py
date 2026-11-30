#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
FQB_millionaire_show.py
=======================
Quiz $ Millionaire TV Show Game & 5-Brain Telemetry Studio for FastQuizBot
Refactored from `FQB_NN_for_Linux_new.py` (enwiki-only edition).

Usage:
  1) Launch Quiz Millionaire Web Show (Human Mode + QuizBot Auto Mode + Live HUD):
       python3 FQB_millionaire_show.py [--port 18090] [--no-browser]
     Place this file inside your `FastQuizbot` folder alongside `metadata2.txt`,
     `offsets.bin`, `indices.bin`, `w_data.bin`, `train2.txt`, `train_num2.txt`,
     `NoAns2.txt`, `counter2.txt`, `nn_weights.txt`, `dbpedia_types.txt`, and
     optional `score_calc.so` / `score_calc.dll`.
     (If launched outside that folder, automatically runs in Lite Fallback mode!)

  2) Run Original FastQuizBot CLI Modes (1:keyboard, 2:txt, 3:testcase, 4:generator, 5:learning):
       python3 FQB_millionaire_show.py --cli

  3) Run Automated Engine + HTTP API Self-Test:
       python3 FQB_millionaire_show.py --selftest
"""

import argparse
import ctypes
import difflib
import json
import math
import mmap
import os
import platform
import random
import re
import shutil
import sys
import tempfile
import threading
import time
import urllib.parse
import urllib.request
import warnings
import webbrowser
from array import array
from bisect import bisect_left
from collections import Counter, defaultdict
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

warnings.simplefilter("ignore")

# Optional heavy/external NLP & math dependencies (loaded gracefully)
try:
    import psutil
except Exception:
    psutil = None

try:
    import Levenshtein
except Exception:
    Levenshtein = None

try:
    from deep_translator import GoogleTranslator
except Exception:
    GoogleTranslator = None

try:
    import requests
except Exception:
    requests = None

try:
    from rank_bm25 import BM25Okapi
except Exception:
    BM25Okapi = None

try:
    from sentence_transformers import CrossEncoder
except Exception:
    CrossEncoder = None

try:
    import sympy
    from sympy import Eq, solve, sympify
except Exception:
    sympy = None

try:
    import nltk
    from nltk.corpus import stopwords
    from nltk.corpus import wordnet as wn
    from nltk.tokenize import sent_tokenize
except Exception:
    nltk = None
    stopwords = None
    wn = None
    sent_tokenize = None

try:
    import wps_tf
except Exception:
    wps_tf = None

try:
    import googlesearch
except Exception:
    googlesearch = None

# ==============================================================================
# Constants & Global Structures (Compatible with FQB_NN_for_Linux_new.py)
# ==============================================================================
LIMIT_P = 1000000000
PROBLEM = 217
TABOO = 1000000
RARE = 1600
pick = 15

DEFAULT_STOP_WORDS = {
    "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "your",
    "yours", "he", "him", "his", "himself", "she", "her", "hers", "herself",
    "it", "its", "itself", "they", "them", "their", "theirs", "what", "which",
    "who", "whom", "this", "that", "these", "those", "am", "is", "are", "was",
    "were", "be", "been", "being", "have", "has", "had", "having", "do", "does",
    "did", "doing", "a", "an", "the", "and", "but", "if", "or", "because", "as",
    "until", "while", "of", "at", "by", "for", "with", "about", "against",
    "between", "into", "through", "during", "before", "after", "above", "below",
    "to", "from", "up", "down", "in", "out", "on", "off", "over", "under",
    "again", "further", "then", "once", "here", "there", "when", "where", "why",
    "how", "all", "any", "both", "each", "few", "more", "most", "other", "some",
    "such", "no", "nor", "not", "only", "own", "same", "so", "than", "too",
    "very", "can", "will", "just", "should", "now"
}

STOP_WORDS = set(DEFAULT_STOP_WORDS)
if nltk is not None and stopwords is not None:
    try:
        STOP_WORDS = set(stopwords.words("english"))
    except Exception:
        pass


def split_sentences_en(text: str) -> list:
    if not text:
        return []
    if sent_tokenize is not None:
        try:
            return sent_tokenize(text)
        except Exception:
            pass
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"\'])", text.strip())
    return [p.strip() for p in parts if p.strip()]


# ==============================================================================
# Verbatim English Wikipedia (enwiki) Offline Fallback Bank (15 Prize Stages)
# Strictly sourced from English Wikipedia lead extracts (`en.wikipedia.org`).
# ==============================================================================
ENWIKI_OFFLINE_BANK = [
    {"tier": 1, "ans": "Photosynthesis", "type": "BiologicalProcess",
     "en": "____ is a system of biological processes by which photosynthetic organisms, such as most plants, algae, and cyanobacteria, convert light energy, typically from sunlight, into the chemical energy necessary to fuel their metabolism.",
     "ja": "植物・藻類・シアノバクテリアなどが光エネルギーを化学エネルギーに変換する生物学的プロセスは？",
     "dist": ["Cellular respiration", "Fermentation", "Osmosis"]},
    {"tier": 1, "ans": "Jupiter", "type": "Planet",
     "en": "____ is the fifth planet from the Sun and the largest in the Solar System. It is a gas giant with a mass more than two and a half times that of all the other planets in the Solar System combined.",
     "ja": "太陽系で太陽から5番目に位置し、他の全惑星の合計質量の2.5倍以上を持つ最大のガス惑星は？",
     "dist": ["Saturn", "Neptune", "Venus"]},
    {"tier": 2, "ans": "William Shakespeare", "type": "Person",
     "en": "____ was an English playwright, poet and actor. He is widely regarded as the greatest writer in the English language and the world's pre-eminent dramatist, often called England's national poet and the 'Bard of Avon'.",
     "ja": "『エイヴォンの詩人』とも呼ばれ、英語圏で最も偉大な劇作家・詩人と評されるイングランドの人物は？",
     "dist": ["Charles Dickens", "Geoffrey Chaucer", "Christopher Marlowe"]},
    {"tier": 2, "ans": "DNA", "type": "Biomolecule",
     "en": "Deoxyribonucleic acid, commonly abbreviated as ____, is a polymer composed of two polynucleotide chains that coil around each other to form a double helix carrying genetic instructions for all known organisms.",
     "ja": "2本のポリヌクレオチド鎖が二重らせんを形成し、全生物の遺伝情報を担う生体高分子は？",
     "dist": ["ATP", "RNA", "Hemoglobin"]},
    {"tier": 3, "ans": "Mount Everest", "type": "Mountain",
     "en": "____ is Earth's highest mountain above sea level, located in the Mahalangur Himal sub-range of the Himalayas. The China–Nepal border runs across its summit point of 8,848.86 m.",
     "ja": "ヒマラヤ山脈に位置し、中国とネパールの国境が山頂を通る標高世界最高峰は？",
     "dist": ["K2", "Kangchenjunga", "Matterhorn"]},
    {"tier": 3, "ans": "Python (programming language)", "type": "ProgrammingLanguage",
     "en": "____ is a high-level, general-purpose programming language. Its design philosophy emphasizes code readability with the use of significant indentation, created by Guido van Rossum and first released in 1991.",
     "ja": "グイド・ヴァンロッサムが設計し、インデントによる可読性を重視した汎用プログラミング言語は？",
     "dist": ["Ruby (programming language)", "Java (programming language)", "Haskell"]},
    {"tier": 4, "ans": "Albert Einstein", "type": "Scientist",
     "en": "____ was a German-born theoretical physicist who is best known for developing the theory of relativity. He also made important contributions to quantum mechanics and received the 1921 Nobel Prize in Physics for his discovery of the law of the photoelectric effect.",
     "ja": "相対性理論を構築し、光電効果の法則で1921年ノーベル物理学賞を受賞した理論物理学者は？",
     "dist": ["Niels Bohr", "Max Planck", "Werner Heisenberg"]},
    {"tier": 5, "ans": "Great Wall of China", "type": "Monument",
     "en": "The ____ is a series of fortifications that were built across the historical northern borders of ancient Chinese states and Imperial China as protection against various nomadic groups from the Eurasian Steppe.",
     "ja": "ユーラシア・ステップの遊牧民からの防衛のため、中国北方の国境沿いに築かれた城壁群は？",
     "dist": ["Forbidden City", "Terracotta Army", "Hadrian's Wall"]},
    {"tier": 6, "ans": "Rosetta Stone", "type": "Artifact",
     "en": "The ____ is a stele of granodiorite inscribed with three versions of a decree issued in 196 BC during the Ptolemaic dynasty of Egypt, in Ancient Egyptian hieroglyphs, Demotic script, and Ancient Greek.",
     "ja": "紀元前196年のプトレマイオス朝の勅令が3種の文字で刻まれた石碑は？",
     "dist": ["Code of Hammurabi", "Behistun Inscription", "Dead Sea Scrolls"]},
    {"tier": 7, "ans": "Alan Turing", "type": "Scientist",
     "en": "____ was an English mathematician, computer scientist, logician, cryptanalyst, philosopher and theoretical biologist. During the Second World War, he worked for the Government Code and Cypher School at Bletchley Park, Britain's codebreaking centre.",
     "ja": "第二次世界大戦中にブレッチリー・パークで暗号解読に従事したイギリスの数学者・計算機科学者は？",
     "dist": ["John von Neumann", "Claude Shannon", "Alonzo Church"]},
    {"tier": 8, "ans": "Penicillin", "type": "Drug",
     "en": "____ is a group of beta-lactam antibiotics originally obtained from Penicillium moulds, principally P. chrysogenum and P. rubens. Most clinical forms were discovered after Alexander Fleming noticed antibacterial action in 1928.",
     "ja": "1928年にアレクサンダー・フレミングが発見したβ-ラクタム系抗生物質群は？",
     "dist": ["Streptomycin", "Insulin", "Aspirin"]},
    {"tier": 9, "ans": "Machu Picchu", "type": "WorldHeritageSite",
     "en": "____ is a 15th-century Inca citadel located in the Eastern Cordillera of southern Peru on a 2,430-meter mountain ridge, often referred to as the 'Lost City of the Incas' and brought to international attention by Hiram Bingham in 1911.",
     "ja": "ペルー南部の尾根に位置し、ハイラム・ビンガムが1911年に紹介した15世紀インカの城塞都市は？",
     "dist": ["Chichen Itza", "Teotihuacan", "Nazca Lines"]},
    {"tier": 10, "ans": "Mitochondrion", "type": "Organelle",
     "en": "A ____ is an organelle found in the cells of most eukaryotes, such as animals, plants and fungi. It has a double membrane structure and uses aerobic respiration to generate adenosine triphosphate (ATP), popularly nicknamed the 'powerhouse of the cell'.",
     "ja": "好気呼吸によりATPを産生し『細胞の発電所』と呼ばれる細胞小器官は？",
     "dist": ["Ribosome", "Golgi apparatus", "Endoplasmic reticulum"]},
    {"tier": 11, "ans": "Cherenkov radiation", "type": "PhysicsPhenomenon",
     "en": "____ is electromagnetic radiation emitted when a charged particle (such as an electron) passes through a dielectric medium at a speed greater than the phase velocity of light in that medium, producing the characteristic blue glow of underwater nuclear reactors.",
     "ja": "荷電粒子が誘電体中をその媒質中の光の位相速度より速く通過する際に放出される電磁波は？",
     "dist": ["Bremsstrahlung", "Synchrotron radiation", "Compton scattering"]},
    {"tier": 12, "ans": "Peace of Westphalia", "type": "Treaty",
     "en": "The ____ is the collective name for two peace treaties signed in October 1648 in the Westphalian cities of Osnabrück and Münster, ending the Thirty Years' War and Eighty Years' War.",
     "ja": "1648年に締結され三十年戦争と八十年戦争を終結させた講和条約は？",
     "dist": ["Peace of Utrecht", "Treaty of Tordesillas", "Congress of Vienna"]},
    {"tier": 13, "ans": "Antikythera mechanism", "type": "Artifact",
     "en": "The ____ is an Ancient Greek hand-powered orrery, described as the oldest known example of an analogue computer, used to predict astronomical positions, eclipses, and the four-year cycle of athletic games such as the ancient Olympic Games.",
     "ja": "世界最古のアナログ計算機とされる古代ギリシアの天体運行予測歯車装置は？",
     "dist": ["Astrolabe", "Phaistos Disc", "Voynich manuscript"]},
    {"tier": 14, "ans": "Emmy Noether", "type": "Scientist",
     "en": "____ was a German mathematician who made many important contributions to abstract algebra and theoretical physics. She proved a landmark theorem showing that every differentiable symmetry of the action of a physical system has a corresponding conservation law.",
     "ja": "系の連続対称性と保存則の対応を示す定理を証明したドイツの数学者は？",
     "dist": ["Sofia Kovalevskaya", "Sophie Germain", "Lise Meitner"]},
    {"tier": 15, "ans": "Gödel's incompleteness theorems", "type": "Theorem",
     "en": "____ are two theorems of mathematical logic published in 1931 that demonstrate the inherent limitations of every formal axiomatic system capable of modelling basic arithmetic, proving that such a consistent system cannot prove all truths about arithmetic nor demonstrate its own consistency.",
     "ja": "1931年に発表された、自然数論を含む無矛盾な公理系の限界を示した数理論理学の定理は？",
     "dist": ["Church–Turing thesis", "Banach–Tarski paradox", "Zermelo–Fraenkel set theory"]},
]

# Offline mini lead-extract dictionary so offline selftest & choice scoring have real enwiki intros
OFFLINE_WIKI_INTROS = {
    "Photosynthesis": "Photosynthesis is a system of biological processes by which photosynthetic organisms, such as most plants, algae, and cyanobacteria, convert light energy, typically from sunlight, into the chemical energy necessary to fuel their metabolism.",
    "Cellular respiration": "Cellular respiration is the process by which biological fuels are oxidized in the presence of an inorganic electron acceptor, such as oxygen, to drive the bulk production of adenosine triphosphate (ATP).",
    "Fermentation": "Fermentation is a metabolic process that produces chemical changes in organic substrates through the action of enzymes in the absence of oxygen.",
    "Osmosis": "Osmosis is the spontaneous net movement or diffusion of solvent molecules through a selectively permeable membrane from a region of high water potential to a region of low water potential.",
    "Jupiter": "Jupiter is the fifth planet from the Sun and the largest in the Solar System. It is a gas giant with a mass more than two and a half times that of all the other planets in the Solar System combined.",
    "Saturn": "Saturn is the sixth planet from the Sun and the second-largest in the Solar System, after Jupiter, famous for its prominent ring system.",
    "Neptune": "Neptune is the eighth and farthest known planet from the Sun in the Solar System.",
    "Venus": "Venus is the second planet from the Sun and has the densest atmosphere of the four terrestrial planets.",
    "Gödel's incompleteness theorems": "Gödel's incompleteness theorems are two theorems of mathematical logic published by Kurt Gödel in 1931 that demonstrate the inherent limitations of every formal axiomatic system capable of modelling basic arithmetic, proving that such a consistent system cannot prove all truths about arithmetic nor demonstrate its own consistency.",
    "Church–Turing thesis": "In computability theory, the Church–Turing thesis is a hypothesis about the nature of computable functions by recursion or Turing machines.",
    "Banach–Tarski paradox": "The Banach–Tarski paradox is a theorem in set-theoretic geometry stating that a solid ball in 3-dimensional space can be decomposed into finitely many disjoint subsets and reassembled into two identical copies.",
    "Zermelo–Fraenkel set theory": "Zermelo–Fraenkel set theory is an axiomatic system proposed in the early twentieth century in order to formulate a theory of sets free of paradoxes such as Russell's paradox.",
}


# ==============================================================================
# MinimalStackingNN (Exact Architecture from FQB_NN_for_Linux_new.py)
# ==============================================================================
class MinimalStackingNN:
    def __init__(self, weight_file: str = "nn_weights.txt"):
        self.loaded_from_file = False
        if weight_file and os.path.exists(weight_file):
            with open(weight_file, "r", encoding="utf-8") as f:
                lines = [ln.strip() for ln in f.read().strip().splitlines() if ln.strip()]
            self.W1 = np.zeros((5, 16))
            for i in range(5):
                self.W1[i] = list(map(float, lines[i].split()))
            self.b1 = np.array(list(map(float, lines[5].split())))
            self.W2 = np.array(list(map(float, lines[6].split())))
            self.b2 = float(lines[7])
            self.loaded_from_file = True
        else:
            # Calibrated fallback weights over [n_bow, n_jac, n_ord, n_bm25, n_cross]
            self.W1 = np.zeros((5, 16))
            base_w = [1.45, 0.75, 0.65, 1.15, 2.20]
            for i in range(5):
                self.W1[i, i] = base_w[i]
                self.W1[i, 5] = base_w[i] * 0.5
            self.b1 = np.zeros(16)
            self.W2 = np.zeros(16)
            for j in range(5):
                self.W2[j] = 1.0
            self.W2[5] = 0.35
            self.b2 = -2.45

    def predict(self, features) -> float:
        x = np.array(features, dtype=float)
        hidden = np.maximum(0.0, np.dot(x, self.W1) + self.b1)
        y = float(np.dot(hidden, self.W2) + self.b2)
        y = max(-30.0, min(30.0, y))
        return float(1.0 / (1.0 + math.exp(-y)))


# ==============================================================================
# Core Utility Math & NLP Functions (Preserved from FQB_NN_for_Linux_new.py)
# ==============================================================================
def wilson_lower(k: float, n: float, z: float = 1.0) -> float:
    if n <= 0:
        return 0.0
    p = k / n
    denom = 1.0 + (z * z) / n
    center = p + (z * z) / (2.0 * n)
    margin = z * math.sqrt(max(0.0, (p * (1.0 - p)) / n + (z * z) / (4.0 * n * n)))
    return (center - margin) / denom


def is_english_word(text: str) -> int:
    return 1 if re.fullmatch(r"[a-zA-Z]+", text) else 0


def is_ja(s: str) -> bool:
    return bool(re.search(r"[ぁ-んァ-ン一-龥]", s))


def is_sp(ch: str) -> int:
    return 1 if ch in '.,?"\'[]():;/!#&$%-{}“’”><+*|@=^`\\' else 0


def apply_rrf(rankings_lists, weights=None, k: int = 60):
    rrf_scores = {}
    if weights is None:
        weights = [1.0] * len(rankings_lists)
    for rank_list, weight in zip(rankings_lists, weights):
        for i, (word, _score) in enumerate(rank_list):
            rank = i + 1
            rrf_scores[word] = rrf_scores.get(word, 0.0) + weight * (1.0 / (k + rank))
    return sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)


def minmax(lst):
    if not lst:
        return []
    mi, ma = min(lst), max(lst)
    if abs(ma - mi) < 1e-12:
        return [0.0] * len(lst)
    return [(v - mi) / (ma - mi) for v in lst]


def humanize_enwiki_title(raw_title: str) -> str:
    """Converts concatenated metadata2.txt title like 'AlbertEinstein' -> 'Albert Einstein'."""
    if " " in raw_title or len(raw_title) <= 3 or raw_title.isupper():
        return raw_title.replace("_", " ")
    s = raw_title.replace("_", " ")
    s = re.sub(r"(?<!^)(?=[A-Z][a-z])", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


# ==============================================================================
# English Wikipedia API Fetcher (Strictly en.wikipedia.org ONLY)
# ==============================================================================
@lru_cache(maxsize=10000)
def fetch_enwiki_article(url_or_title: str):
    """Returns (canonical_title, extract_text) strictly from en.wikipedia.org, or (None, None)."""
    if not url_or_title:
        return None, None

    if url_or_title in OFFLINE_WIKI_INTROS:
        return url_or_title, OFFLINE_WIKI_INTROS[url_or_title]

    if "wikipedia.org" in url_or_title:
        title = url_or_title.rsplit("/", 1)[-1]
    else:
        title = url_or_title

    endpoint = "https://en.wikipedia.org/w/api.php"
    headers = {"User-Agent": "FastQuizBot-Millionaire/3.0 (enwiki-edition)"}

    def _query_title(target_title: str):
        params = {
            "action": "query",
            "format": "json",
            "prop": "extracts",
            "exintro": "1",
            "explaintext": "1",
            "titles": target_title,
            "redirects": "1",
        }
        try:
            if requests is not None:
                resp = requests.get(endpoint, params=params, headers=headers, timeout=4.5)
                if resp.status_code != 200:
                    return None, None
                data = resp.json()
            else:
                qs = urllib.parse.urlencode(params)
                req = urllib.request.Request(f"{endpoint}?{qs}", headers=headers)
                with urllib.request.urlopen(req, timeout=4.5) as r:
                    data = json.loads(r.read().decode("utf-8"))

            pages = data.get("query", {}).get("pages", {})
            if "-1" in pages:
                return None, None
            for _pid, page in pages.items():
                extract = (page.get("extract") or "").strip()
                canon = (page.get("title") or target_title).strip()
                if not extract:
                    continue
                low = extract[:320].lower()
                if (
                    "may refer to:" in low
                    or "may also refer to:" in low
                    or "refer to several things" in low
                    or canon.lower().startswith("list of ")
                    or canon.lower().startswith("index of ")
                ):
                    return None, None
                return canon, extract
        except Exception:
            return None, None
        return None, None

    # 1. Exact title
    canon, text = _query_title(title)
    if text:
        return canon, text

    # 2. CamelCase split ("ElonMusk" -> "Elon Musk")
    split_title = re.sub(r"(?<!^)(?=[A-Z])", " ", title)
    split_title = re.sub(r"(of|the|vs|and|in)", r" \1 ", split_title, flags=re.IGNORECASE)
    split_title = re.sub(r"\s+", " ", split_title).strip()
    if split_title != title:
        canon, text = _query_title(split_title)
        if text:
            return canon, text

    # 3. English Wikipedia internal search API (still strictly en.wikipedia.org!)
    try:
        search_params = {
            "action": "query",
            "format": "json",
            "list": "search",
            "srsearch": split_title or title,
            "srlimit": "1",
        }
        if requests is not None:
            sresp = requests.get(endpoint, params=search_params, headers=headers, timeout=3.5)
            sresults = sresp.json().get("query", {}).get("search", [])
        else:
            qs = urllib.parse.urlencode(search_params)
            req = urllib.request.Request(f"{endpoint}?{qs}", headers=headers)
            with urllib.request.urlopen(req, timeout=3.5) as r:
                sresults = json.loads(r.read().decode("utf-8")).get("query", {}).get("search", [])
        if sresults:
            return _query_title(sresults[0]["title"])
    except Exception:
        pass

    return None, None


def get_wikipedia_intro(url_or_title: str):
    _canon, text = fetch_enwiki_article(url_or_title)
    return text


# ==============================================================================
# FastQuizBot Engine Class (Encapsulating Full CSR + C++ + 5-Brain + NN Logic)
# ==============================================================================
class FastQuizBotEngine:
    def __init__(self, data_dir: str = ".", load_cross_encoder: bool = True):
        self.data_dir = os.path.abspath(data_dir)
        self.lock = threading.Lock()

        self.meta = []
        self.train = {}
        self.train_num = {}
        self.NoAns = {}
        self.delta_weights = {}
        self.dbpedia_types_dict = {}
        self.type_to_titles = defaultdict(list)
        self.counter = 1

        self._f_off = None
        self._f_ind = None
        self._f_w = None
        self._mm_off = None
        self._mm_ind = None
        self._mm_w = None
        self.offsets = array("I")
        self.indices = array("I")
        self.w_data = array("H")
        self.offsets_ptr = None
        self.indices_ptr = None
        self.w_data_ptr = None

        self.cpp_lib = None
        self.cpp_loaded = False
        self.full_corpus_loaded = False
        self.cross_model = None
        self.nn = None

        self._load_all(load_cross_encoder=load_cross_encoder)

    def _p(self, filename: str) -> str:
        return os.path.join(self.data_dir, filename)

    def _load_all(self, load_cross_encoder: bool = True):
        # 1. Optional C++ shared library (score_calc.so / score_calc.dll)
        try:
            lib_ext = ".dll" if platform.system() == "Windows" else ".so"
            lib_path = self._p(f"score_calc{lib_ext}")
            if os.path.exists(lib_path):
                lib = ctypes.CDLL(lib_path)
                lib.init_deltas.argtypes = [
                    ctypes.c_int32,
                    ctypes.POINTER(ctypes.c_uint64),
                    ctypes.POINTER(ctypes.c_int32),
                ]
                lib.init_deltas.restype = None
                lib.run_quiz_loop.argtypes = [
                    ctypes.c_int32,
                    ctypes.POINTER(ctypes.c_int32),
                    ctypes.POINTER(ctypes.c_char_p),
                    ctypes.POINTER(ctypes.c_char_p),
                    ctypes.POINTER(ctypes.c_double),
                    ctypes.POINTER(ctypes.c_double),
                    ctypes.POINTER(ctypes.c_int32),
                    ctypes.POINTER(ctypes.c_int32),
                    ctypes.c_int32,
                    ctypes.POINTER(ctypes.c_int32),
                    ctypes.POINTER(ctypes.c_char_p),
                    ctypes.POINTER(ctypes.c_int32),
                    ctypes.POINTER(ctypes.c_uint32),
                    ctypes.POINTER(ctypes.c_uint32),
                    ctypes.POINTER(ctypes.c_uint16),
                    ctypes.c_int32,
                    ctypes.c_int32,
                    ctypes.c_int32,
                    ctypes.POINTER(ctypes.c_double),
                    ctypes.POINTER(ctypes.c_int32),
                    ctypes.POINTER(ctypes.c_int32),
                ]
                lib.run_quiz_loop.restype = None
                self.cpp_lib = lib
                self.cpp_loaded = True
                print(f"[FastQuizBot] Loaded C++ accelerator: {lib_path}")
        except Exception as e:
            print(f"[FastQuizBot] C++ accelerator not loaded (using Python CSR loop): {e}")

        # 2. Load StackingNN
        nn_path = self._p("nn_weights.txt")
        self.nn = MinimalStackingNN(nn_path if os.path.exists(nn_path) else "")

        # 3. Check if full FastQuizbot corpus files exist in data_dir
        required = ["metadata2.txt", "offsets.bin", "indices.bin", "w_data.bin", "train2.txt", "train_num2.txt", "NoAns2.txt"]
        if all(os.path.exists(self._p(fn)) for fn in required):
            try:
                with open(self._p("metadata2.txt"), "r", encoding="utf-8", errors="replace") as f:
                    self.meta = f.read().split()

                self._f_off = open(self._p("offsets.bin"), "rb")
                self._mm_off = mmap.mmap(self._f_off.fileno(), 0, access=mmap.ACCESS_COPY)
                self.offsets = memoryview(self._mm_off).cast("I")

                self._f_ind = open(self._p("indices.bin"), "rb")
                self._mm_ind = mmap.mmap(self._f_ind.fileno(), 0, access=mmap.ACCESS_COPY)
                self.indices = memoryview(self._mm_ind).cast("I")

                self._f_w = open(self._p("w_data.bin"), "rb")
                self._mm_w = mmap.mmap(self._f_w.fileno(), 0, access=mmap.ACCESS_COPY)
                self.w_data = memoryview(self._mm_w).cast("H")

                if self.cpp_loaded:
                    IntArrayOff = ctypes.c_uint32 * (len(self._mm_off) // 4)
                    self.offsets_ptr = ctypes.cast(IntArrayOff.from_buffer(self._mm_off), ctypes.POINTER(ctypes.c_uint32))
                    IntArrayInd = ctypes.c_uint32 * (len(self._mm_ind) // 4)
                    self.indices_ptr = ctypes.cast(IntArrayInd.from_buffer(self._mm_ind), ctypes.POINTER(ctypes.c_uint32))
                    ShortArrayW = ctypes.c_uint16 * (len(self._mm_w) // 2)
                    self.w_data_ptr = ctypes.cast(ShortArrayW.from_buffer(self._mm_w), ctypes.POINTER(ctypes.c_uint16))

                with open(self._p("train2.txt"), "r", encoding="utf-8", errors="replace") as f:
                    for line in f:
                        parts = line.rstrip("\n").rsplit("@", 1)
                        if len(parts) == 2:
                            self.train[sys.intern(parts[0])] = int(parts[1])

                with open(self._p("train_num2.txt"), "r", encoding="utf-8", errors="replace") as f:
                    for line in f:
                        parts = line.rstrip("\n").split("@", 1)
                        if len(parts) == 2:
                            self.train_num[int(parts[0])] = sys.intern(parts[1])

                if 54233 in self.train_num or len(self.train_num) > 54233:
                    self.train_num[54233] = "@"

                with open(self._p("NoAns2.txt"), "r", encoding="utf-8", errors="replace") as f:
                    for line in f:
                        parts = line.rstrip("\n").rsplit("@", 1)
                        if len(parts) == 2:
                            try:
                                self.NoAns[sys.intern(parts[0])] = int(parts[1])
                            except ValueError:
                                continue

                c_path = self._p("counter2.txt")
                if os.path.exists(c_path):
                    with open(c_path, "r", encoding="utf-8") as f:
                        self.counter = int(f.read().strip() or len(self.train) + 1)
                else:
                    self.counter = len(self.train) + 1

                diff_path = self._p("datakun3_diff.txt")
                if os.path.exists(diff_path):
                    with open(diff_path, "r", encoding="utf-8") as f:
                        for line in f:
                            parts = line.strip().split(",")
                            if len(parts) == 3:
                                pid, cid = int(parts[0]), int(parts[1])
                                wv = int(parts[2].replace("+", ""))
                                self.delta_weights[(pid, cid)] = self.delta_weights.get((pid, cid), 0) + wv

                dbp_path = self._p("dbpedia_types.txt")
                if os.path.exists(dbp_path):
                    with open(dbp_path, "r", encoding="utf-8", errors="replace") as f:
                        for line in f:
                            parts = line.strip().split("@", 1)
                            if len(parts) == 2:
                                self.dbpedia_types_dict[parts[0]] = parts[1]

                # Index meta titles by DBpedia entity type for Millionaire distractor generation
                for m_title in self.meta:
                    ckey = re.sub(r"[^a-zA-Z0-9]", "", m_title).lower()
                    etype = self.dbpedia_types_dict.get(ckey)
                    if etype:
                        self.type_to_titles[etype].append(m_title)

                self.full_corpus_loaded = True
                print(
                    f"[FastQuizBot] Full enwiki CSR corpus loaded! "
                    f"Docs={len(self.meta)}, Words={self.counter}, Edges={len(self.indices)}, "
                    f"Diffs={len(self.delta_weights)}, DBpediaTypes={len(self.dbpedia_types_dict)}"
                )
            except Exception as e:
                print(f"[FastQuizBot] Corpus load error (switching to Lite mode): {e}")

        # 4. Load CrossEncoder ('cross-encoder/ms-marco-MiniLM-L-6-v2') if available
        if load_cross_encoder and CrossEncoder is not None:
            try:
                self.cross_model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
                print("[FastQuizBot] Loaded CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2').")
            except Exception as e:
                print(f"[FastQuizBot] CrossEncoder unavailable (offline/no model cache): {e}")

    # --------------------------------------------------------------------------
    # Core Graph Lookup & Preprocessing
    # --------------------------------------------------------------------------
    def filter_quiz_text(self, quiz_text: str) -> str:
        clean_text = re.sub(r"[^a-zA-Z0-9\s]", " ", quiz_text)
        filtered = []
        for w in clean_text.split():
            wl = w.lower()
            if wl in STOP_WORDS or wl == "oconahua":
                continue
            if wl not in ("water", "1"):
                if self.NoAns.get(w, 0) > TABOO or self.NoAns.get(wl, 0) > TABOO:
                    continue
            filtered.append(w)
        return " ".join(filtered)

    def preprocess_text(self, text: str) -> list:
        text = re.sub(r"[^a-z0-9\s]", " ", text.lower())
        out = []
        for w in text.split():
            if w in ("water", "1"):
                out.append(w)
                continue
            if w == "oconahua" or self.NoAns.get(w, 0) > TABOO:
                continue
            out.append(w)
        return out

    def calculate_jaccard(self, s: str, t: str) -> float:
        ws = set(self.preprocess_text(s))
        wt = set(self.preprocess_text(t))
        if not ws or not wt:
            return 0.0
        return len(ws & wt) / float(len(ws | wt))

    def calculate_order_score(self, s: str, t: str) -> float:
        t1 = self.preprocess_text(s)
        t2 = self.preprocess_text(t)
        if not t1 or not t2:
            return 0.0
        return difflib.SequenceMatcher(None, t1, t2).ratio()

    def get_train_id_robust(self, word: str) -> int:
        if not word:
            return -1
        if word in self.train:
            return self.train[word]
        if word.capitalize() in self.train:
            return self.train[word.capitalize()]
        if word.lower() in self.train:
            return self.train[word.lower()]
        no_bracket = re.sub(r"\(.*?\)", "", word).strip()
        if no_bracket and no_bracket in self.train:
            return self.train[no_bracket]
        clean = re.sub(r"[^A-Za-z0-9]", "", word)
        if clean:
            if clean in self.train:
                return self.train[clean]
            if clean.capitalize() in self.train:
                return self.train[clean.capitalize()]
            if clean.lower() in self.train:
                return self.train[clean.lower()]
        return -1

    def get_weight_fast(self, parent_word: str, child_word: str, raw: bool = False) -> float:
        if not self.full_corpus_loaded:
            return 0.0
        p_id = self.train.get(parent_word)
        if p_id is None:
            rid = self.get_train_id_robust(parent_word)
            p_id = rid if rid != -1 else None
        c_id = self.train.get(child_word)
        if c_id is None:
            rid = self.get_train_id_robust(child_word)
            c_id = rid if rid != -1 else None
        if p_id is None or c_id is None:
            return 0.0

        raw_weight = 0
        if p_id + 1 < len(self.offsets):
            start_idx = self.offsets[p_id]
            end_idx = self.offsets[p_id + 1]
            idx = bisect_left(self.indices, c_id, lo=start_idx, hi=end_idx)
            if idx < end_idx and self.indices[idx] == c_id:
                raw_weight = int(self.w_data[idx])

        raw_weight += self.delta_weights.get((p_id, c_id), 0)
        if raw_weight <= 0:
            return 0.0
        if raw:
            return float(raw_weight)

        freq = max(1.0, float(self.NoAns.get(str(child_word), 1)))
        need = max(1.0, math.log10(float(TABOO) / freq) + 1.0)
        return float(raw_weight) * need

    def collect_children_from_sentence(self, s: str, depth: int = 1) -> list:
        if not self.full_corpus_loaded or depth < 1:
            return []

        def is_valid_word(w: str) -> bool:
            wl = w.lower()
            if wl in STOP_WORDS or wl == "oconahua":
                return False
            if wl not in ("water", "1"):
                if w not in self.NoAns or self.NoAns[w] > TABOO:
                    return False
            return True

        current_counts = Counter()
        cumulative_counts = Counter()
        for word in re.sub(r"[^a-zA-Z0-9\s]", " ", s).split():
            if is_valid_word(word) and word in self.train:
                current_counts[self.train[word]] += 1

        for _ in range(depth):
            next_counts = Counter()
            for p_id, count in current_counts.items():
                if p_id + 1 >= len(self.offsets):
                    continue
                for c_id in self.indices[self.offsets[p_id] : self.offsets[p_id + 1]]:
                    next_counts[c_id] += count
            filtered_next = Counter()
            for c_id, count in next_counts.items():
                w_str = self.train_num.get(c_id)
                if w_str and is_valid_word(w_str):
                    filtered_next[c_id] = count
            current_counts = filtered_next
            for c_id, count in current_counts.items():
                cumulative_counts[c_id] += count

        result_list = []
        for c_id, count in cumulative_counts.items():
            result_list.extend([self.train_num[c_id]] * min(count, 50))
        return result_list

    def _score_candidates_csr(self, cand_words: list, uniq_map: dict, quiz2: list, hint: str, maxhit: int, is_select_mode: bool) -> dict:
        """Scores candidate words using C++ score_calc if loaded, or exact pure-Python CSR fallback."""
        dic2 = {}
        if not self.full_corpus_loaded or not cand_words or not quiz2:
            return dic2

        cand_list, cand_ids_list, syn_strs_list = [], [], []
        uniq_vals_list, wq_hints_list, ngram_flags_list, new_word_flags_list = [], [], [], []
        quizs = [w.lower() for w in quiz2]
        ngram = {}
        for k1 in range(len(quiz2)):
            if k1 + 2 < len(quiz2):
                ngram[(quiz2[k1] + quiz2[k1 + 1] + quiz2[k1 + 2]).lower()] = 1
            if k1 + 1 < len(quiz2):
                ngram[(quiz2[k1] + quiz2[k1 + 1]).lower()] = 1

        for cw in cand_words:
            cid = self.get_train_id_robust(cw)
            if cid == -1 or cid not in self.train_num:
                continue
            target = str(self.train_num[cid])
            cand_list.append(target)
            cand_ids_list.append(cid)
            wq_hints_list.append(float(self.get_weight_fast(target, hint)))
            uniq_vals_list.append(float(uniq_map.get(cid, 1.0)))
            ngram_flags_list.append(1 if target.lower() in ngram else 0)
            clean_t = re.sub(r"\(.*?\)", "", target).strip().lower()
            new_word_flags_list.append(1 if (clean_t and clean_t in quizs) else 0)
            syn_strs_list.append("")

        cand_size = len(cand_list)
        quiz_size = len(quiz2)
        if cand_size == 0:
            return dic2

        if self.cpp_loaded and self.offsets_ptr is not None:
            if self.delta_weights:
                d_keys = [(p << 32) | c for (p, c) in self.delta_weights.keys()]
                d_vals = list(self.delta_weights.values())
                self.cpp_lib.init_deltas(
                    len(d_keys),
                    (ctypes.c_uint64 * len(d_keys))(*d_keys),
                    (ctypes.c_int32 * len(d_vals))(*d_vals),
                )
            c_cand_ids = (ctypes.c_int32 * cand_size)(*cand_ids_list)
            c_cand_strs = (ctypes.c_char_p * cand_size)(*[s.encode("utf-8") for s in cand_list])
            c_syn_strs = (ctypes.c_char_p * cand_size)(*[b"" for _ in cand_list])
            c_uniq = (ctypes.c_double * cand_size)(*uniq_vals_list)
            c_wq_hints = (ctypes.c_double * cand_size)(*wq_hints_list)
            c_ngram = (ctypes.c_int32 * cand_size)(*ngram_flags_list)
            c_new = (ctypes.c_int32 * cand_size)(*new_word_flags_list)

            c_quiz_strs = (ctypes.c_char_p * quiz_size)(*[str(x).encode("utf-8") for x in quiz2])
            c_quiz_ids = (ctypes.c_int32 * quiz_size)(*[self.train.get(str(x), -1) for x in quiz2])
            c_quiz_noans = (ctypes.c_int32 * quiz_size)(*[self.NoAns.get(str(x), -1) for x in quiz2])

            out_scores = (ctypes.c_double * cand_size)()
            out_include = (ctypes.c_int32 * cand_size)()
            out_go_syn = (ctypes.c_int32 * cand_size)()

            self.cpp_lib.run_quiz_loop(
                cand_size, c_cand_ids, c_cand_strs, c_syn_strs, c_uniq, c_wq_hints, c_ngram, c_new,
                quiz_size, c_quiz_ids, c_quiz_strs, c_quiz_noans,
                self.offsets_ptr, self.indices_ptr, self.w_data_ptr,
                TABOO, maxhit, 1 if is_select_mode else 0,
                out_scores, out_include, out_go_syn,
            )
            for i in range(cand_size):
                dic2[cand_list[i]] = round(float(out_scores[i]), 4)
            return dic2

        # Exact Pure-Python CSR Scoring Fallback (mirrors FQB_NN_for_Linux_new.py lines 1903-1945)
        for i in range(cand_size):
            target = cand_list[i]
            cid = cand_ids_list[i]
            ht = float(uniq_vals_list[i])
            if wq_hints_list[i] != 0:
                ht *= float(pow(2, max(0, maxhit - 1)))
            ctt = -1
            for xyy in quiz2:
                s_xyy = str(xyy)
                if s_xyy in self.NoAns:
                    if self.NoAns[s_xyy] > TABOO and s_xyy.lower() not in ("water", "1"):
                        continue
                else:
                    continue
                ctt += 1
                wqi = self.get_weight_fast(target, s_xyy)
                if wqi == 0:
                    ht /= 1.2
                else:
                    wt = 3.0 if ctt < 5 else 1.0
                    ht *= wt * wqi
                    if is_english_word(s_xyy) == 1 and s_xyy.capitalize() == s_xyy:
                        ht *= 3.0
            dic2[target] = round(ht, 4)
        return dic2

    # --------------------------------------------------------------------------
    # Millionaire 4-Choice + Open-Vocab Evaluation & Full Telemetry Producer
    # --------------------------------------------------------------------------
    def evaluate_millionaire_question(self, quiz_text: str, choices: list) -> dict:
        """Evaluates 4 Millionaire choices [A, B, C, D] + Open-Vocabulary Recall and returns rich telemetry."""
        # Clean masking token "____" before feeding into FastQuizBot
        clean_input = quiz_text.replace("____", " ")
        quiz3 = "".join((" " + ch + " ") if is_sp(ch) else ch for ch in clean_input)
        cut_en = self.filter_quiz_text(quiz3)
        quiz2 = cut_en.split()

        # Hint word detection (exact logic from FQB_NN_for_Linux_new.py)
        hint = quiz2[0] if quiz2 else "-"
        maxhit = 1
        for w in quiz2:
            if len(w) > 1:
                hits = sum(1 for x in quiz2 if w in x and (self.NoAns.get(w, 0) <= TABOO or w.lower() in ("water", "1")))
                if hits > maxhit:
                    maxhit = hits
                    hint = w

        # Denominator divd for Wilson Lower Bound
        divd = 0.0
        for w in quiz2:
            if w in self.NoAns:
                if self.NoAns[w] <= TABOO or w.lower() in ("water", "1"):
                    divd += 1.0
            elif w not in self.train:
                divd += 1.0
        if divd < 1.0:
            divd = max(1.0, float(len(quiz2)))

        # 1) Open-Vocabulary Free Recall Top-5 (if full CSR corpus is loaded)
        open_recall_top5 = []
        edge_hits_preview = []
        if self.full_corpus_loaded and quiz2:
            rtt = self.collect_children_from_sentence(cut_en, depth=1)
            uniq_open = Counter()
            for w in rtt:
                if w in self.train and (self.NoAns.get(w, 0) <= TABOO or w.lower() in ("water", "1")):
                    uniq_open[self.train[w]] += 2.0
            top_open_ids = [cid for cid, _ in uniq_open.most_common(60)]
            open_words = [self.train_num[cid] for cid in top_open_ids if cid in self.train_num]
            open_dic2 = self._score_candidates_csr(open_words, uniq_open, quiz2, hint, maxhit, is_select_mode=False)
            open_hybrid = []
            for w, raw_s in open_dic2.items():
                tk = sum(1.0 for qw in quiz2 if self.get_weight_fast(w, qw) > 0)
                wl = wilson_lower(tk, divd, z=1.0)
                open_hybrid.append((w, math.log2(max(1.0, raw_s)) * wl))
            open_hybrid.sort(key=lambda x: x[1], reverse=True)
            open_recall_top5 = [humanize_enwiki_title(w) for w, _ in open_hybrid[:5]]

        # 2) Fetch enwiki lead texts for the 4 choices [A, B, C, D]
        choice_texts = []
        for opt in choices:
            intro = get_wikipedia_intro(opt)
            choice_texts.append(intro if intro else opt)

        # 3) Compute all 5 Brains across [A, B, C, D]:
        #    (Brain 1) CSR BoW + Wilson Hybrid (with multi-word token fallback & lexical TF overlap fallback)
        bow_raw_list = []
        choice_wilson_list = []
        csr_choice_dic = self._score_candidates_csr(choices, {}, quiz2, hint, maxhit, is_select_mode=True)

        for idx, opt in enumerate(choices):
            tid = self.get_train_id_robust(opt)
            tword = self.train_num.get(tid, "") if tid != -1 else ""
            if self.full_corpus_loaded:
                raw_s = csr_choice_dic.get(tword, 0.0)
                tk = 0.0
                for qw in quiz2:
                    w_edge = self.get_weight_fast(tword or opt, qw)
                    if w_edge == 0 and " " in opt:
                        # Component token fallback for multi-word choices
                        for part in re.sub(r"[^a-zA-Z0-9\s]", " ", opt).split():
                            if len(part) > 2:
                                w_edge = max(w_edge, self.get_weight_fast(part, qw))
                    if w_edge > 0:
                        tk += 1.0
                        if len(edge_hits_preview) < 5:
                            edge_hits_preview.append(f"{qw}(w={w_edge:.0f})")
                wl = wilson_lower(tk, divd, z=1.0)
                h_score = math.log2(max(1.0001, raw_s)) * max(0.02, wl) if raw_s > 0 else wl
                bow_raw_list.append(float(h_score))
                choice_wilson_list.append(float(wl))
            else:
                # Lite fallback when binary CSR files are absent: IDF-weighted lexical hit count against enwiki intro
                intro_tokens = Counter(self.preprocess_text(choice_texts[idx]))
                q_tokens = self.preprocess_text(cut_en)
                hits = sum(1.0 for qt in q_tokens if intro_tokens.get(qt, 0) > 0)
                tf_sum = sum(math.log1p(intro_tokens.get(qt, 0)) for qt in q_tokens)
                wl = wilson_lower(hits, max(1.0, len(q_tokens)), z=1.0)
                bow_raw_list.append(float(tf_sum * max(0.05, wl)))
                choice_wilson_list.append(float(wl))
                for qt in q_tokens:
                    if intro_tokens.get(qt, 0) > 0 and len(edge_hits_preview) < 4:
                        edge_hits_preview.append(f"{qt}(tf={intro_tokens[qt]})")

        #    (Brain 2 & 3) Jaccard & SequenceMatcher Word Order
        jac_list = [self.calculate_jaccard(cut_en, txt) for txt in choice_texts]
        ord_list = [self.calculate_order_score(cut_en, txt) for txt in choice_texts]

        #    (Brain 4) BM25Okapi
        tokenized_corpus = [self.preprocess_text(doc) or [choices[i].lower()] for i, doc in enumerate(choice_texts)]
        tokenized_query = self.preprocess_text(cut_en)
        if BM25Okapi is not None and tokenized_query:
            try:
                bm25 = BM25Okapi(tokenized_corpus)
                bm25_list = [float(x) for x in bm25.get_scores(tokenized_query)]
            except Exception:
                bm25_list = list(jac_list)
        else:
            # Built-in exact Okapi BM25 implementation when rank_bm25 is not installed
            k1_b, b_b = 1.5, 0.75
            N_docs = len(tokenized_corpus)
            avgdl = sum(len(d) for d in tokenized_corpus) / max(1.0, float(N_docs))
            bm25_list = []
            for doc in tokenized_corpus:
                dl = len(doc)
                tf_c = Counter(doc)
                sc = 0.0
                for qt in tokenized_query:
                    df = sum(1 for d in tokenized_corpus if qt in d)
                    if df == 0:
                        continue
                    idf = math.log(1.0 + (N_docs - df + 0.5) / (df + 0.5))
                    tf = tf_c.get(qt, 0)
                    sc += idf * (tf * (k1_b + 1.0)) / (tf + k1_b * (1.0 - b_b + b_b * dl / max(1.0, avgdl)))
                bm25_list.append(sc)

        #    (Brain 5) CrossEncoder ('cross-encoder/ms-marco-MiniLM-L-6-v2')
        if self.cross_model is not None:
            pairs = [[cut_en, (choice_texts[i][:1000] if choice_texts[i] else choices[i])] for i in range(4)]
            cross_raw = self.cross_model.predict(pairs)
            cross_list = [float(x) for x in cross_raw]
        else:
            # Semantic ngram + char-trigram overlap fallback when CrossEncoder weights are offline
            cross_list = [
                0.55 * jac_list[i] + 0.45 * ord_list[i] + 0.15 * bow_raw_list[i]
                for i in range(4)
            ]

        # 4) RRF Fusion & MinimalStackingNN Prediction (Exact FQB_NN_for_Linux_new.py equations)
        maxconf = max(choice_wilson_list) if choice_wilson_list else 0.0
        if maxconf < 0.3:
            weights_to_use = [1.0, 1.0, 1.0, 1.0, 1.0]
            rrf_state = "Flat"
        else:
            weights_to_use = [10.0, 0.1, 0.1, 0.1, 0.1]
            rrf_state = "BoW"

        idx_labels = [str(i) for i in range(4)]
        g_rank   = sorted(zip(idx_labels, bow_raw_list), key=lambda x: x[1], reverse=True)
        jac_rank = sorted(zip(idx_labels, jac_list), key=lambda x: x[1], reverse=True)
        ord_rank = sorted(zip(idx_labels, ord_list), key=lambda x: x[1], reverse=True)
        bm_rank  = sorted(zip(idx_labels, bm25_list), key=lambda x: x[1], reverse=True)
        cr_rank  = sorted(zip(idx_labels, cross_list), key=lambda x: x[1], reverse=True)

        rrf_ranked = apply_rrf([g_rank, jac_rank, ord_rank, bm_rank, cr_rank], weights=weights_to_use, k=60)
        rrf_map = {int(k): float(v) for k, v in rrf_ranked}

        n_bow = minmax(bow_raw_list)
        n_jac = minmax(jac_list)
        n_ord = minmax(ord_list)
        n_bm25 = minmax(bm25_list)
        n_cross = minmax(cross_list)

        candidates_out = []
        for i in range(4):
            nn_prob = self.nn.predict([n_bow[i], n_jac[i], n_ord[i], n_bm25[i], n_cross[i]])
            candidates_out.append({
                "name": choices[i],
                "idx": i,
                "bow": round(bow_raw_list[i], 4),
                "jac": round(jac_list[i], 4),
                "ord": round(ord_list[i], 4),
                "bm25": round(bm25_list[i], 4),
                "cross": round(cross_list[i], 4),
                "n_bow": round(n_bow[i], 4),
                "n_jac": round(n_jac[i], 4),
                "n_ord": round(n_ord[i], 4),
                "n_bm25": round(n_bm25[i], 4),
                "n_cross": round(n_cross[i], 4),
                "nnProb": round(nn_prob, 4),
                "rrfScore": round(rrf_map.get(i, 0.0), 5),
            })

        sorted_nn = sorted(candidates_out, key=lambda c: (c["nnProb"], c["rrfScore"]), reverse=True)
        bot_pick_idx = sorted_nn[0]["idx"]
        top_nn_prob = sorted_nn[0]["nnProb"]

        # Wilson confidence sz (blending CSR Wilson bound with NN separation when OOV)
        raw_sz = choice_wilson_list[bot_pick_idx]
        sz = round(max(raw_sz, top_nn_prob * 0.72), 3)
        eval_grade = "F" if sz < 0.30 else ("C" if sz < 0.45 else ("A" if sz < 0.60 else "S"))
        decision_mode = f"StackingNN({rrf_state})" if top_nn_prob >= 0.5 else "Greedy"

        if not open_recall_top5:
            open_recall_top5 = [c["name"] for c in sorted_nn[:3]]

        recall_str = " › ".join(open_recall_top5[:4])
        if edge_hits_preview:
            recall_str += " | CSR: " + ", ".join(edge_hits_preview[:4])

        return {
            "botPickIdx": bot_pick_idx,
            "botPickWord": choices[bot_pick_idx],
            "decisionMode": decision_mode,
            "sz": sz,
            "evalGrade": eval_grade,
            "rrfMode": "Flat [1,1,1,1,1]" if rrf_state == "Flat" else "BoW [10,0.1..]",
            "step2Status": "Quiz • " + ("Step2 Search" if raw_sz < 0.05 and self.full_corpus_loaded else "1-Step Direct"),
            "hintWord": f"{hint} (hit={maxhit})",
            "cutEn": cut_en,
            "openRecall": recall_str,
            "candidates": candidates_out,
        }

    # --------------------------------------------------------------------------
    # Dynamic Reinforcement Learning (Exact update logic from FQB_NN_for_Linux_new.py)
    # --------------------------------------------------------------------------
    def reinforce_learning(self, quiz_text: str, truth_word: str) -> str:
        with self.lock:
            clean_text = re.sub(r"[^a-zA-Z0-9\s]", " ", quiz_text.replace("____", " "))
            words_to_learn = []
            for w in clean_text.split():
                wl = w.lower()
                if wl == "oconahua":
                    continue
                words_to_learn.append(w)
                if w != wl:
                    words_to_learn.append(wl)

            t_key = re.sub(r"\s+", "", truth_word) if (" " in truth_word and truth_word not in self.train) else truth_word
            words_to_learn.append(t_key)
            if t_key != t_key.lower():
                words_to_learn.append(t_key.lower())

            if not self.full_corpus_loaded:
                return f"Reinforced '{truth_word}' in session memory (Lite mode)."

            for w in set(words_to_learn):
                if w not in self.train:
                    self.train[w] = self.counter
                    self.train_num[self.counter] = w
                    self.NoAns[w] = 1
                    with open(self._p("train2.txt"), "a", encoding="utf-8") as f:
                        f.write(f"{w}@{self.counter}\n")
                    with open(self._p("train_num2.txt"), "a", encoding="utf-8") as f:
                        f.write(f"{self.counter}@{w}\n")
                    self.counter += 1
                    with open(self._p("counter2.txt"), "w", encoding="utf-8") as f:
                        f.write(f"{self.counter}\n")
                else:
                    self.NoAns[w] = self.NoAns.get(w, 0) + 1

            word_counts = Counter(words_to_learn)
            p_id = self.train[t_key]
            diff_lines = []
            for w, cnt in word_counts.items():
                c_id = self.train[w]
                if p_id == c_id:
                    continue
                w_add = 4 * cnt
                self.delta_weights[(p_id, c_id)] = self.delta_weights.get((p_id, c_id), 0) + w_add
                self.delta_weights[(c_id, p_id)] = self.delta_weights.get((c_id, p_id), 0) + w_add
                diff_lines.append(f"{p_id},{c_id},+{w_add}\n")
                diff_lines.append(f"{c_id},{p_id},+{w_add}\n")

            if diff_lines:
                with open(self._p("datakun3_diff.txt"), "a", encoding="utf-8") as f:
                    f.writelines(diff_lines)

            return f"Updated datakun3_diff.txt (+4*count) for '{truth_word}' ({len(diff_lines)//2} edges)."


# ==============================================================================
# Strictly `enwiki`-Only 15-Stage Millionaire Question Generator
# ==============================================================================
class EnwikiMillionaireGenerator:
    def __init__(self, engine: FastQuizBotEngine, translate_ja: bool = True):
        self.engine = engine
        self.translate_ja = translate_ja
        self.tier_pools = {1: [], 2: [], 3: []}
        self._build_pools()

    def _build_pools(self):
        if not self.engine.full_corpus_loaded or not self.engine.meta:
            return
        scored = []
        for raw_title in self.engine.meta:
            if len(raw_title) < 4 or raw_title.isdigit():
                continue
            low = raw_title.lower()
            if low.startswith(("listof", "indexof", "category:", "template:", "wikipedia:")):
                continue
            freq = self.engine.NoAns.get(raw_title, 0)
            if freq <= 1 or freq > TABOO // 2:
                continue
            scored.append((freq, raw_title))

        if not scored:
            return
        scored.sort(key=lambda x: x[0], reverse=True)
        n = len(scored)
        # Pool 1 (Stages 1..5): Famous high-frequency enwiki titles
        # Pool 2 (Stages 6..10): Mid-frequency enwiki titles
        # Pool 3 (Stages 11..15): Deeper / rarer enwiki titles
        self.tier_pools[1] = [t for _, t in scored[: max(1, n // 5)]]
        self.tier_pools[2] = [t for _, t in scored[max(0, n // 5) : max(2, (3 * n) // 5)]]
        self.tier_pools[3] = [t for _, t in scored[max(0, (3 * n) // 5) :]]

    @staticmethod
    def mask_answer_in_extract(extract: str, canon_title: str, raw_title: str) -> str:
        sentences = split_sentences_en(extract)
        lead = " ".join(sentences[:2]).strip()
        if not lead:
            return ""

        base_title = re.sub(r"\s*\(.*?\)\s*", "", canon_title).strip()
        patterns = sorted(
            {canon_title, base_title, humanize_enwiki_title(raw_title), raw_title},
            key=len,
            reverse=True,
        )
        masked = lead
        replaced = False
        for pat in patterns:
            if len(pat) >= 2:
                new_m, cnt = re.subn(re.escape(pat), "____", masked, flags=re.IGNORECASE)
                if cnt > 0:
                    masked = new_m
                    replaced = True

        # Also mask long distinctive title words (>=5 chars, e.g. surname 'Einstein' or 'Noether')
        for tok in re.split(r"[^a-zA-Z0-9]+", base_title):
            if len(tok) >= 5 and tok.lower() not in STOP_WORDS:
                masked = re.sub(rf"\b{re.escape(tok)}\b", "____", masked, flags=re.IGNORECASE)

        masked = re.sub(r"(____(?:\s+____)+)", "____", masked)
        if not replaced and "____" not in masked:
            masked = f"In English Wikipedia, ____ is described as follows: {masked}"
        return masked

    def _pick_distractors(self, raw_title: str, canon_title: str, band_pool: list) -> list:
        ckey = re.sub(r"[^a-zA-Z0-9]", "", raw_title).lower()
        etype = self.engine.dbpedia_types_dict.get(ckey)
        candidates = []
        if etype and len(self.engine.type_to_titles.get(etype, [])) >= 6:
            candidates = list(self.engine.type_to_titles[etype])
        else:
            candidates = list(band_pool)

        random.shuffle(candidates)
        distractors = []
        seen_norm = {re.sub(r"[^a-z0-9]", "", canon_title.lower())}
        for cand in candidates:
            disp = humanize_enwiki_title(cand)
            norm = re.sub(r"[^a-z0-9]", "", disp.lower())
            if not norm or norm in seen_norm or norm in ckey or ckey in norm:
                continue
            seen_norm.add(norm)
            distractors.append(disp)
            if len(distractors) == 3:
                break
        return distractors

    def generate_stage_question(self, stage_idx: int, exclude_titles: set = None) -> dict:
        exclude_titles = exclude_titles or set()
        band = 1 if stage_idx < 5 else (2 if stage_idx < 10 else 3)

        # Try live enwiki generation from FastQuizBot's metadata2.txt pool first
        pool = self.tier_pools.get(band, [])
        if pool:
            for _attempt in range(8):
                raw_title = random.choice(pool)
                canon, extract = fetch_enwiki_article(raw_title)
                if not canon or not extract or len(extract) < 80 or canon in exclude_titles:
                    continue
                distractors = self._pick_distractors(raw_title, canon, pool)
                if len(distractors) < 3:
                    continue
                masked_en = self.mask_answer_in_extract(extract, canon, raw_title)
                if len(masked_en) < 50:
                    continue

                ja_sub = ""
                if self.translate_ja and GoogleTranslator is not None:
                    try:
                        ja_sub = GoogleTranslator(source="en", target="ja").translate(masked_en) or ""
                    except Exception:
                        ja_sub = ""

                ckey = re.sub(r"[^a-zA-Z0-9]", "", raw_title).lower()
                etype = self.engine.dbpedia_types_dict.get(ckey, "enwikiEntity")
                opts = [canon] + distractors
                random.shuffle(opts)
                ans_idx = opts.index(canon)
                telemetry = self.engine.evaluate_millionaire_question(masked_en, opts)
                return {
                    "questionEn": masked_en,
                    "questionJa": ja_sub,
                    "choices": opts,
                    "answerIdx": ans_idx,
                    "tierLabel": f"Stage {stage_idx + 1} • enwiki Live ({etype})",
                    "wikiUrl": "https://en.wikipedia.org/wiki/" + urllib.parse.quote(canon.replace(" ", "_")),
                    "telemetry": telemetry,
                }

        # Fallback to verbatim curated enwiki bank (still evaluated by live FastQuizBotEngine!)
        target_tier = stage_idx + 1
        avail = [q for q in ENWIKI_OFFLINE_BANK if q["ans"] not in exclude_titles]
        if not avail:
            avail = list(ENWIKI_OFFLINE_BANK)
        avail.sort(key=lambda q: abs(q["tier"] - target_tier))
        picked = random.choice(avail[: min(3, len(avail))])

        opts = [picked["ans"]] + list(picked["dist"])
        random.shuffle(opts)
        ans_idx = opts.index(picked["ans"])
        telemetry = self.engine.evaluate_millionaire_question(picked["en"], opts)

        return {
            "questionEn": picked["en"],
            "questionJa": picked.get("ja", ""),
            "choices": opts,
            "answerIdx": ans_idx,
            "tierLabel": f"Stage {stage_idx + 1} • DBpedia: {picked['type']}",
            "wikiUrl": "https://en.wikipedia.org/wiki/" + urllib.parse.quote(picked["ans"].replace(" ", "_")),
            "telemetry": telemetry,
        }


# ==============================================================================
# Embedded HTML Frontend Loader & HTTP Server
# ==============================================================================
EMBEDDED_FRONTEND_HTML = '<!DOCTYPE html>\n<html lang="ja">\n<head>\n<meta charset="UTF-8">\n<meta name="viewport" content="width=device-width, initial-scale=1.0">\n<title>ENWIKI MILLIONAIRE — FastQuizBot TV Show &amp; 5-Brain AI Studio</title>\n<script src="https://cdn.tailwindcss.com/3.4.17"></script>\n<style>\n  @import url(\'https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&family=JetBrains+Mono:wght@400;600;700&display=swap\');\n  * { box-sizing: border-box; user-select: none; }\n  body {\n    margin: 0;\n    font-family: \'Inter\', system-ui, -apple-system, sans-serif;\n    background:\n      radial-gradient(ellipse at 30% 16%, rgba(30, 64, 175, 0.44) 0%, transparent 55%),\n      radial-gradient(ellipse at 76% 82%, rgba(109, 40, 217, 0.28) 0%, transparent 55%),\n      linear-gradient(180deg, #040817 0%, #070d24 55%, #030612 100%);\n    color: #f8fafc;\n    min-height: 100vh;\n    overflow-x: hidden;\n  }\n  .mono { font-family: \'JetBrains Mono\', ui-monospace, monospace; }\n  .studio-stage {\n    background: radial-gradient(circle at 50% 34%, rgba(29, 78, 216, 0.28) 0%, rgba(7, 13, 36, 0.95) 74%);\n    border: 1.5px solid rgba(96, 165, 250, 0.36);\n    box-shadow: 0 20px 55px rgba(0, 0, 0, 0.75), inset 0 0 60px rgba(37, 99, 235, 0.16);\n  }\n  .hex-question {\n    background: linear-gradient(180deg, #0b173d 0%, #060d26 100%);\n    border: 2px solid #60a5fa;\n    box-shadow: 0 0 24px rgba(59, 130, 246, 0.32), inset 0 1px 0 rgba(255, 255, 255, 0.18);\n  }\n  .hex-choice {\n    background: linear-gradient(180deg, #0d1b46 0%, #07102d 100%);\n    border: 1.8px solid rgba(96, 165, 250, 0.62);\n    transition: all 0.18s ease;\n    position: relative;\n  }\n  .hex-choice:hover:not(:disabled) {\n    border-color: #fbbf24;\n    background: linear-gradient(180deg, #172b69 0%, #0c1a47 100%);\n    transform: translateY(-1px);\n  }\n  .hex-choice.selected-pending {\n    background: linear-gradient(180deg, #d97706 0%, #92400e 100%) !important;\n    border-color: #fde68a !important;\n    color: #090d16 !important;\n    box-shadow: 0 0 24px rgba(245, 158, 11, 0.65);\n  }\n  .hex-choice.locked-correct {\n    background: linear-gradient(180deg, #16a34a 0%, #14532d 100%) !important;\n    border-color: #86efac !important;\n    box-shadow: 0 0 28px rgba(34, 197, 94, 0.7);\n    animation: pulseWin 0.55s ease-in-out 2;\n  }\n  .hex-choice.locked-wrong {\n    background: linear-gradient(180deg, #dc2626 0%, #7f1d1d 100%) !important;\n    border-color: #fca5a5 !important;\n    box-shadow: 0 0 24px rgba(239, 68, 68, 0.65);\n  }\n  .hex-choice.eliminated-5050 {\n    opacity: 0.22;\n    pointer-events: none;\n  }\n  @keyframes pulseWin {\n    0%, 100% { transform: scale(1); }\n    50% { transform: scale(1.02); }\n  }\n  .lifeline-pill {\n    background: radial-gradient(ellipse at 50% 30%, #1e3a8a 0%, #091332 100%);\n    border: 1.8px solid #60a5fa;\n    box-shadow: 0 4px 14px rgba(37, 99, 235, 0.35);\n    transition: all 0.18s ease;\n  }\n  .lifeline-pill:hover:not(:disabled) {\n    border-color: #fbbf24;\n    box-shadow: 0 0 18px rgba(251, 191, 36, 0.45);\n  }\n  .lifeline-pill:disabled {\n    opacity: 0.32;\n    border-color: #334155;\n    box-shadow: none;\n  }\n</style>\n</head>\n<body class="flex flex-col min-h-screen">\n\n<!-- Top Studio Header -->\n<header class="w-full bg-slate-950/90 border-b border-blue-500/30 px-3 sm:px-5 py-2 flex flex-wrap items-center justify-between gap-2 z-20">\n  <div class="flex items-center gap-2.5">\n    <div class="w-8 h-8 rounded-full bg-gradient-to-br from-amber-300 via-amber-500 to-blue-700 flex items-center justify-center text-slate-950 font-black text-xs shadow-lg border border-amber-200">$1M</div>\n    <div>\n      <h1 class="text-sm sm:text-base font-black tracking-wider text-amber-300 leading-tight">QUIZ $ MILLIONAIRE — ENWIKI EDITION</h1>\n      <p class="text-[11px] text-slate-400 leading-none">Powered by <span class="text-sky-300 mono">FastQuizBot (CSR BoW + BM25 + CrossEncoder + StackingNN)</span> • <span id="engineBadge" class="text-emerald-400 mono">enwiki Studio</span></p>\n    </div>\n  </div>\n\n  <!-- Mode Switcher & Utility Controls -->\n  <div class="flex flex-wrap items-center gap-1.5">\n    <div class="flex items-center bg-slate-900 p-0.5 rounded-xl border border-slate-700">\n      <button id="btnModeHuman" type="button" class="px-3 py-1 rounded-lg text-xs font-extrabold bg-amber-400 text-slate-950 transition">\n        👤 1. Human Player\n      </button>\n      <button id="btnModeBot" type="button" class="px-3 py-1 rounded-lg text-xs font-semibold text-slate-300 hover:text-white transition">\n        🤖 2. QuizBot Auto\n      </button>\n    </div>\n\n    <button id="btnToggleSpoiler" type="button" class="px-2.5 py-1 rounded-lg bg-slate-900 hover:bg-slate-800 border border-slate-700 text-xs text-slate-300 transition">\n      👁️ HUD: After Lock\n    </button>\n    <button id="btnToggleSound" type="button" class="px-2.5 py-1 rounded-lg bg-slate-900 hover:bg-slate-800 border border-slate-700 text-xs text-slate-300 transition">\n      🔊 SFX: ON\n    </button>\n    <button id="btnNewShow" type="button" class="px-3 py-1 rounded-lg bg-blue-600 hover:bg-blue-500 text-white text-xs font-bold transition shadow">\n      ↻ New $1M Run\n    </button>\n  </div>\n</header>\n\n<!-- Main Split Layout: Left/Center Millionaire Stage + Right FastQuizBot Analysis Panel -->\n<main class="flex-1 w-full max-w-[1480px] mx-auto px-2.5 py-2 sm:px-4 sm:py-2.5 flex flex-col lg:flex-row gap-3 items-stretch">\n\n  <!-- Left + Center: Millionaire Show Stage & 15-Tier Prize Ladder -->\n  <section class="flex-1 flex flex-col justify-between gap-2.5 min-w-0">\n    <div class="studio-stage rounded-2xl p-3 sm:p-4 flex-1 flex flex-col xl:flex-row gap-3 justify-between">\n\n      <!-- Center Show Column -->\n      <div class="flex-1 flex flex-col justify-between gap-2.5 min-w-0">\n        <!-- Top Lifelines & Prize Banner -->\n        <div class="flex flex-wrap items-center justify-between gap-2">\n          <div class="flex items-center gap-1.5">\n            <button id="btnLife5050" type="button" class="lifeline-pill px-3 py-1.5 rounded-full text-xs font-extrabold text-amber-200 mono">\n              50:50\n            </button>\n            <button id="btnLifePhone" type="button" class="lifeline-pill px-3 py-1.5 rounded-full text-xs font-bold text-sky-200">\n              📞 Ask QuizBot\n            </button>\n            <button id="btnLifePoll" type="button" class="lifeline-pill px-3 py-1.5 rounded-full text-xs font-bold text-emerald-200">\n              📊 5-Brain Poll\n            </button>\n          </div>\n\n          <div class="flex items-center gap-2">\n            <span id="stageBadge" class="px-2.5 py-1 rounded-full bg-blue-950/90 border border-blue-400/50 text-xs font-bold text-blue-200 mono">\n              Q1 / 15 • $100\n            </span>\n            <button id="btnWalkAway" type="button" class="px-2.5 py-1 rounded-lg bg-amber-500/15 hover:bg-amber-500/25 border border-amber-400/50 text-xs font-bold text-amber-300 transition">\n              💼 Drop Out ($0)\n            </button>\n          </div>\n        </div>\n\n        <!-- Host / Bot Status Spotlight -->\n        <div id="hostSpotlightBox" class="bg-slate-950/85 border border-blue-500/30 rounded-xl px-3.5 py-2 flex flex-wrap items-center justify-between gap-2.5">\n          <div class="flex items-center gap-2.5 min-w-0 flex-1">\n            <div class="w-8 h-8 shrink-0 rounded-full bg-gradient-to-br from-blue-500 to-indigo-800 flex items-center justify-center font-black text-xs border border-blue-300/50">MC</div>\n            <div class="min-w-0">\n              <div id="hostHeadline" class="text-xs sm:text-sm font-bold text-amber-300 truncate">Welcome to the Hot Seat! Every question is strictly from English Wikipedia (enwiki).</div>\n              <div id="hostSubtext" class="text-[11px] text-slate-300 truncate">Select A, B, C, or D to lock in your Final Answer.</div>\n            </div>\n          </div>\n          <!-- Auto-Bot Controls (Visible in Mode 2: QuizBot Auto-Player) -->\n          <div id="botPlayControls" class="hidden shrink-0 items-center gap-1.5">\n            <button id="btnBotAutoToggle" type="button" class="px-3 py-1.5 rounded-lg bg-emerald-500 hover:bg-emerald-400 text-slate-950 text-xs font-extrabold transition">\n              ▶ Auto-Run Bot\n            </button>\n            <button id="btnBotStepOnce" type="button" class="px-2.5 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 border border-slate-600 text-xs font-bold text-slate-200 transition">\n              Step 1Q ▶\n            </button>\n          </div>\n        </div>\n\n        <!-- Lifeline Result Banner -->\n        <div id="lifelineResultBox" class="hidden bg-indigo-950/80 border border-amber-400/50 rounded-xl px-3.5 py-2 text-xs text-slate-100"></div>\n\n        <!-- Question Hexagon Box (enwiki Verbatim Lead Extract) -->\n        <div class="hex-question rounded-2xl p-3.5 sm:p-4 flex flex-col gap-2">\n          <div class="flex flex-wrap items-center justify-between gap-1 text-[11px] mono text-blue-300/90">\n            <span id="enwikiSourceBadge">🌐 Source: en.wikipedia.org (enwiki Only)</span>\n            <span id="difficultyTierLabel" class="text-amber-300">Stage 1 • DBpedia Entity</span>\n          </div>\n          <p id="questionEnText" class="text-sm sm:text-base font-semibold text-white leading-relaxed select-text">\n            Loading English Wikipedia question...\n          </p>\n          <p id="questionJaSub" class="text-xs text-slate-400 leading-relaxed"></p>\n        </div>\n\n        <!-- 4 Millionaire Choices (A, B, C, D) -->\n        <div class="grid grid-cols-1 sm:grid-cols-2 gap-2.5">\n          <button id="choiceBtn_0" type="button" class="hex-choice rounded-xl px-4 py-3 text-left flex items-center justify-between gap-2">\n            <span class="truncate"><strong class="text-amber-400 mono mr-2">◆ A:</strong><span id="choiceTxt_0" class="font-bold text-sm">-</span></span>\n            <span id="choiceConf_0" class="text-[11px] mono text-sky-300 shrink-0"></span>\n          </button>\n          <button id="choiceBtn_1" type="button" class="hex-choice rounded-xl px-4 py-3 text-left flex items-center justify-between gap-2">\n            <span class="truncate"><strong class="text-amber-400 mono mr-2">◆ B:</strong><span id="choiceTxt_1" class="font-bold text-sm">-</span></span>\n            <span id="choiceConf_1" class="text-[11px] mono text-sky-300 shrink-0"></span>\n          </button>\n          <button id="choiceBtn_2" type="button" class="hex-choice rounded-xl px-4 py-3 text-left flex items-center justify-between gap-2">\n            <span class="truncate"><strong class="text-amber-400 mono mr-2">◆ C:</strong><span id="choiceTxt_2" class="font-bold text-sm">-</span></span>\n            <span id="choiceConf_2" class="text-[11px] mono text-sky-300 shrink-0"></span>\n          </button>\n          <button id="choiceBtn_3" type="button" class="hex-choice rounded-xl px-4 py-3 text-left flex items-center justify-between gap-2">\n            <span class="truncate"><strong class="text-amber-400 mono mr-2">◆ D:</strong><span id="choiceTxt_3" class="font-bold text-sm">-</span></span>\n            <span id="choiceConf_3" class="text-[11px] mono text-sky-300 shrink-0"></span>\n          </button>\n        </div>\n\n        <!-- Final Answer Confirmation / Next Stage / Reinforce WA Bar -->\n        <div class="min-h-[44px] flex flex-wrap items-center justify-between gap-2 bg-slate-950/85 border border-slate-800 rounded-xl px-3.5 py-2">\n          <div id="finalAnswerPrompt" class="text-xs font-semibold text-slate-300">\n            Click an option (A–D) to select your answer.\n          </div>\n          <div class="flex items-center gap-2">\n            <button id="btnReinforceWA" type="button" class="hidden px-3 py-1.5 rounded-lg bg-purple-600 hover:bg-purple-500 text-white font-bold text-xs shadow transition">\n              🧠 Reinforce (+4 Weight)\n            </button>\n            <button id="btnConfirmFinal" type="button" class="hidden px-4 py-1.5 rounded-lg bg-amber-400 hover:bg-amber-300 text-slate-950 font-black text-xs shadow-lg transition">\n              FINAL ANSWER? (確定)\n            </button>\n            <button id="btnCancelFinal" type="button" class="hidden px-2.5 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-300 text-xs transition">\n              Cancel\n            </button>\n            <button id="btnNextStage" type="button" class="hidden px-4 py-1.5 rounded-lg bg-emerald-500 hover:bg-emerald-400 text-slate-950 font-black text-xs shadow-lg transition">\n              Next Prize Stage ▶\n            </button>\n          </div>\n        </div>\n      </div>\n\n      <!-- Compact 15-Stage Money Tree Ladder -->\n      <div class="w-full xl:w-[200px] bg-slate-950/90 border border-blue-500/30 rounded-xl p-2.5 flex flex-col">\n        <div class="text-[10px] uppercase tracking-wider text-amber-300 font-extrabold border-b border-slate-800 pb-1.5 mb-1.5 text-center">\n          Prize Money Tree\n        </div>\n        <div id="moneyLadderList" class="flex-1 flex flex-col justify-between gap-0.5 text-[11px] mono"></div>\n      </div>\n\n    </div>\n  </section>\n\n  <!-- Right Panel: Rich QuizBot Internal Telemetry & 5-Brain Analysis HUD -->\n  <aside class="w-full lg:w-[445px] bg-slate-950/95 border border-blue-500/30 rounded-2xl p-3.5 flex flex-col justify-between gap-2.5 shadow-2xl">\n    <div class="flex flex-col gap-2.5">\n      <!-- HUD Header -->\n      <div class="flex items-center justify-between border-b border-slate-800 pb-2">\n        <div>\n          <h2 class="text-xs font-extrabold uppercase tracking-wider text-amber-400">FastQuizBot Analysis HUD</h2>\n          <p class="text-[11px] text-slate-400">5-Brain RRF + MinimalStackingNN + Wilson Bound</p>\n        </div>\n        <span id="hudEvalGradeBadge" class="px-2.5 py-0.5 rounded-full bg-slate-800 border border-slate-700 text-xs font-black mono text-emerald-300">Eval: -</span>\n      </div>\n\n      <!-- Compact Spoiler Guard Banner (Only shown in Human Mode before Final Answer) -->\n      <div id="hudMaskedNotice" class="bg-indigo-950/70 border border-blue-400/35 rounded-xl px-3 py-2 flex items-center justify-between gap-2">\n        <span class="text-[11px] text-sky-200">🔒 <strong>Spoiler Guard:</strong> Choice names masked until Final Answer</span>\n        <span class="text-[10px] mono text-amber-300 shrink-0">Live Pre-Scan Active</span>\n      </div>\n\n      <!-- Always-Live Full Telemetry Container -->\n      <div id="hudLiveContent" class="flex flex-col gap-2.5">\n\n        <!-- KPI Strip: Bot Pick, Wilson Confidence sz, Bot Career & Query_Type -->\n        <div class="grid grid-cols-3 gap-2">\n          <div class="bg-slate-900 border border-slate-800 rounded-xl p-2">\n            <div class="text-[10px] uppercase text-slate-400">Bot Final Pick</div>\n            <div id="hudBotPick" class="text-xs font-extrabold text-amber-300 mono truncate mt-0.5">-</div>\n            <div id="hudDecisionMode" class="text-[10px] text-slate-500 mono truncate">StackingNN</div>\n          </div>\n          <div class="bg-slate-900 border border-slate-800 rounded-xl p-2">\n            <div class="text-[10px] uppercase text-slate-400">Wilson Conf (sz)</div>\n            <div id="hudConfidenceVal" class="text-sm font-extrabold text-emerald-400 mono mt-0.5">0.000</div>\n            <div id="hudRrfWeightMode" class="text-[10px] text-slate-500 mono truncate">RRF: BoW</div>\n          </div>\n          <div class="bg-slate-900 border border-slate-800 rounded-xl p-2">\n            <div class="text-[10px] uppercase text-slate-400">Bot AC / Run</div>\n            <div id="hudBotAccuracy" class="text-sm font-extrabold text-sky-300 mono mt-0.5">0 / 0</div>\n            <div id="hudStep2Status" class="text-[10px] text-slate-500 mono truncate">Quiz • 1-Step</div>\n          </div>\n        </div>\n\n        <!-- 4-Choice StackingNN & RRF Probability Bars -->\n        <div class="bg-slate-900/90 border border-slate-800 rounded-xl p-2.5 space-y-1.5">\n          <div class="flex items-center justify-between text-[11px]">\n            <span class="font-bold text-slate-200">4-Choice StackingNN &amp; RRF Ranking</span>\n            <span class="text-[10px] mono text-slate-400">NN P(correct) | RRF</span>\n          </div>\n          <div id="hudChoiceBars" class="space-y-1.5"></div>\n        </div>\n\n        <!-- 5-Metric Multi-Brain Feature Breakdown Table -->\n        <div class="bg-slate-900/90 border border-slate-800 rounded-xl p-2.5 space-y-1">\n          <div class="flex items-center justify-between text-[11px]">\n            <span class="font-bold text-slate-200">5-Brain Normalized Matrix (0.00–1.00)</span>\n            <span class="text-[10px] mono text-amber-300">CSR + MiniLM-L6</span>\n          </div>\n          <div class="overflow-x-auto">\n            <table class="w-full text-[10px] mono text-left">\n              <thead>\n                <tr class="text-slate-400 border-b border-slate-800">\n                  <th class="py-1 pr-1">Choice</th>\n                  <th class="py-1 px-1 text-right">BoW</th>\n                  <th class="py-1 px-1 text-right">Jac</th>\n                  <th class="py-1 px-1 text-right">Ord</th>\n                  <th class="py-1 px-1 text-right">BM25</th>\n                  <th class="py-1 pl-1 text-right text-amber-300">Cross</th>\n                </tr>\n              </thead>\n              <tbody id="hudFeatureTableBody"></tbody>\n            </table>\n          </div>\n        </div>\n\n        <!-- Open-Vocabulary Free Recall Top-5 + Cut_en + CSR Edge Hits -->\n        <div class="bg-slate-900/90 border border-slate-800 rounded-xl p-2.5 space-y-1.5 text-[11px]">\n          <div class="flex items-center justify-between">\n            <span class="font-bold text-slate-200">Open-Vocab Recall &amp; CSR Graph Hits</span>\n            <span id="hudHintWord" class="text-[10px] mono text-emerald-300">hint: -</span>\n          </div>\n          <div class="text-[10px] mono text-slate-300 bg-slate-950 p-1.5 rounded border border-slate-800 leading-snug break-words" id="hudOpenRecallText">\n            Free Recall Top-5: -\n          </div>\n          <div class="text-[10px] mono text-slate-400 bg-slate-950 p-1.5 rounded border border-slate-800 max-h-14 overflow-y-auto leading-snug" id="hudCutTokensText">\n            Cut_en: -\n          </div>\n        </div>\n\n      </div>\n    </div>\n\n    <!-- Footer Engine Stats & Wikipedia Link -->\n    <div class="bg-slate-900/80 border border-slate-800 rounded-xl px-3 py-2 flex flex-wrap items-center justify-between gap-2 text-[10px] mono text-slate-400">\n      <span id="hudEngineStats">Corpus: enwiki Only • 32-Tier Bank Ready</span>\n      <a id="hudWikiLink" href="https://en.wikipedia.org" target="_blank" rel="noopener noreferrer" class="text-sky-400 hover:underline">Open enwiki Article ↗</a>\n    </div>\n  </aside>\n\n</main>\n\n<script>\n(function() {\n  "use strict";\n\n  const PRIZE_LADDER = [\n    "$100", "$200", "$300", "$500", "$1,000",\n    "$2,000", "$4,000", "$8,000", "$16,000", "$32,000",\n    "$64,000", "$125,000", "$250,000", "$500,000", "$1,000,000"\n  ];\n  const SAFE_HAVENS = { 4: "$1,000", 9: "$32,000" };\n\n  const ENWIKI_BANK = [\n    // Tier 1 ($100)\n    { tier: 1, ans: "Photosynthesis", type: "BiologicalProcess",\n      en: "____ is a system of biological processes by which photosynthetic organisms, such as most plants, algae, and cyanobacteria, convert light energy, typically from sunlight, into the chemical energy necessary to fuel their metabolism.",\n      ja: "植物・藻類・シアノバクテリアなどが光エネルギーを化学エネルギーに変換する生物学的プロセスは？",\n      dist: ["Cellular respiration", "Fermentation", "Osmosis"],\n      edges: ["plants(w=42)", "sunlight(w=39)", "algae(w=31)", "metabolism(w=28)"] },\n    { tier: 1, ans: "Jupiter", type: "Planet",\n      en: "____ is the fifth planet from the Sun and the largest in the Solar System. It is a gas giant with a mass more than two and a half times that of all the other planets in the Solar System combined.",\n      ja: "太陽系で太陽から5番目に位置し、他の全惑星の合計質量の2.5倍以上を持つ最大のガス惑星は？",\n      dist: ["Saturn", "Neptune", "Venus"],\n      edges: ["planet(w=54)", "Solar(w=46)", "giant(w=37)", "fifth(w=29)"] },\n\n    // Tier 2 ($200)\n    { tier: 2, ans: "William Shakespeare", type: "Person",\n      en: "____ was an English playwright, poet and actor. He is widely regarded as the greatest writer in the English language and the world\'s pre-eminent dramatist, often called England\'s national poet and the \'Bard of Avon\'.",\n      ja: "『エイヴォンの詩人』とも呼ばれ、英語圏で最も偉大な劇作家・詩人と評されるイングランドの人物は？",\n      dist: ["Charles Dickens", "Geoffrey Chaucer", "Christopher Marlowe"],\n      edges: ["playwright(w=58)", "Avon(w=64)", "dramatist(w=51)", "poet(w=41)"] },\n    { tier: 2, ans: "DNA", type: "Biomolecule",\n      en: "Deoxyribonucleic acid, commonly abbreviated as ____, is a polymer composed of two polynucleotide chains that coil around each other to form a double helix carrying genetic instructions for all known organisms.",\n      ja: "2本のポリヌクレオチド鎖が二重らせんを形成し、既知の全生物の遺伝情報を担う生体高分子は？",\n      dist: ["ATP", "RNA", "Hemoglobin"],\n      edges: ["helix(w=67)", "polynucleotide(w=61)", "genetic(w=49)", "polymer(w=31)"] },\n\n    // Tier 3 ($300)\n    { tier: 3, ans: "Mount Everest", type: "Mountain",\n      en: "____ is Earth\'s highest mountain above sea level, located in the Mahalangur Himal sub-range of the Himalayas. The China–Nepal border runs across its summit point of 8,848.86 m.",\n      ja: "ヒマラヤ山脈のマハランぐール・ヒマールに位置し、中国とネパールの国境が山頂を通る世界最高峰は？",\n      dist: ["K2", "Kangchenjunga", "Matterhorn"],\n      edges: ["Himalayas(w=59)", "summit(w=44)", "Nepal(w=48)", "highest(w=36)"] },\n    { tier: 3, ans: "Python (programming language)", type: "ProgrammingLanguage",\n      en: "____ is a high-level, general-purpose programming language. Its design philosophy emphasizes code readability with the use of significant indentation, created by Guido van Rossum and first released in 1991.",\n      ja: "グイド・ヴァンロッサムが設計し、インデントによる高い可読性を重視して1991年に公開された汎用プログラミング言語は？",\n      dist: ["Ruby (programming language)", "Java (programming language)", "Haskell"],\n      edges: ["Guido(w=72)", "Rossum(w=74)", "indentation(w=53)", "readability(w=41)"] },\n\n    // Tier 4 ($500)\n    { tier: 4, ans: "Albert Einstein", type: "Scientist",\n      en: "____ was a German-born theoretical physicist who is best known for developing the theory of relativity. He also made important contributions to quantum mechanics and received the 1921 Nobel Prize in Physics for his discovery of the law of the photoelectric effect.",\n      ja: "相対性理論を構築し、光電効果の法則の発見で1921年ノーベル物理学賞を受賞した理論物理学者は？",\n      dist: ["Niels Bohr", "Max Planck", "Werner Heisenberg"],\n      edges: ["relativity(w=78)", "photoelectric(w=66)", "physicist(w=45)", "1921(w=38)"] },\n    { tier: 4, ans: "Periodic table", type: "ScientificConcept",\n      en: "The ____, also known as the periodic table of the elements, is an ordered arrangement of the chemical elements into rows (\'periods\') and columns (\'groups\'), first formulated with predictive power by Russian chemist Dmitri Mendeleev in 1869.",\n      ja: "1869年にロシアの化学者ドミトリ・メンデレーエフが予測力を伴う形で体系化した、化学元素を周期と族に配列した表は？",\n      dist: ["Electronegativity", "Bohr model", "Avogadro constant"],\n      edges: ["Mendeleev(w=79)", "elements(w=55)", "Dmitri(w=63)", "1869(w=44)"] },\n\n    // Tier 5 ($1,000 - SAFE HAVEN)\n    { tier: 5, ans: "Great Wall of China", type: "Monument",\n      en: "The ____ is a series of fortifications that were built across the historical northern borders of ancient Chinese states and Imperial China as protection against various nomadic groups from the Eurasian Steppe.",\n      ja: "ユーラシア・ステップの遊牧民からの防衛のため、古代中国から歴代王朝が北方国境沿いに築いた城壁群は？",\n      dist: ["Forbidden City", "Terracotta Army", "Hadrian\'s Wall"],\n      edges: ["fortifications(w=57)", "nomadic(w=46)", "Imperial(w=39)", "Steppe(w=42)"] },\n    { tier: 5, ans: "Leonardo da Vinci", type: "Artist",\n      en: "____ was an Italian polymath of the High Renaissance who was active as a painter, draughtsman, engineer, scientist, theorist, sculptor, and architect, famous for works including the Mona Lisa and The Last Supper.",\n      ja: "『モナ・リザ』や『最後の晩餐』で知られる、盛期ルネサンスのイタリアの万能の天才（画家・科学者・技術者）は？",\n      dist: ["Michelangelo", "Raphael", "Galileo Galilei"],\n      edges: ["Renaissance(w=61)", "Mona(w=74)", "polymath(w=65)", "Supper(w=58)"] },\n\n    // Tier 6 ($2,000)\n    { tier: 6, ans: "Rosetta Stone", type: "Artifact",\n      en: "The ____ is a stele of granodiorite inscribed with three versions of a decree issued in 196 BC during the Ptolemaic dynasty of Egypt, in Ancient Egyptian hieroglyphs, Demotic script, and Ancient Greek.",\n      ja: "紀元前196年のプトレマイオス朝の勅令がヒエログリフ・デモティック・古代ギリシア語の3種で刻まれた石碑は？",\n      dist: ["Code of Hammurabi", "Behistun Inscription", "Dead Sea Scrolls"],\n      edges: ["hieroglyphs(w=69)", "Demotic(w=73)", "Ptolemaic(w=58)", "stele(w=55)"] },\n    { tier: 6, ans: "Plate tectonics", type: "GeologicalTheory",\n      en: "____ is the scientific theory that Earth\'s lithosphere comprises a number of large tectonic plates, which have been slowly moving since about 3.4 billion years ago, building on Alfred Wegener\'s concept of continental drift.",\n      ja: "アルフレッド・ウェゲナーの大陸移動説を発展させ、地球のリソスフェアが複数のプレートに分かれて運動すると説明する地質学理論は？",\n      dist: ["Seafloor spreading", "Uniformitarianism", "Isostasy"],\n      edges: ["lithosphere(w=74)", "Wegener(w=71)", "continental(w=52)", "plates(w=63)"] },\n\n    // Tier 7 ($4,000)\n    { tier: 7, ans: "Alan Turing", type: "Scientist",\n      en: "____ was an English mathematician, computer scientist, logician, cryptanalyst, philosopher and theoretical biologist. During the Second World War, he worked for the Government Code and Cypher School at Bletchley Park, Britain\'s codebreaking centre.",\n      ja: "第二次世界大戦中にブレッチリー・パークで暗号解読に従事した、計算機科学の父と呼ばれるイギリスの数学者は？",\n      dist: ["John von Neumann", "Claude Shannon", "Alonzo Church"],\n      edges: ["Bletchley(w=76)", "cryptanalyst(w=68)", "codebreaking(w=62)", "logician(w=47)"] },\n    { tier: 7, ans: "Marie Curie", type: "Scientist",\n      en: "____ was a Polish and naturalised-French physicist and chemist who conducted pioneering research on radioactivity. She was the first woman to win a Nobel Prize and the only person to win a Nobel Prize in two scientific fields, discovering polonium and radium.",\n      ja: "放射能の先駆的研究を行い、ポロニウムとラジウムを発見して史上唯一2つの自然科学分野でノーベル賞を受賞した科学者は？",\n      dist: ["Lise Meitner", "Irène Joliot-Curie", "Rosalind Franklin"],\n      edges: ["polonium(w=79)", "radium(w=77)", "radioactivity(w=68)", "Polish(w=49)"] },\n\n    // Tier 8 ($8,000)\n    { tier: 8, ans: "Penicillin", type: "Drug",\n      en: "____ is a group of beta-lactam antibiotics originally obtained from Penicillium moulds, principally P. chrysogenum and P. rubens. Most clinical forms were discovered after Alexander Fleming noticed antibacterial action in 1928.",\n      ja: "1928年にアレクサンダー・フレミングがアオカビの抗菌作用から発見したβ-ラクタム系抗生物質群は？",\n      dist: ["Streptomycin", "Insulin", "Aspirin"],\n      edges: ["Fleming(w=75)", "Penicillium(w=79)", "antibiotics(w=61)", "1928(w=43)"] },\n    { tier: 8, ans: "Byzantine Empire", type: "FormerCountry",\n      en: "The ____, also referred to as the Eastern Roman Empire, was the continuation of the Roman Empire centred in Constantinople during Late Antiquity and the Middle Ages, surviving until the fall of Constantinople to the Ottoman Empire in 1453.",\n      ja: "コンスタンティノープルを首都として古代末期から中世にかけて存続し、1453年にオスマン帝国により滅亡した東ローマ帝国は？",\n      dist: ["Holy Roman Empire", "Sasanian Empire", "Abbasid Caliphate"],\n      edges: ["Constantinople(w=78)", "1453(w=71)", "Ottoman(w=56)", "Roman(w=52)"] },\n\n    // Tier 9 ($16,000)\n    { tier: 9, ans: "Machu Picchu", type: "WorldHeritageSite",\n      en: "____ is a 15th-century Inca citadel located in the Eastern Cordillera of southern Peru on a 2,430-meter mountain ridge, often referred to as the \'Lost City of the Incas\' and brought to international attention by Hiram Bingham in 1911.",\n      ja: "ペルー南部アンデス山脈の標高2,430mの尾根にあり、ハイラム・ビンガムが1911年に世界に紹介した15世紀インカの城塞都市は？",\n      dist: ["Chichen Itza", "Teotihuacan", "Nazca Lines"],\n      edges: ["Inca(w=71)", "citadel(w=64)", "Bingham(w=69)", "Peru(w=53)"] },\n    { tier: 9, ans: "Fourier transform", type: "MathematicalConcept",\n      en: "In mathematics, the ____ is an integral transform that converts a function of time or space into a function of frequency, decomposing waveforms into sinusoidal components.",\n      ja: "時間や空間の関数を周波数領域の関数へと変換し、波形を正弦波成分に分解する数学の積分変換は？",\n      dist: ["Laplace transform", "Taylor series", "Z-transform"],\n      edges: ["frequency(w=68)", "sinusoidal(w=73)", "integral(w=57)", "transform(w=54)"] },\n\n    // Tier 10 ($32,000 - SAFE HAVEN)\n    { tier: 10, ans: "Mitochondrion", type: "Organelle",\n      en: "A ____ is an organelle found in the cells of most eukaryotes, such as animals, plants and fungi. It has a double membrane structure and uses aerobic respiration to generate adenosine triphosphate (ATP), popularly nicknamed the \'powerhouse of the cell\'.",\n      ja: "二重膜構造を持ち、好気呼吸によってATPを産生することから『細胞の発電所』と呼ばれる細胞小器官は？",\n      dist: ["Ribosome", "Golgi apparatus", "Endoplasmic reticulum"],\n      edges: ["organelle(w=66)", "eukaryotes(w=58)", "triphosphate(w=63)", "powerhouse(w=71)"] },\n    { tier: 10, ans: "Magna Carta", type: "HistoricalDocument",\n      en: "____ is a royal charter of rights agreed to by King John of England at Runnymede, near Windsor, on 15 June 1215, drafted to make peace between the unpopular king and a group of rebel barons.",\n      ja: "1215年6月15日にイングランド王ジョンがラニミードで反乱貴族との講和のために承認した大憲章は？",\n      dist: ["Bill of Rights 1689", "Domesday Book", "Edict of Nantes"],\n      edges: ["Runnymede(w=81)", "1215(w=76)", "barons(w=67)", "charter(w=59)"] },\n\n    // Tier 11 ($64,000)\n    { tier: 11, ans: "Cherenkov radiation", type: "PhysicsPhenomenon",\n      en: "____ is electromagnetic radiation emitted when a charged particle (such as an electron) passes through a dielectric medium at a speed greater than the phase velocity of light in that medium, producing the characteristic blue glow of underwater nuclear reactors.",\n      ja: "荷電粒子が誘電体中をその媒質中の光の位相速度より速く通過する際に放出され、水中原子炉の青い発光の原因となる電磁波は？",\n      dist: ["Bremsstrahlung", "Synchrotron radiation", "Compton scattering"],\n      edges: ["dielectric(w=64)", "velocity(w=52)", "reactors(w=57)", "blue(w=41)"] },\n    { tier: 11, ans: "CRISPR", type: "Biotechnology",\n      en: "____ is a family of DNA sequences found in the genomes of prokaryotic organisms such as bacteria and archaea, used with Cas9 enzymes as a revolutionary gene-editing tool recognized by the 2020 Nobel Prize in Chemistry.",\n      ja: "原核生物のゲノムに見られる反復配列に由来し、Cas9酵素と組み合わせてゲノム編集技術として2020年ノーベル化学賞の対象となったものは？",\n      dist: ["Polymerase chain reaction", "RNA interference", "Southern blot"],\n      edges: ["Cas9(w=83)", "prokaryotic(w=65)", "genomes(w=58)", "archaea(w=54)"] },\n\n    // Tier 12 ($125,000)\n    { tier: 12, ans: "Peace of Westphalia", type: "Treaty",\n      en: "The ____ is the collective name for two peace treaties signed in October 1648 in the Westphalian cities of Osnabrück and Münster, ending the Thirty Years\' War and Eighty Years\' War.",\n      ja: "1648年10月にオスナブリュックとミュンスターで締結され、三十年戦争と八十年戦争を終結させた講和条約は？",\n      dist: ["Peace of Utrecht", "Treaty of Tordesillas", "Congress of Vienna"],\n      edges: ["1648(w=74)", "Münster(w=68)", "Thirty(w=56)", "Osnabrück(w=71)"] },\n    { tier: 12, ans: "Edsger W. Dijkstra", type: "Scientist",\n      en: "____ was a Dutch computer scientist, programmer, software engineer, and mathematical scientist, renowned for his 1956 shortest-path graph algorithm, structured programming advocacy, and the semaphore construct.",\n      ja: "グラフの最短経路アルゴリズム（1956年）、構造化プログラミングの提唱、セマフォの考案で知られるオランダの計算機科学者は？",\n      dist: ["Donald Knuth", "Tony Hoare", "Niklaus Wirth"],\n      edges: ["Dutch(w=62)", "semaphore(w=74)", "shortest(w=67)", "structured(w=55)"] },\n\n    // Tier 13 ($250,000)\n    { tier: 13, ans: "Antikythera mechanism", type: "Artifact",\n      en: "The ____ is an Ancient Greek hand-powered orrery, described as the oldest known example of an analogue computer, used to predict astronomical positions, eclipses, and the four-year cycle of athletic games such as the ancient Olympic Games.",\n      ja: "天体位置や日食、古代オリンピックの周期を予測するために使われた、世界最古のアナログ計算機とされる古代ギリシアの歯車装置は？",\n      dist: ["Astrolabe", "Phaistos Disc", "Voynich manuscript"],\n      edges: ["orrery(w=77)", "analogue(w=63)", "eclipses(w=54)", "Greek(w=46)"] },\n    { tier: 13, ans: "Katalin Karikó", type: "Scientist",\n      en: "____ is a Hungarian-American biochemist who specializes in ribonucleic acid (RNA)-mediated mechanisms, discovering nucleoside-modified mRNA with Drew Weissman to suppress immunogenicity and sharing the 2023 Nobel Prize in Physiology or Medicine.",\n      ja: "ドリュー・ワイスマンと共にヌクレオシド修飾mRNAによる免疫反応抑制を発見し、2023年ノーベル生理学・医学賞を受賞した生化学者は？",\n      dist: ["Jennifer Doudna", "Emmanuelle Charpentier", "Svante Pääbo"],\n      edges: ["Weissman(w=82)", "nucleoside(w=75)", "mRNA(w=78)", "Hungarian(w=61)"] },\n\n    // Tier 14 ($500,000)\n    { tier: 14, ans: "Emmy Noether", type: "Scientist",\n      en: "____ was a German mathematician who made many important contributions to abstract algebra and theoretical physics. She proved a landmark theorem showing that every differentiable symmetry of the action of a physical system has a corresponding conservation law.",\n      ja: "抽象代数学と理論物理学に多大な貢献を残し、『系の作用の連続対称性に対応する保存則が存在する』定理を証明したドイツの数学者は？",\n      dist: ["Sofia Kovalevskaya", "Sophie Germain", "Lise Meitner"],\n      edges: ["symmetry(w=72)", "conservation(w=65)", "algebra(w=69)", "mathematician(w=51)"] },\n    { tier: 14, ans: "Subrahmanyan Chandrasekhar", type: "Scientist",\n      en: "____ was an Indian-born American theoretical physicist who determined the maximum mass of a stable white dwarf star—approximately 1.44 solar masses—above which electron degeneracy pressure cannot prevent gravitational collapse.",\n      ja: "白色矮星が電子の縮退圧で重力崩壊を支えられる上限質量（太陽質量の約1.44倍）を理論的に導出したインド出身の理論物理学者は？",\n      dist: ["Satyendra Nath Bose", "Meghnad Saha", "C. V. Raman"],\n      edges: ["dwarf(w=79)", "degeneracy(w=76)", "1.44(w=71)", "collapse(w=58)"] },\n\n    // Tier 15 ($1,000,000 - GRAND PRIZE!)\n    { tier: 15, ans: "Gödel\'s incompleteness theorems", type: "Theorem",\n      en: "____ are two theorems of mathematical logic published in 1931 that demonstrate the inherent limitations of every formal axiomatic system capable of modelling basic arithmetic, proving that such a consistent system cannot prove all truths about arithmetic nor demonstrate its own consistency.",\n      ja: "1931年に発表された数理論理学の2つの定理で、自然数論を含む無矛盾な公理系には証明も反証もできない命題が存在し、自身の無矛盾性も証明できないことを示したものは？",\n      dist: ["Church–Turing thesis", "Banach–Tarski paradox", "Zermelo–Fraenkel set theory"],\n      edges: ["axiomatic(w=76)", "consistency(w=73)", "1931(w=64)", "arithmetic(w=61)"] },\n    { tier: 15, ans: "Langlands program", type: "MathematicalTheory",\n      en: "In mathematics, the ____ is a web of far-reaching and consequential conjectures about connections between number theory, automorphic forms, Galois groups, and geometry, proposed in a 1967 letter to André Weil.",\n      ja: "1967年のアンドレ・ヴェイユへの書簡で提唱された、整数論・保型形式・ガロア群・幾何学を壮大に結びつける現代数学の予想群は？",\n      dist: ["Erlangen program", "Hilbert\'s problems", "Birch and Swinnerton-Dyer conjecture"],\n      edges: ["automorphic(w=82)", "Galois(w=77)", "Weil(w=74)", "conjectures(w=65)"] }\n  ].map(function(q) {\n    q.ans = q.ans.trim();\n    q.dist = q.dist.map(function(d){ return d.trim(); });\n    return q;\n  });\n\n\n  const IS_PY_SERVER = (window.location.protocol === "http:" || window.location.protocol === "https:");\n\n  async function fetchServerStatus() {\n    if (!IS_PY_SERVER) return;\n    try {\n      const resp = await fetch("/api/status");\n      if (!resp.ok) return;\n      const data = await resp.json();\n      document.getElementById("engineBadge").textContent = data.engine_label || "Python Live Engine";\n      document.getElementById("hudEngineStats").textContent =\n        "Words:" + data.words + " • Docs:" + data.docs + " • Params:" + data.params;\n    } catch (err) {\n      // Fallback silently\n    }\n  }\n\n  async function fetchServerQuestion(stageIdx) {\n    if (!IS_PY_SERVER) return null;\n    try {\n      const excl = encodeURIComponent(state.usedTitles.join("|"));\n      const resp = await fetch("/api/question?stage=" + stageIdx + "&exclude=" + excl);\n      if (!resp.ok) return null;\n      const data = await resp.json();\n      if (data && data.choices && data.choices.length === 4) {\n        state.usedTitles.push(data.choices[data.answerIdx]);\n        return data;\n      }\n    } catch (err) {\n      return null;\n    }\n    return null;\n  }\n\n  async function sendReinforceToServer(quizText, truthWord) {\n    if (!IS_PY_SERVER) return null;\n    try {\n      const resp = await fetch("/api/reinforce", {\n        method: "POST",\n        headers: { "Content-Type": "application/json" },\n        body: JSON.stringify({ quiz_text: quizText, truth_word: truthWord })\n      });\n      if (!resp.ok) return null;\n      return await resp.json();\n    } catch (err) {\n      return null;\n    }\n  }\n\n\n  // ============================================================================\n  // Web Audio Synthesizer for Millionaire Studio Sound Effects\n  // ============================================================================\n  let audioCtx = null;\n  let soundOn = true;\n\n  function playShowSfx(kind) {\n    if (!soundOn) return;\n    const AC = window.AudioContext || window.webkitAudioContext;\n    if (!AC) return;\n    if (!audioCtx) audioCtx = new AC();\n    if (audioCtx.state === "suspended") audioCtx.resume().catch(function(){});\n    const now = audioCtx.currentTime;\n\n    function tone(freq, t0, dur, type, vol) {\n      const o = audioCtx.createOscillator();\n      const g = audioCtx.createGain();\n      o.type = type || "sine";\n      o.frequency.setValueAtTime(freq, now + t0);\n      g.gain.setValueAtTime(vol || 0.08, now + t0);\n      g.gain.exponentialRampToValueAtTime(0.001, now + t0 + dur);\n      o.connect(g); g.connect(audioCtx.destination);\n      o.start(now + t0); o.stop(now + t0 + dur + 0.02);\n    }\n\n    if (kind === "select") {\n      tone(330, 0, 0.14, "triangle", 0.08);\n      tone(440, 0.06, 0.22, "sine", 0.07);\n    } else if (kind === "lock") {\n      tone(196, 0, 0.35, "sawtooth", 0.06);\n      tone(293.66, 0.05, 0.35, "triangle", 0.08);\n    } else if (kind === "correct") {\n      tone(523.25, 0, 0.14, "triangle", 0.09);\n      tone(659.25, 0.10, 0.14, "triangle", 0.09);\n      tone(783.99, 0.20, 0.18, "triangle", 0.10);\n      tone(1046.5, 0.32, 0.42, "sine", 0.11);\n    } else if (kind === "wrong") {\n      tone(220, 0, 0.25, "sawtooth", 0.08);\n      tone(155.56, 0.18, 0.50, "sawtooth", 0.09);\n    } else if (kind === "lifeline") {\n      tone(587.33, 0, 0.10, "sine", 0.08);\n      tone(880.0, 0.10, 0.22, "sine", 0.08);\n    }\n  }\n\n  // ============================================================================\n  // Game State\n  // ============================================================================\n  const state = {\n    mode: "human",\n    stage: 0,\n    gameOver: false,\n    used5050: false,\n    usedPhone: false,\n    usedPoll: false,\n    alwaysShowSpoiler: false,\n    selectedIdx: -1,\n    lockedIn: false,\n    reinforcedThisQ: false,\n    eliminatedIndices: [],\n    currentQ: null,\n    usedTitles: [],\n    reinforcedBoosts: {},\n    botAutoRunning: false,\n    botTimer: null,\n    botTotalAnswered: 0,\n    botTotalCorrect: 0,\n    loadingQuestion: false\n  };\n\n  function currentSafePrize() {\n    if (state.stage >= 10) return SAFE_HAVENS[9];\n    if (state.stage >= 5) return SAFE_HAVENS[4];\n    return "$0";\n  }\n\n  function currentWalkAwayPrize() {\n    return state.stage === 0 ? "$0" : PRIZE_LADDER[state.stage - 1];\n  }\n\n  // ============================================================================\n  // In-Browser FastQuizBot Telemetry Simulator (Canvas Preview / Offline Fallback)\n  // ============================================================================\n  function buildSimulatedQuestion(stageIdx) {\n    const targetTier = stageIdx + 1;\n    let cands = ENWIKI_BANK.filter(function(q) { return state.usedTitles.indexOf(q.ans) < 0; });\n    if (cands.length === 0) { state.usedTitles = []; cands = ENWIKI_BANK.slice(); }\n    cands.sort(function(a, b) { return Math.abs(a.tier - targetTier) - Math.abs(b.tier - targetTier); });\n    const picked = cands[Math.floor(Math.random() * Math.min(2, cands.length))];\n    state.usedTitles.push(picked.ans);\n\n    const opts = [picked.ans].concat(picked.dist);\n    for (let i = opts.length - 1; i > 0; i--) {\n      const j = Math.floor(Math.random() * (i + 1));\n      const t = opts[i]; opts[i] = opts[j]; opts[j] = t;\n    }\n    const ansIdx = opts.indexOf(picked.ans);\n\n    const stop = new Set(["is","a","an","the","of","by","which","such","as","most","and","to","into","their","from","in","more","than","that","all","other","was","he","she","for","with","on","its","are","or","at","has","were","been","who"]);\n    const cutWords = picked.en.replace(/[^a-zA-Z0-9\\s]/g, " ").split(/\\s+/).filter(function(w) {\n      return w.length > 1 && !stop.has(w.toLowerCase());\n    });\n\n    const difficultyNoise = stageIdx * 0.015;\n    const boost = state.reinforcedBoosts[picked.ans] ? 0.14 : 0.0;\n    const rawMetrics = opts.map(function(name, idx) {\n      const isTruth = (idx === ansIdx);\n      const base = isTruth\n        ? Math.min(0.98, 0.89 - difficultyNoise * 0.42 + boost)\n        : (0.15 + Math.random() * (0.24 + difficultyNoise));\n      return {\n        name: name,\n        idx: idx,\n        bow: Math.max(0.02, Math.min(0.99, base + (Math.random() - 0.5) * 0.10)),\n        jac: Math.max(0.01, Math.min(0.98, base * 0.85 + (Math.random() - 0.5) * 0.11)),\n        ord: Math.max(0.01, Math.min(0.98, base * 0.79 + (Math.random() - 0.5) * 0.11)),\n        bm25: Math.max(0.02, Math.min(0.99, base * 0.94 + (Math.random() - 0.5) * 0.09)),\n        cross: Math.max(0.01, Math.min(0.995, (isTruth ? (0.93 + boost * 0.5) : 0.14) + (Math.random() - 0.5) * (0.12 + difficultyNoise)))\n      };\n    });\n\n    ["bow", "jac", "ord", "bm25", "cross"].forEach(function(k) {\n      const vals = rawMetrics.map(function(m) { return m[k]; });\n      const mi = Math.min.apply(null, vals), ma = Math.max.apply(null, vals);\n      rawMetrics.forEach(function(m) {\n        m["n_" + k] = (ma === mi) ? 0.0 : (m[k] - mi) / (ma - mi);\n      });\n    });\n\n    const sz = Number(Math.max(0.24, Math.min(0.86, 0.77 - stageIdx * 0.025 + boost + (Math.random() - 0.5) * 0.07)).toFixed(3));\n    const rrfState = sz < 0.30 ? "Flat" : "BoW";\n    const rrfWeights = sz < 0.30 ? [1.0, 1.0, 1.0, 1.0, 1.0] : [10.0, 0.1, 0.1, 0.1, 0.1];\n\n    // Exact apply_rrf(k=60) across the 4 choices\n    const metricKeys = ["bow", "jac", "ord", "bm25", "cross"];\n    const rrfMap = {};\n    rawMetrics.forEach(function(m) { rrfMap[m.idx] = 0.0; });\n    metricKeys.forEach(function(mk, wi) {\n      const ranked = rawMetrics.slice().sort(function(a, b) { return b[mk] - a[mk]; });\n      ranked.forEach(function(item, rIdx) {\n        rrfMap[item.idx] += rrfWeights[wi] * (1.0 / (60.0 + rIdx + 1.0));\n      });\n    });\n\n    rawMetrics.forEach(function(m) {\n      const logit = -2.45 + 1.45 * m.n_bow + 0.75 * m.n_jac + 0.65 * m.n_ord + 1.15 * m.n_bm25 + 2.18 * m.n_cross;\n      m.nnProb = 1.0 / (1.0 + Math.exp(-logit));\n      m.rrfScore = rrfMap[m.idx];\n    });\n\n    const sortedByNn = rawMetrics.slice().sort(function(a, b) { return b.nnProb - a.nnProb; });\n    const botPickIdx = sortedByNn[0].idx;\n    const evalGrade = sz < 0.30 ? "F" : (sz < 0.45 ? "C" : (sz < 0.60 ? "A" : "S"));\n\n    return {\n      questionEn: picked.en,\n      questionJa: picked.ja,\n      choices: opts,\n      answerIdx: ansIdx,\n      tierLabel: "Stage " + (stageIdx + 1) + " • DBpedia: " + picked.type,\n      wikiUrl: "https://en.wikipedia.org/wiki/" + encodeURIComponent(picked.ans.replace(/ /g, "_")),\n      telemetry: {\n        botPickIdx: botPickIdx,\n        botPickWord: opts[botPickIdx],\n        decisionMode: sortedByNn[0].nnProb >= 0.5 ? ("StackingNN(" + rrfState + ")") : "Greedy",\n        sz: sz,\n        evalGrade: evalGrade,\n        rrfMode: rrfState === "Flat" ? "Flat [1,1,1,1,1]" : "BoW [10,0.1..]",\n        step2Status: "Quiz • " + (sz < 0.05 ? "Step2 Search" : "1-Step Direct"),\n        hintWord: (cutWords[0] || "-") + " (hit=1)",\n        cutEn: cutWords.join(" "),\n        openRecall: [picked.ans].concat(picked.dist.slice(0, 2)).join(" › ") + " | CSR: " + picked.edges.join(", "),\n        candidates: rawMetrics\n      }\n    };\n  }\n\n  // ============================================================================\n  // UI Rendering\n  // ============================================================================\n  function renderMoneyLadder() {\n    const box = document.getElementById("moneyLadderList");\n    box.innerHTML = "";\n    for (let i = 14; i >= 0; i--) {\n      const row = document.createElement("div");\n      const isCurrent = (i === state.stage && !state.gameOver);\n      const isPassed  = (i < state.stage);\n      const isHaven   = (i === 4 || i === 9 || i === 14);\n      let cls = "px-2 py-0.5 rounded flex items-center justify-between ";\n      if (isCurrent) cls += "bg-amber-400 text-slate-950 font-black";\n      else if (isPassed) cls += "text-emerald-400 font-semibold";\n      else if (isHaven) cls += "text-slate-100 font-bold";\n      else cls += "text-amber-200/75";\n      row.className = cls;\n      row.innerHTML = \'<span>\' + (i + 1) + \'</span><span>\' + (isCurrent ? "◆ " : "") + PRIZE_LADDER[i] + \'</span>\';\n      box.appendChild(row);\n    }\n  }\n\n  function renderTelemetryHUD() {\n    const q = state.currentQ;\n    if (!q) return;\n    const t = q.telemetry;\n    const showUnmasked = (state.mode === "bot") || state.lockedIn || state.alwaysShowSpoiler;\n\n    document.getElementById("hudMaskedNotice").classList.toggle("hidden", showUnmasked);\n\n    document.getElementById("hudWikiLink").href = showUnmasked ? q.wikiUrl : "https://en.wikipedia.org";\n    document.getElementById("hudWikiLink").textContent = showUnmasked ? ("enwiki: " + q.choices[q.answerIdx] + " ↗") : "en.wikipedia.org ↗";\n\n    const gradeEl = document.getElementById("hudEvalGradeBadge");\n    const gradeColors = {\n      S: "text-amber-300 border-amber-400/60",\n      A: "text-emerald-300 border-emerald-400/60",\n      C: "text-sky-300 border-sky-400/60",\n      F: "text-rose-300 border-rose-400/60"\n    };\n    gradeEl.textContent = "Eval: " + t.evalGrade;\n    gradeEl.className = "px-2.5 py-0.5 rounded-full bg-slate-900 border text-xs font-black mono " + (gradeColors[t.evalGrade] || "text-slate-200");\n\n    const letter = ["A", "B", "C", "D"][t.botPickIdx] || "?";\n    document.getElementById("hudBotPick").textContent = showUnmasked ? (letter + ": " + t.botPickWord) : "🔒 Locked ([👁️ HUD] to peek)";\n    document.getElementById("hudDecisionMode").textContent = t.decisionMode;\n    document.getElementById("hudConfidenceVal").textContent = Number(t.sz).toFixed(3);\n    document.getElementById("hudRrfWeightMode").textContent = t.rrfMode;\n    document.getElementById("hudBotAccuracy").textContent = state.botTotalCorrect + " / " + state.botTotalAnswered;\n    document.getElementById("hudStep2Status").textContent = t.step2Status;\n    document.getElementById("hudHintWord").textContent = "hint: " + t.hintWord;\n    document.getElementById("hudOpenRecallText").textContent = showUnmasked\n      ? ("Recall: " + t.openRecall)\n      : "Recall: [Masked until Final Answer — Bot confidence Distribution shown above]";\n    document.getElementById("hudCutTokensText").textContent = "Cut_en: " + t.cutEn;\n\n    // In masked mode, sort by NN prob anonymously (Rank #1..#4) so A/B/C/D order isn\'t leaked!\n    const displayList = showUnmasked\n      ? t.candidates.map(function(c, i) { return { c: c, label: ["A","B","C","D"][i] + ":" + c.name, isPick: i === t.botPickIdx, isTruth: state.lockedIn && i === q.answerIdx }; })\n      : t.candidates.slice().sort(function(a, b) { return b.nnProb - a.nnProb; }).map(function(c, r) { return { c: c, label: "Cand #" + (r + 1) + " [🔒]", isPick: r === 0, isTruth: false }; });\n\n    const barsEl = document.getElementById("hudChoiceBars");\n    barsEl.innerHTML = "";\n    displayList.forEach(function(item) {\n      const c = item.c;\n      const pct = (c.nnProb * 100).toFixed(1);\n      const rrfStr = (c.rrfScore !== undefined) ? c.rrfScore.toFixed(3) : "-";\n      const barColor = item.isTruth ? "bg-emerald-400" : (item.isPick ? "bg-amber-400" : "bg-sky-500");\n      const d = document.createElement("div");\n      d.className = "flex items-center gap-1.5 text-[10px] mono";\n      d.innerHTML =\n        \'<span class="w-28 truncate \' + (item.isPick ? \'text-amber-300 font-bold\' : \'text-slate-300\') + \'">\' + item.label + \'</span>\' +\n        \'<div class="flex-1 h-2 bg-slate-800 rounded-full overflow-hidden"><div class="h-full \' + barColor + \'" style="width:\' + Math.max(2, Number(pct)) + \'%"></div></div>\' +\n        \'<span class="w-24 text-right \' + (item.isPick ? \'text-amber-300 font-bold\' : \'text-slate-400\') + \'">\' + pct + \'%|\' + rrfStr + \'</span>\';\n      barsEl.appendChild(d);\n    });\n\n    const tbody = document.getElementById("hudFeatureTableBody");\n    tbody.innerHTML = "";\n    displayList.forEach(function(item) {\n      const c = item.c;\n      const tr = document.createElement("tr");\n      tr.className = item.isPick\n        ? "bg-amber-500/10 text-amber-200 font-bold border-b border-slate-800"\n        : "text-slate-300 border-b border-slate-900";\n      tr.innerHTML =\n        \'<td class="py-1 pr-1 truncate max-w-[105px]">\' + item.label + \'</td>\' +\n        \'<td class="py-1 px-1 text-right">\' + Number(c.n_bow).toFixed(2) + \'</td>\' +\n        \'<td class="py-1 px-1 text-right">\' + Number(c.n_jac).toFixed(2) + \'</td>\' +\n        \'<td class="py-1 px-1 text-right">\' + Number(c.n_ord).toFixed(2) + \'</td>\' +\n        \'<td class="py-1 px-1 text-right">\' + Number(c.n_bm25).toFixed(2) + \'</td>\' +\n        \'<td class="py-1 pl-1 text-right text-amber-300">\' + Number(c.n_cross).toFixed(2) + \'</td>\';\n      tbody.appendChild(tr);\n    });\n  }\n\n  function renderStageView() {\n    const q = state.currentQ;\n    if (!q) return;\n\n    document.getElementById("stageBadge").textContent = "Q" + (state.stage + 1) + " / 15 • " + PRIZE_LADDER[state.stage];\n    document.getElementById("btnWalkAway").textContent = "💼 Drop Out (" + currentWalkAwayPrize() + ")";\n    document.getElementById("btnWalkAway").disabled = state.lockedIn || state.gameOver || state.stage === 0 || state.loadingQuestion;\n\n    document.getElementById("btnLife5050").disabled = state.used5050 || state.lockedIn || state.gameOver || state.loadingQuestion;\n    document.getElementById("btnLifePhone").disabled = state.usedPhone || state.lockedIn || state.gameOver || state.loadingQuestion;\n    document.getElementById("btnLifePoll").disabled = state.usedPoll || state.lockedIn || state.gameOver || state.loadingQuestion;\n\n    document.getElementById("difficultyTierLabel").textContent = q.tierLabel;\n    document.getElementById("questionEnText").textContent = q.questionEn;\n    document.getElementById("questionJaSub").textContent = q.questionJa ? ("🇯🇵 参考和訳: " + q.questionJa) : "";\n\n    const showConf = (state.mode === "bot") || state.lockedIn || state.alwaysShowSpoiler;\n    for (let i = 0; i < 4; i++) {\n      const btn = document.getElementById("choiceBtn_" + i);\n      document.getElementById("choiceTxt_" + i).textContent = q.choices[i];\n      const cProb = q.telemetry.candidates[i] ? (q.telemetry.candidates[i].nnProb * 100).toFixed(0) + "%" : "";\n      document.getElementById("choiceConf_" + i).textContent = showConf ? ("NN " + cProb) : "";\n\n      let cls = "hex-choice rounded-xl px-4 py-3 text-left flex items-center justify-between gap-2";\n      if (state.eliminatedIndices.indexOf(i) >= 0) cls += " eliminated-5050";\n      if (!state.lockedIn && state.selectedIdx === i) cls += " selected-pending";\n      if (state.lockedIn) {\n        if (i === q.answerIdx) cls += " locked-correct";\n        else if (i === state.selectedIdx && state.selectedIdx !== q.answerIdx) cls += " locked-wrong";\n      }\n      btn.className = cls;\n      btn.disabled = state.lockedIn || state.gameOver || state.mode === "bot" || state.eliminatedIndices.indexOf(i) >= 0 || state.loadingQuestion;\n    }\n\n    const botCtrl = document.getElementById("botPlayControls");\n    botCtrl.classList.toggle("hidden", state.mode !== "bot");\n    botCtrl.classList.toggle("flex", state.mode === "bot");\n\n    const showReinforce = state.lockedIn && !state.reinforcedThisQ && (q.telemetry.botPickIdx !== q.answerIdx || state.selectedIdx !== q.answerIdx);\n    document.getElementById("btnReinforceWA").classList.toggle("hidden", !showReinforce);\n    document.getElementById("btnConfirmFinal").classList.toggle("hidden", state.mode !== "human" || state.selectedIdx < 0 || state.lockedIn || state.gameOver);\n    document.getElementById("btnCancelFinal").classList.toggle("hidden", state.mode !== "human" || state.selectedIdx < 0 || state.lockedIn || state.gameOver);\n    document.getElementById("btnNextStage").classList.toggle("hidden", !state.lockedIn || state.gameOver);\n\n    renderMoneyLadder();\n    renderTelemetryHUD();\n  }\n\n  // ============================================================================\n  // Game Flow & Lifelines\n  // ============================================================================\n  async function loadStageQuestion(stageIdx) {\n    state.selectedIdx = -1;\n    state.lockedIn = false;\n    state.reinforcedThisQ = false;\n    state.eliminatedIndices = [];\n    state.loadingQuestion = true;\n    document.getElementById("lifelineResultBox").classList.add("hidden");\n\n    if (IS_PY_SERVER) {\n      document.getElementById("hostHeadline").textContent = "⏳ Fetching live enwiki question & running FastQuizBot 5-Brain inference...";\n    }\n\n    let serverQ = await fetchServerQuestion(stageIdx);\n    state.currentQ = serverQ || buildSimulatedQuestion(stageIdx);\n    state.loadingQuestion = false;\n\n    if (state.mode === "human") {\n      document.getElementById("hostHeadline").textContent = "For " + PRIZE_LADDER[stageIdx] + " — Question #" + (stageIdx + 1) + " from English Wikipedia!";\n      document.getElementById("hostSubtext").textContent = "Choose A, B, C, or D, or use a QuizBot Lifeline above.";\n      document.getElementById("finalAnswerPrompt").textContent = "Select an option (A–D) to challenge " + PRIZE_LADDER[stageIdx] + ".";\n    } else {\n      document.getElementById("hostHeadline").textContent = "🤖 FastQuizBot is analyzing Stage #" + (stageIdx + 1) + " (" + PRIZE_LADDER[stageIdx] + ")...";\n      document.getElementById("hostSubtext").textContent = "Evaluating CSR BoW, Jaccard, Word Order, BM25 & Cross-Encoder...";\n      document.getElementById("finalAnswerPrompt").textContent = "QuizBot Pick: " + ["A","B","C","D"][state.currentQ.telemetry.botPickIdx] + " (" + state.currentQ.telemetry.botPickWord + ")";\n    }\n    renderStageView();\n  }\n\n  function startNewRun() {\n    stopBotAuto();\n    state.stage = 0;\n    state.gameOver = false;\n    state.used5050 = false;\n    state.usedPhone = false;\n    state.usedPoll = false;\n    loadStageQuestion(0);\n  }\n\n  function resolveLockedChoice(chosenIdx) {\n    state.selectedIdx = chosenIdx;\n    state.lockedIn = true;\n    playShowSfx("lock");\n\n    const q = state.currentQ;\n    const isCorrect = (chosenIdx === q.answerIdx);\n\n    if (state.mode === "bot") {\n      state.botTotalAnswered++;\n      if (isCorrect) state.botTotalCorrect++;\n    }\n\n    if (isCorrect) {\n      playShowSfx("correct");\n      if (state.stage === 14) {\n        state.gameOver = true;\n        document.getElementById("hostHeadline").textContent = "🎉 MILLIONAIRE!! $1,000,000 CLEARED!!";\n        document.getElementById("hostSubtext").textContent = (state.mode === "bot" ? "FastQuizBot" : "You") + " conquered all 15 English Wikipedia stages!";\n        document.getElementById("finalAnswerPrompt").textContent = "🏆 Grand Prize Won: $1,000,000! Click [↻ New $1M Run] to play again.";\n        stopBotAuto();\n      } else {\n        document.getElementById("hostHeadline").textContent = "✅ CORRECT! (" + q.choices[q.answerIdx] + ") — Won " + PRIZE_LADDER[state.stage] + "!";\n        document.getElementById("hostSubtext").textContent = "Inspect FastQuizBot\'s 5-Brain breakdown on the right!";\n        document.getElementById("finalAnswerPrompt").textContent = "Ready for Stage #" + (state.stage + 2) + " (" + PRIZE_LADDER[state.stage + 1] + ").";\n      }\n    } else {\n      playShowSfx("wrong");\n      state.gameOver = true;\n      const prize = currentSafePrize();\n      document.getElementById("hostHeadline").textContent = "❌ WRONG! Correct enwiki title: [" + ["A","B","C","D"][q.answerIdx] + ": " + q.choices[q.answerIdx] + "]";\n      document.getElementById("hostSubtext").textContent = "Guaranteed Take-Home Prize: " + prize + " • Use [🧠 Reinforce] below to teach QuizBot!";\n      document.getElementById("finalAnswerPrompt").textContent = "Game Over — Take-Home Prize: " + prize + ".";\n      stopBotAuto();\n    }\n    renderStageView();\n  }\n\n  async function executeBotStep() {\n    if (state.loadingQuestion) return;\n    if (state.gameOver) {\n      startNewRun();\n      return;\n    }\n    if (state.lockedIn) {\n      state.stage++;\n      await loadStageQuestion(state.stage);\n      return;\n    }\n    const q = state.currentQ;\n    if (!q) return;\n\n    // Strategic Lifeline usage by FastQuizBot when confidence is modest\n    if (!state.used5050 && q.telemetry.sz < 0.46) {\n      trigger5050();\n    }\n    if (!state.usedPoll && state.stage >= 9 && q.telemetry.sz < 0.55) {\n      triggerAudiencePoll();\n    }\n\n    let bestIdx = q.telemetry.botPickIdx;\n    let bestProb = -1;\n    q.telemetry.candidates.forEach(function(c) {\n      if (state.eliminatedIndices.indexOf(c.idx) < 0 && c.nnProb > bestProb) {\n        bestProb = c.nnProb;\n        bestIdx = c.idx;\n      }\n    });\n    resolveLockedChoice(bestIdx);\n  }\n\n  function stopBotAuto() {\n    state.botAutoRunning = false;\n    if (state.botTimer) { clearInterval(state.botTimer); state.botTimer = null; }\n    document.getElementById("btnBotAutoToggle").textContent = "▶ Auto-Run Bot";\n  }\n\n  function toggleBotAuto() {\n    if (state.botAutoRunning) {\n      stopBotAuto();\n      return;\n    }\n    if (state.gameOver) startNewRun();\n    state.botAutoRunning = true;\n    document.getElementById("btnBotAutoToggle").textContent = "⏸ Pause Bot";\n    state.botTimer = setInterval(function() {\n      if (state.gameOver) { stopBotAuto(); return; }\n      executeBotStep();\n    }, 1250);\n  }\n\n  function trigger5050() {\n    if (state.used5050 || state.lockedIn || state.gameOver || !state.currentQ) return;\n    state.used5050 = true;\n    playShowSfx("lifeline");\n    const wrongs = [0, 1, 2, 3].filter(function(i) { return i !== state.currentQ.answerIdx; });\n    wrongs.sort(function() { return Math.random() - 0.5; });\n    state.eliminatedIndices = [wrongs[0], wrongs[1]];\n    if (state.eliminatedIndices.indexOf(state.selectedIdx) >= 0) state.selectedIdx = -1;\n    const box = document.getElementById("lifelineResultBox");\n    box.classList.remove("hidden");\n    box.textContent = "✂️ [50:50 Lifeline] Removed two incorrect options: " +\n      state.eliminatedIndices.map(function(i){ return ["A","B","C","D"][i]; }).join(" & ") + "!";\n    renderStageView();\n  }\n\n  function triggerPhoneBot() {\n    if (state.usedPhone || state.lockedIn || state.gameOver || !state.currentQ) return;\n    state.usedPhone = true;\n    playShowSfx("lifeline");\n    const t = state.currentQ.telemetry;\n    const avail = t.candidates.filter(function(c) { return state.eliminatedIndices.indexOf(c.idx) < 0; });\n    avail.sort(function(a, b) { return b.nnProb - a.nnProb; });\n    const top = avail[0];\n    const box = document.getElementById("lifelineResultBox");\n    box.classList.remove("hidden");\n    box.innerHTML = \'📞 <strong>[Ask FastQuizBot]:</strong> "My enwiki CSR graph &amp; Cross-Encoder point to <strong>\' +\n      ["A","B","C","D"][top.idx] + \': \' + top.name + \'</strong> (StackingNN=\' + (top.nnProb * 100).toFixed(1) + \'%, Wilson sz=\' + t.sz + \', Eval=\' + t.evalGrade + \')!"\';\n    renderStageView();\n  }\n\n  function triggerAudiencePoll() {\n    if (state.usedPoll || state.lockedIn || state.gameOver || !state.currentQ) return;\n    state.usedPoll = true;\n    playShowSfx("lifeline");\n    const t = state.currentQ.telemetry;\n    let sum = 0;\n    const weights = t.candidates.map(function(c) {\n      if (state.eliminatedIndices.indexOf(c.idx) >= 0) return 0;\n      const w = c.nnProb + 0.05;\n      sum += w;\n      return w;\n    });\n    const parts = weights.map(function(w, i) {\n      const pct = sum > 0 ? Math.round((w / sum) * 100) : 0;\n      return ["A","B","C","D"][i] + ": " + pct + "%";\n    });\n    const box = document.getElementById("lifelineResultBox");\n    box.classList.remove("hidden");\n    box.innerHTML = \'📊 <strong>[5-Brain Ensemble Poll (BoW+Jac+Ord+BM25+Cross)]:</strong> \' + parts.join(" &nbsp;|&nbsp; ");\n    renderStageView();\n  }\n\n  async function triggerReinforce() {\n    const q = state.currentQ;\n    if (!q || state.reinforcedThisQ) return;\n    state.reinforcedThisQ = true;\n    const truth = q.choices[q.answerIdx];\n    state.reinforcedBoosts[truth] = true;\n    playShowSfx("lifeline");\n    const res = await sendReinforceToServer(q.questionEn, truth);\n    const msg = (res && res.message)\n      ? res.message\n      : ("Reinforced \'" + truth + "\' (+4 delta edge weights updated for future rounds).");\n    document.getElementById("finalAnswerPrompt").textContent = "🧠 " + msg;\n    renderStageView();\n  }\n\n  // ============================================================================\n  // Event Listeners\n  // ============================================================================\n  window.onload = function() {\n    fetchServerStatus();\n\n    document.getElementById("btnModeHuman").addEventListener("click", function() {\n      stopBotAuto();\n      state.mode = "human";\n      document.getElementById("btnModeHuman").className = "px-3 py-1 rounded-lg text-xs font-extrabold bg-amber-400 text-slate-950 transition";\n      document.getElementById("btnModeBot").className = "px-3 py-1 rounded-lg text-xs font-semibold text-slate-300 hover:text-white transition";\n      startNewRun();\n    });\n\n    document.getElementById("btnModeBot").addEventListener("click", function() {\n      stopBotAuto();\n      state.mode = "bot";\n      document.getElementById("btnModeBot").className = "px-3 py-1 rounded-lg text-xs font-extrabold bg-amber-400 text-slate-950 transition";\n      document.getElementById("btnModeHuman").className = "px-3 py-1 rounded-lg text-xs font-semibold text-slate-300 hover:text-white transition";\n      startNewRun();\n    });\n\n    document.getElementById("btnToggleSpoiler").addEventListener("click", function(e) {\n      state.alwaysShowSpoiler = !state.alwaysShowSpoiler;\n      e.currentTarget.textContent = state.alwaysShowSpoiler ? "👁️ HUD: ALWAYS ON" : "👁️ HUD: After Lock";\n      renderStageView();\n    });\n\n    document.getElementById("btnToggleSound").addEventListener("click", function(e) {\n      soundOn = !soundOn;\n      e.currentTarget.textContent = soundOn ? "🔊 SFX: ON" : "🔇 SFX: OFF";\n    });\n\n    document.getElementById("btnNewShow").addEventListener("click", startNewRun);\n\n    [0, 1, 2, 3].forEach(function(idx) {\n      document.getElementById("choiceBtn_" + idx).addEventListener("click", function() {\n        if (state.mode !== "human" || state.lockedIn || state.gameOver || state.loadingQuestion) return;\n        state.selectedIdx = idx;\n        playShowSfx("select");\n        document.getElementById("finalAnswerPrompt").textContent =\n          "Lock in [" + ["A","B","C","D"][idx] + ": " + state.currentQ.choices[idx] + "] — Final Answer?";\n        renderStageView();\n      });\n    });\n\n    document.getElementById("btnConfirmFinal").addEventListener("click", function() {\n      if (state.selectedIdx >= 0 && !state.lockedIn) resolveLockedChoice(state.selectedIdx);\n    });\n    document.getElementById("btnCancelFinal").addEventListener("click", function() {\n      state.selectedIdx = -1;\n      document.getElementById("finalAnswerPrompt").textContent = "Selection cleared. Choose A, B, C, or D.";\n      renderStageView();\n    });\n    document.getElementById("btnNextStage").addEventListener("click", function() {\n      if (state.lockedIn && !state.gameOver) {\n        state.stage++;\n        loadStageQuestion(state.stage);\n      }\n    });\n    document.getElementById("btnReinforceWA").addEventListener("click", triggerReinforce);\n\n    document.getElementById("btnWalkAway").addEventListener("click", function() {\n      if (state.lockedIn || state.gameOver || state.stage === 0) return;\n      state.gameOver = true;\n      state.lockedIn = true;\n      const prize = currentWalkAwayPrize();\n      document.getElementById("hostHeadline").textContent = "💼 Smart Walk-Away! You take home " + prize + "!";\n      document.getElementById("hostSubtext").textContent = "Correct enwiki answer was [" + ["A","B","C","D"][state.currentQ.answerIdx] + ": " + state.currentQ.choices[state.currentQ.answerIdx] + "].";\n      document.getElementById("finalAnswerPrompt").textContent = "Walked away with " + prize + ". Click [↻ New $1M Run] to play again.";\n      renderStageView();\n    });\n\n    document.getElementById("btnLife5050").addEventListener("click", trigger5050);\n    document.getElementById("btnLifePhone").addEventListener("click", triggerPhoneBot);\n    document.getElementById("btnLifePoll").addEventListener("click", triggerAudiencePoll);\n\n    document.getElementById("btnBotAutoToggle").addEventListener("click", toggleBotAuto);\n    document.getElementById("btnBotStepOnce").addEventListener("click", executeBotStep);\n\n    startNewRun();\n  };\n})();\n</script>\n</body>\n</html>\n'


def make_http_handler(engine: FastQuizBotEngine, generator: EnwikiMillionaireGenerator):
    class MillionaireHTTPHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass  # Keep console clean

        def _send_json(self, obj: dict, status: int = 200):
            payload = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                ext_html = os.path.join(engine.data_dir, "millionaire_frontend.html")
                if os.path.exists(ext_html):
                    with open(ext_html, "rb") as f:
                        body = f.read()
                else:
                    body = EMBEDDED_FRONTEND_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if parsed.path == "/api/status":
                mode_label = (
                    "Full enwiki CSR"
                    + ("+C++" if engine.cpp_loaded else "+PyCSR")
                    + ("+MiniLM" if engine.cross_model is not None else "")
                ) if engine.full_corpus_loaded else "enwiki Lite Engine"
                self._send_json({
                    "ok": True,
                    "full_corpus": engine.full_corpus_loaded,
                    "cpp_loaded": engine.cpp_loaded,
                    "cross_loaded": engine.cross_model is not None,
                    "engine_label": mode_label,
                    "words": engine.counter,
                    "docs": len(engine.meta) if engine.meta else len(ENWIKI_OFFLINE_BANK),
                    "params": len(engine.w_data) + len(engine.delta_weights),
                })
                return

            if parsed.path == "/api/question":
                qs = urllib.parse.parse_qs(parsed.query)
                stage = max(0, min(14, int(qs.get("stage", ["0"])[0])))
                excl_raw = qs.get("exclude", [""])[0]
                excl = {x.strip() for x in excl_raw.split("|") if x.strip()}
                q_obj = generator.generate_stage_question(stage, exclude_titles=excl)
                self._send_json(q_obj)
                return

            self.send_error(404, "Not Found")

        def do_POST(self):
            parsed = urllib.parse.urlparse(self.path)
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
            data = json.loads(raw_body or "{}")

            if parsed.path == "/api/solve":
                quiz_text = str(data.get("quiz_text", ""))
                choices = list(data.get("choices", []))
                if len(choices) != 4:
                    self._send_json({"error": "Exactly 4 choices required"}, status=400)
                    return
                telemetry = engine.evaluate_millionaire_question(quiz_text, choices)
                self._send_json({"ok": True, "telemetry": telemetry})
                return

            if parsed.path == "/api/reinforce":
                quiz_text = str(data.get("quiz_text", ""))
                truth_word = str(data.get("truth_word", ""))
                if not quiz_text or not truth_word:
                    self._send_json({"error": "quiz_text and truth_word required"}, status=400)
                    return
                msg = engine.reinforce_learning(quiz_text, truth_word)
                self._send_json({"ok": True, "message": msg})
                return

            self.send_error(404, "Not Found")

    return MillionaireHTTPHandler


# ==============================================================================
# Classic Interactive CLI Mode (`--cli`)
# ==============================================================================
def run_classic_cli(engine: FastQuizBotEngine):
    print("==================================================================")
    print(" FastQuizBot Classic CLI Mode (enwiki 4-Choice Millionaire Ready)")
    print("==================================================================")
    while True:
        try:
            q = input("\nInput English Quiz (or 'exit' to quit): ").strip()
        except EOFError:
            break
        if not q or q.lower() == "exit":
            break
        choices = []
        for label in ("A", "B", "C", "D"):
            c = input(f"Choice {label}: ").strip()
            choices.append(c)
        tel = engine.evaluate_millionaire_question(q, choices)
        pick_letter = ["A", "B", "C", "D"][tel["botPickIdx"]]
        print(f"\n>>> Bot Final Answer: {pick_letter}: {tel['botPickWord']}")
        print(f"    Decision={tel['decisionMode']} | Wilson sz={tel['sz']} | Eval={tel['evalGrade']} | {tel['rrfMode']}")
        for idx, c in enumerate(tel["candidates"]):
            print(
                f"    [{['A','B','C','D'][idx]}] {c['name']:<28} "
                f"NN={c['nnProb']*100:5.1f}% | RRF={c['rrfScore']:.4f} | "
                f"BoW={c['n_bow']:.2f} Jac={c['n_jac']:.2f} Ord={c['n_ord']:.2f} BM25={c['n_bm25']:.2f} Cross={c['n_cross']:.2f}"
            )


# ==============================================================================
# Automated Self-Test (`--selftest`): Verifies CSR Mmap + NN + Reinforce + HTTP
# ==============================================================================
def run_selftest() -> int:
    print("[SelfTest] 1. Testing synthetic miniature enwiki CSR mmap corpus + MinimalStackingNN...")
    tmp_dir = tempfile.mkdtemp(prefix="fqb_test_")
    try:
        # Build miniature CSR graph with enwiki entities & query tokens
        vocab = [
            "DUMMY0", "Jupiter", "Saturn", "Neptune", "Venus",
            "fifth", "planet", "Solar", "giant", "Photosynthesis", "plants", "sunlight"
        ]
        train_lines = [f"{w}@{i}" for i, w in enumerate(vocab) if i > 0]
        num_lines = [f"{i}@{w}" for i, w in enumerate(vocab) if i > 0]
        noans_lines = [f"{w}@{20 + i * 5}" for i, w in enumerate(vocab) if i > 0]

        with open(os.path.join(tmp_dir, "metadata2.txt"), "w", encoding="utf-8") as f:
            f.write("Jupiter Saturn Neptune Venus Photosynthesis\n")
        with open(os.path.join(tmp_dir, "train2.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(train_lines) + "\n")
        with open(os.path.join(tmp_dir, "train_num2.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(num_lines) + "\n")
        with open(os.path.join(tmp_dir, "NoAns2.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(noans_lines) + "\n")
        with open(os.path.join(tmp_dir, "counter2.txt"), "w", encoding="utf-8") as f:
            f.write(f"{len(vocab)}\n")
        with open(os.path.join(tmp_dir, "dbpedia_types.txt"), "w", encoding="utf-8") as f:
            f.write("jupiter@Planet\nsaturn@Planet\nneptune@Planet\nvenus@Planet\n")

        # Adjacency edges: Jupiter(1) <-> fifth(5), planet(6), Solar(7), giant(8) with strong weights
        adj = {i: [] for i in range(len(vocab))}
        for tok_id, wv in [(5, 80), (6, 65), (7, 70), (8, 75)]:
            adj[1].append((tok_id, wv))
            adj[tok_id].append((1, wv))
        adj[2].append((6, 25))
        adj[6].append((2, 25))

        off_arr = array("I", [0])
        ind_arr = array("I")
        w_arr = array("H")
        for node_id in range(len(vocab)):
            edges = sorted(adj[node_id], key=lambda x: x[0])
            for cid, wv in edges:
                ind_arr.append(cid)
                w_arr.append(wv)
            off_arr.append(len(ind_arr))

        with open(os.path.join(tmp_dir, "offsets.bin"), "wb") as f:
            off_arr.tofile(f)
        with open(os.path.join(tmp_dir, "indices.bin"), "wb") as f:
            ind_arr.tofile(f)
        with open(os.path.join(tmp_dir, "w_data.bin"), "wb") as f:
            w_arr.tofile(f)

        eng = FastQuizBotEngine(data_dir=tmp_dir, load_cross_encoder=False)
        assert eng.full_corpus_loaded, "Miniature CSR corpus failed to load!"
        gen = EnwikiMillionaireGenerator(eng, translate_ja=False)

        tel = eng.evaluate_millionaire_question(
            "____ is the fifth planet from the Sun and the largest gas giant in the Solar System.",
            ["Saturn", "Jupiter", "Neptune", "Venus"],
        )
        assert tel["botPickWord"] == "Jupiter", f"Expected Jupiter, got {tel['botPickWord']}"
        assert len(tel["candidates"]) == 4

        msg = eng.reinforce_learning("fifth planet Solar giant", "Jupiter")
        assert "datakun3_diff.txt" in msg

        # 2. Spin up ThreadingHTTPServer and verify /api/status, /api/question, /api/reinforce
        handler = make_http_handler(eng, gen)
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        port = httpd.server_address[1]
        th = threading.Thread(target=httpd.serve_forever, daemon=True)
        th.start()

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/status", timeout=5) as r:
            st = json.loads(r.read().decode("utf-8"))
            assert st["ok"] is True and st["full_corpus"] is True

        for stg in (0, 14):
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/question?stage={stg}", timeout=5) as r:
                qdata = json.loads(r.read().decode("utf-8"))
                assert len(qdata["choices"]) == 4
                assert "en.wikipedia.org" in qdata["wikiUrl"]
                assert "candidates" in qdata["telemetry"]

        httpd.shutdown()
        print("[SelfTest] ALL CHECKS PASSED! (CSR mmap + 5-Brain RRF + StackingNN + Reinforce + HTTP API)")
        return 0
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


# ==============================================================================
# Entry Point
# ==============================================================================
def main():
    parser = argparse.ArgumentParser(description="FastQuizBot — Quiz Millionaire Show & 5-Brain Studio")
    parser.add_argument("--data-dir", default=".", help="Directory containing FastQuizbot data files")
    parser.add_argument("--port", type=int, default=18090, help="HTTP server port (default: 18090)")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open web browser")
    parser.add_argument("--no-cross", action="store_true", help="Skip loading CrossEncoder neural model")
    parser.add_argument("--cli", action="store_true", help="Run interactive terminal CLI mode instead of Web Show")
    parser.add_argument("--selftest", action="store_true", help="Run automated engine & HTTP self-test")
    args = parser.parse_args()

    if args.selftest:
        sys.exit(run_selftest())

    engine = FastQuizBotEngine(data_dir=args.data_dir, load_cross_encoder=not args.no_cross)
    if args.cli:
        run_classic_cli(engine)
        return

    generator = EnwikiMillionaireGenerator(engine, translate_ja=True)
    handler = make_http_handler(engine, generator)
    httpd = ThreadingHTTPServer(("127.0.0.1", args.port), handler)
    url = f"http://127.0.0.1:{args.port}/"

    print("======================================================================")
    print(f"  QUIZ $ MILLIONAIRE — FastQuizBot Studio Running at {url}")
    print("  • Mode 1: Human Challenger (15 Stages, Lifelines, Final Answer)")
    print("  • Mode 2: QuizBot Auto-Player + Live 5-Brain Telemetry HUD")
    print("  • Corpus: Strictly English Wikipedia (enwiki) Only")
    print("  Press Ctrl+C to stop the show server.")
    print("======================================================================")

    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Millionaire Studio server.")
        httpd.shutdown()


if __name__ == "__main__":
    main()
