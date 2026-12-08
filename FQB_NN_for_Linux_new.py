#map[過去単語,今単語]学習+ビームサーチ+強化学習
#source .venv/bin/activate
#venv上でpip install -r requirements.txt
import mmap
from array import array
import sqlite3
import math
import os
import matplotlib.pyplot as plt
import psutil
import Levenshtein
#from googletrans import Translator
from deep_translator import GoogleTranslator
import re
import sys
import random
import warnings
import sympy
from sympy import sympify, Eq, solve
import googlesearch
import requests
from bs4 import BeautifulSoup
from rank_bm25 import BM25Okapi
import string
import difflib
# ==== 変更点: CrossEncoderをインポート ====
from sentence_transformers import CrossEncoder
import torch
import gc
from collections import defaultdict
from bisect import bisect_left
from functools import lru_cache
import nltk
from nltk.corpus import wordnet as wn
import wps_tf
import time
from nltk.tokenize import sent_tokenize
from collections import Counter
from nltk.corpus import stopwords
import ctypes
import platform
import numpy as np

try:
    lib_ext = '.dll' if platform.system() == 'Windows' else '.so'
    lib_path = os.path.abspath(f'./score_calc{lib_ext}')
    cpp_lib = ctypes.CDLL(lib_path)
    cpp_lib.init_deltas.argtypes = [ctypes.c_int32, ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_int32)]
    cpp_lib.init_deltas.restype = None

    cpp_lib.run_quiz_loop.argtypes = [
        ctypes.c_int32, ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_char_p), ctypes.POINTER(ctypes.c_char_p), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32, ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_char_p), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint16),
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32)
    ]
    cpp_lib.run_quiz_loop.restype = None
    CPP_LIB_LOADED = True
except Exception as e:
    print("Failed to load C++ library:", e)
    CPP_LIB_LOADED = False

try:
    nltk.data.find('tokenizers/punkt')
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download('punkt', quiet=True)
    nltk.download('punkt_tab', quiet=True)

strr=""
meta=""

train = dict()
train_num = dict()
datakun = dict()
NoAns = dict()
delta_weights = dict()
dbpedia_types_dict = dict()
query_type_dict = dict()

x_all_list=[]
ans_type={}

# ==== 変更点: 高速・高精度なCross-encoderモデルをロード ====
model = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')

with open("./metadata2.txt") as f:
    for line in f:
        meta=meta+line

meta=meta.split()

print(len(meta))

counter=1
now=[1]
WA=[]
AC_ex=[]
WA_ex=[]

LIMIT_P = 1000000000
PROBLEM = 217
TABOO = 1000000
RARE = 1600
docs = 0
pick = 15

offsets = array('I')
indices = array('I')
w_data = array('H')

current_index = 0 
last_p_id = -1

#translator = Translator()

try:
    STOP_WORDS = set(stopwords.words('english'))
except LookupError:
    nltk.download('stopwords', quiet=True)
    STOP_WORDS = set(stopwords.words('english'))


class MinimalStackingNN:
    def __init__(self, weight_file="nn_weights.txt"):
        with open(weight_file, 'r') as f:
            lines = f.read().strip().split('\n')
        self.W1 = np.zeros((5, 16))
        for i in range(5):
            self.W1[i] = list(map(float, lines[i].strip().split()))
        self.b1 = np.array(list(map(float, lines[5].strip().split())))
        self.W2 = np.array(list(map(float, lines[6].strip().split())))
        self.b2 = float(lines[7].strip())

    def predict(self, features):
        x = np.array(features)
        hidden = np.maximum(0, np.dot(x, self.W1) + self.b1)
        y = np.dot(hidden, self.W2) + self.b2
        y = np.clip(y, -30.0, 30.0)       
        return 1.0 / (1.0 + np.exp(-y))

warnings.simplefilter('ignore')

def filter_quiz_text(quiz_text):
    global NoAns, TABOO
    clean_text = re.sub(r'[^a-zA-Z0-9\s]', ' ', quiz_text)
    raw_words = clean_text.split()
    
    filtered_words = []
    
    for w in raw_words:
        w_lower = w.lower()
        if w_lower in STOP_WORDS:
            continue
        if w_lower not in ("water", "1"):
            if NoAns.get(w, 0) > TABOO or NoAns.get(w_lower, 0) > TABOO:
                continue
        if w_lower == "oconahua":
            continue
        filtered_words.append(w)
    return " ".join(filtered_words)

def load_diff_weights():
    global delta_weights
    if not os.path.exists('datakun3_diff.txt'):
        return
        
    try:
        le=0
        with open('datakun3_diff.txt', 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split(',')
                if len(parts) == 3:
                    p_id = int(parts[0])
                    c_id = int(parts[1])
                    weight_val = int(parts[2].replace('+', ''))
                    delta_weights[(p_id, c_id)] = delta_weights.get((p_id, c_id), 0) + weight_val
                    le+=1
                    if le % 100000 == 0:
                        print("idx="+str(le+len(w_data))+"/"+str(LIMIT_P))
                    
        print(f"datakun3_diff.txt loaded: {len(delta_weights)} diff weights restored.")
    except Exception as e:
        print("datakun3_diff.txt load error:", e)

def wilson_lower(k: float, n: float, z: float = 1.0) -> float:
    if n <= 0:
        return 0.0
    p = k / n
    denom = 1.0 + (z*z)/n
    center = p + (z*z)/(2.0*n)
    margin = z * math.sqrt((p*(1.0-p))/n + (z*z)/(4.0*n*n))
    return (center - margin) / denom

def is_same_word(s1, s2):
    s1, s2 = s1.lower(), s2.lower()
    
    if s1 == s2:
        return True
        
    len_s1, len_s2 = len(s1), len(s2)
    if abs(len_s1 - len_s2) > 1:
        return False
    if min(len_s1, len_s2) <= 3:
        return False
    if s1[0] != s2[0]:
        return False
    dist = Levenshtein.distance(s1, s2)
    
    return dist <= 1

def is_new_word_in_quiz_ignore_case(quiz_xxx: list, word: str) -> bool:
    new_word = re.sub(r'\(.*?\)', '', word).strip().lower()
    
    if not new_word:
        return False
    return new_word in quiz_xxx

def get_ansi(tk):

    ret=""
    if len(tk)>0:
        for i in range(len(tk)):
            if tk[len(tk)-i-1]=="/":
                break
            ret+=tk[len(tk)-i-1]
    fret=""
    if len(ret)>0:
        for i in range(len(ret)):
            fret+=ret[len(ret)-i-1]
        
    return fret
@lru_cache(maxsize=10000)
def get_wikipedia_intro(url: str) -> str:
    # 1. 入力の正規化
    if "wikipedia.org" in url:
        title = url.rsplit('/', 1)[-1]
    else:
        title = url

    endpoint = "https://en.wikipedia.org/w/api.php"
    headers = {
        "User-Agent": "QuizBot/2.1 (your_email@example.com)" 
    }

    # --- 内部関数: 指定タイトルでテキスト取得 ---
    def fetch_text_by_title(target_title):
        params = {
            "action": "query",
            "format": "json",
            "prop": "extracts",
            "exintro": True,
            "explaintext": True,
            "titles": target_title,
            "redirects": 1
        }
        try:
            # endpointとheadersは外側のget_wikipedia_intro関数のスコープからアクセスされる
            response = requests.get(endpoint, params=params, headers=headers, timeout=5) # タイムアウトを3秒から5秒に変更 (安定性のため)
            
            if response.status_code != 200:
                return None
                
            data = response.json()
            pages = data.get("query", {}).get("pages", {})
            
            # "-1" はページが存在しない場合のID
            if "-1" in pages:
                return None
                
            for page_id, page in pages.items():
                if "extract" in page and page["extract"]:
                    text = page["extract"].strip()

                    # ======================================================
                    # 曖昧さ回避ページの門番ロジック (Disambiguation Check)
                    # ======================================================
                    # テキストの最初の300文字をチェック（冒頭文の解析）
                    check_text = text[:300].lower()
                    
                    if "may refer to:" in check_text or "may also refer to:" in check_text or "refer to several things" in check_text:
                        # 曖昧さ回避ページ（SNS, Auなど）と判断し、Noneを返す
                        return None
                    # ======================================================
                    
                    return text
        
        except Exception:
            # ネットワークエラー、JSON解析エラーなど
            return None
        
        return None # ページIDはあるが extract が空の場合などに備えて、念のためNoneを返す

    # --- Step 1: そのままトライ ---
    text = fetch_text_by_title(title)
    if text: return text

    # --- Step 2: CamelCase分割 & 一般的な連結語の分割 ---
    # "ElonMusk" -> "Elon Musk"
    split_title = re.sub(r'(?<!^)(?=[A-Z])', ' ', title)
    # "Listofvideogames" -> "List of video games" 対策 (簡易版)
    # 一般的な接続詞の周りに強制的にスペースを入れる
    split_title = re.sub(r'(of|the|vs|and|feat)', r' \1 ', split_title, flags=re.IGNORECASE)
    
    if split_title != title:
        text = fetch_text_by_title(split_title.strip())
        if text: return text

    # --- Step 3: Wikipedia Search API ---
    # Wikipedia内の検索機能を使う
    try:
        search_params = {
            "action": "query", "format": "json", "list": "search",
            "srsearch": title, "srlimit": 1
        }
        search_resp = requests.get(endpoint, params=search_params, headers=headers, timeout=3)
        search_results = search_resp.json().get("query", {}).get("search", [])
        if search_results:
            text = fetch_text_by_title(search_results[0]["title"])
            if text: return text
    except Exception:
        pass

    # --- Step 4: Google Search Fallback (最終手段) ---
    # "Listofvideogames..." のような難物はGoogleに聞くのが一番早い
    try:
        # "site:en.wikipedia.org" をつけて検索
        query = f"site:en.wikipedia.org {title}"
        # google検索は外部ライブラリ依存なのでtryで囲む
        results = googlesearch.search(query, num_results=1)
        
        for result_url in results:
            if "wikipedia.org/wiki/" in result_url:
                # URLからタイトルを抽出 (例: .../wiki/Elon_Musk -> Elon_Musk)
                new_title = result_url.split("/wiki/")[-1]
                # URLデコード (例えば %20 をスペースに戻すなど)
                new_title = requests.utils.unquote(new_title)
                
                print(f"Google Fallback: {title} -> {new_title}") # 動作確認用ログ
                text = fetch_text_by_title(new_title)
                if text: return text
    except Exception as e:
        # Google検索のエラー（レートリミットなど）は無視してNoneを返す
        # print(f"Google Search Error: {e}") 
        pass

    return None

def is_english_word(text):
    if re.fullmatch(r'[a-zA-Z]+', text):
        return 1
    elif re.fullmatch(r'[0-9]+', text):
        return 0
    else:
        return 0

def extract_unit(s: str) -> str:
    pattern = r'\d+(?:\.\d+)?\s*([a-zA-Z]+)'
    match = re.search(pattern, s)
    return match.group(1) if match else ""

def fix_expression(s: str) -> str:
    s = re.sub(r'(\d)\s*\.\s*(\d)', r'\1.\2', s)
    s = re.sub(r'\s*([*/+\-^])\s*', r'\1', s)
    s = re.sub(r'(?<!\d)\s*\.\s*(?!\d)', r' . ', s)
    s = re.sub(r'\s+', ' ', s).strip()
    
    return s

def calculator(s):
    ev = 0
    ret = ""
    ans = None

    
    safe_globals = {
        "__builtins__": None,
        "sin": math.sin,
        "cos": math.cos,
        "tan": math.tan,
        "log": math.log,
        "log10": math.log10,
        "sqrt": math.sqrt,
        "pi": math.pi,
        "e": math.e,
        "abs": abs
    }

    lower_s = s.lower()
    lower_s = lower_s.replace('wide', 'width')
    lower_s = lower_s.replace('high', 'height')
    lower_s = lower_s.replace('sizes', 'size')
    lower_s = lower_s.replace('diameters', 'diameter')

    pattern = r"((?:\d+\.\d+)|(?:\d+/\d+)|(?:\d+))(?:\s*(cm|m))?"

    matches = re.findall(pattern, s)

    xx=0

    if all(word in lower_s for word in ["rectangle", "area", "height", "width"]) or all(word in lower_s for word in ["rectangle", "area","size"]):
        if matches:
            xx=1
        
    if all(word in lower_s for word in ["rectangle", "perimeter", "height", "width"]) or all(word in lower_s for word in ["rectangle", "perimeter", "size"]):
        if matches:
            xx=2

    if all(word in lower_s for word in ["circle", "area", "diameter"]):
        if matches:
            xx=3

    if all(word in lower_s for word in ["circle", "area", "radius"]):
        if matches:
            xx=4

    if all(word in lower_s for word in ["circle", "circumference", "radius"]):
        if matches:
            xx=5

    if all(word in lower_s for word in ["circle", "circumference", "diameter"]):
        if matches:
            xx=6

    meter=False
    centimeter=False
    ls=lower_s.split()
    for i in range(len(ls)):
        if ls[i]=='meters':
            meter=True
        if ls[i]=='meter':
            meter=True
        if ls[i]=='metre':
            meter=True
        if ls[i]=='metres':
            meter=True
        if ls[i]=='centimeters':
            centimeter=True
        if ls[i]=='centimeter':
            centimeter=True
        if ls[i]=='centimetre':
            centimeter=True
        if ls[i]=='centimetres':
            centimeter=True 
    if xx ==1 or xx==2:
        first_match = matches[0]
        second_match = matches[1]
        number1, unit1 = first_match[0], first_match[1]
        number2, unit2 = second_match[0], second_match[1]
        n1 = eval(number1, safe_globals, {})
        n2 = eval(number2, safe_globals, {})
        number1=float(n1)
        number2=float(n2)
        if unit1=='cm':
            number1=number1/100.0
        if unit2=='cm':
            number2=number2/100.0
        ca=0
        if xx == 1:
            ca=number1*number2
            if meter==True:
                return len(s), f"{ca:g} m^2"
            elif centimeter==True:
                return len(s), f"{ca*10000.0:g} cm^2"
            else:
                return len(s),f"{ca:g}"
        if xx == 2:
            ca=2.0*(number1+number2)
            if meter==True:
                return len(s), f"{ca:g} m"
            elif centimeter==True:
                return len(s), f"{ca*100.0:g} cm"
            else:
                return len(s),f"{ca:g}"
    if xx == 3 or xx == 4:            
        first_match = matches[0]
        number1, unit1 = first_match[0], first_match[1]
        n1 = eval(number1, safe_globals, {})
        number1=float(n1)
        if unit1=='cm':
            number1=number1/100.0
        ca=0    
        if xx == 3:
            ca=(1.0/2.0)*(number1)*(1.0/2.0)*(number1)
        if xx == 4:
            ca=number1*number1
        if meter==True:
            return len(s), f"{ca:g}π m^2"
        elif centimeter==True:
            return len(s), f"{ca*10000.0:g}π cm^2"
        else:
            return len(s),f"{ca:g}π"

    if xx == 5 or xx == 6:            
        first_match = matches[0]
        number1, unit1 = first_match[0], first_match[1]
        n1 = eval(number1, safe_globals, {})
        number1=float(n1)
        if unit1=='cm':
            number1=number1/100.0
        ca=0    
        if xx == 5:
            ca=2.0*number1
        if xx == 6:
            ca=number1
        if meter==True:
            return len(s), f"{ca:g}π m"
        elif centimeter==True:
            return len(s), f"{ca*100.0:g}π cm"
        else:
            return len(s),f"{ca:g}π"
    
    #print(s)

    pt=0

    if 'of' in s:
        s = s.replace('of','*')
    if 'divisible' in s:
        s = s.replace('divisible','%')
        pt=1
    if 'by' in s:
        s = s.replace('by',' ')
    if 'divided' in s:
        s = s.replace('divided','*1.0/')
    unit=extract_unit(s)
    if unit in s and len(unit)>0:
        s = s.replace(unit,'')

    for i in range(len(s)):
        st = s[i]
        for j in range(i+1, len(s)):
            add=""
            if s[j]=='%':
                add="/100.0"
            else:
                add=s[j]    
            st += add    
            try:
                if "=" in st:
                    parts = st.split("=")
                    if len(parts) != 2:
                        if ans == None:
                            ans="False"
                        continue

                    left_expr = parts[0].strip()
                    right_expr = parts[1].strip()

                    if not left_expr or not right_expr:
                        continue
                        
                    try:
                        left_sym = sympify(left_expr)
                        right_sym = sympify(right_expr)
                        free_vars = left_sym.free_symbols.union(right_sym.free_symbols)
                        if not free_vars:
                            try:
                                left_val = float(left_sym.evalf())
                                right_val = float(right_sym.evalf())
                                if j - i >= ev:
                                    ev = j - i
                                    ret = st
                                    if abs(left_val - right_val) < 1e-9:
                                        ans = "True"
                                    else:
                                        ans = "False"
                            except Exception:
                                pass
                        else:
                            eq = Eq(left_sym, right_sym)
                            try:
                                sol = solve(eq, list(free_vars))
                                if j - i >= ev:
                                    ev = j - i
                                    ret = st
                                    if isinstance(sol, list):
                                        ans = sol[0]
                                    else:
                                        ans = sol
                            except Exception:
                                pass
                    except Exception:
                        pass

                    left_val = eval(left_expr, safe_globals, {})
                    right_val = eval(right_expr, safe_globals, {})

                    if isinstance(left_val, (int, float)) and isinstance(right_val, (int, float)):
                        #print("l="+str(left_expr)+",r="+str(right_expr))
                        if abs(left_val - right_val) < 1e-9:
                            if j - i >= ev:
                                ev = j - i
                                ret = st
                                if ans != "False":
                                    ans = "True"
                        else:
                            if j - i >= ev:
                                ev = j - i
                                ret = st
                                ans = "False"                
                else:
                    result = eval(st, safe_globals, {})
                    if isinstance(result, (int, float, complex)):
                        #print("st="+str(st)+",result="+str(result)+",j-i="+str(j-i)+",pt="+str(pt))
                        if j - i >= ev:
                            ev = j - i
                            ret = st
                            if pt==0:
                                #print(str("st=")+str(st)+",result="+str(result))
                                ans = result
                            else:
                                if result==0:
                                    ans="True"
                                else:
                                    ans="False"
            except Exception:
                continue

    if isinstance(ans, float):
        ans = f"{ans:g}"
    else:
        ans = str(ans)
        
    if len(unit)>0:
        ans+=str(unit)
    return ev, ans


def is_ja(s):
    return True if re.search(r'[ぁ-んァ-ン]', s) else False

def is_sp(s):

    sp=0
    
    if s == ".":
        sp=1
    elif s == ",":
        sp=1 
    elif s == "?":
        sp=1            
    elif s == '"':
        sp=1        
    elif s == "'":
        sp=1
    elif s == "[":
        sp=1
    elif s == "]":
        sp=1
    elif s == "(":
        sp=1            
    elif s == ")":
        sp=1            
    elif s == ":":
        sp=1            
    elif s == ";":
        sp=1            
    elif s == "/":
        sp=1
    elif s == "!":
        sp=1
    elif s == "#":
        sp=1            
    elif s == "&":
        sp=1
    elif s == "$":
        sp=1
    elif s == "%":
        sp=1
    elif s == "-":
        sp=1
    elif s == "{":
        sp=1
    elif s == "}":
        sp=1
    elif s=="“":
        sp=1
    elif s=="’":
        sp=1
    elif s=="”":
        sp=1
    elif s==">":
        sp=1
    elif s=="<":
        sp=1
    elif s=="+":
        sp=1
    elif s=="*":
        sp=1
    elif s=="|":
        sp=1
    elif s=="@":
        sp=1
    elif s=="=":
        sp=1
    elif s=="^":
        sp=1
    elif s=="?":
        sp=1
    elif s=="`":
        sp=1
    elif s=="?":
        sp=1
    elif s=="\":
        sp=1
    return sp

looked = dict()

for l in range(len(meta)):
    title = meta[l]
    title=title.upper()
    ex=title in looked
    if ex==True and title!="LATEX":
        print(title)
    else:
        looked[title]=1
        
#sys.exit()

#print("load?(y/n)=",end="")
#ld=input()


def get_key(s):
    pos=0
    for i in range(len(s)):
        if s[i]=="@":
            pos=i
    key=""
    for i in range(pos):
        key+=str(s[i])
    return key

def get_val(s):
    pos=0
    for i in range(len(s)):
        if s[i]=="@":
            pos=i
    val=""
    for i in range(pos+1,len(s)):
        val+=str(s[i])
    return val

def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    words = text.split()
    meaningful_words = []
    for w in words:
        if str(w).lower() == "water" or str(w).lower()=="1":    
            meaningful_words.append(w)
            continue
        if str(w)=="Oconahua":
            continue
        if NoAns.get(w, 0) > TABOO:
            continue
        meaningful_words.append(w)
        
    return meaningful_words

def calculate_jaccard(s, t):
    words_s = set(preprocess_text(s))
    words_t = set(preprocess_text(t))
    
    if len(words_s) == 0 or len(words_t) == 0:
        return 0.0
        
    intersection = words_s & words_t
    union = words_s | words_t
    score = len(intersection) / len(union)
    
    return score

def calculate_order_score(s, t):#s=クイズ文文字列,t=enwiki説明文文字列
    text1 = preprocess_text(s)#リスト化とストップワードカット
    text2 = preprocess_text(t)
    matcher = difflib.SequenceMatcher(None, text1, text2)
    return matcher.ratio()

def apply_rrf(rankings_lists, weights=None, k=60):
    """
    rankings_lists: [BoWリスト, Jaccardリスト, Orderリスト, BM25リスト, CrossEncoderリスト]
    weights: [BoW重み, Jaccard重み, Order重み, BM25重み,CrossEncoder重み]
    """
    rrf_scores = {}
    
    if weights is None:
        weights = [1.0] * len(rankings_lists)
    
    for rank_list, weight in zip(rankings_lists, weights):
        for i, (word, score) in enumerate(rank_list):
            rank = i + 1
            if word not in rrf_scores:
                rrf_scores[word] = 0.0
            
            # 重みをランクスコアに掛ける
            # weightが高い指標（BoWなど）の上位にある単語ほどスコアが跳ね上がる
            rrf_scores[word] += weight * (1.0 / (k + rank))
            
    final_ranking = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
    return final_ranking


def load_dbpedia_types(file_path: str) -> dict:
    dbpedia_dict = {}
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split('@', 1)
                if len(parts) == 2:
                    dbpedia_dict[parts[0]] = parts[1]
        print(f"Loaded DBpedia Types: {len(dbpedia_dict)} entities.")
    except Exception as e:
        print("DBpedia Types load error:", e)
    return dbpedia_dict

def filter_top_k_by_entity(top_k_list: list, dbpedia_dict: dict, quiz_text: str, NoAns: dict):
    if not dbpedia_dict or not top_k_list:
        return top_k_list
    top1_word = top_k_list[0][0]
    top1_clean = re.sub(r'[^a-zA-Z0-9]', '', top1_word)
    top1_clean = top1_clean.lower()
    top1_entity = dbpedia_dict.get(top1_clean, None)
    meta_entity = None
    max_noans = -1
    best_meta_word = ""
    clean_text = re.sub(r'[^a-zA-Z0-9\s]', ' ', quiz_text)
    quiz_words = clean_text.split()
    
    for w in quiz_words:
        cw = re.sub(r'[^a-zA-Z0-9]', '', w)
        cw = cw.lower()
        noans_val = max(NoAns.get(w, 0), NoAns.get(w.lower(), 0))
        if cw in dbpedia_dict and noans_val > max_noans:
            max_noans = noans_val
            meta_entity = dbpedia_dict[cw]
            best_meta_word = w
            
    print(f"\n[Entity Filter] Top1 Entity: {top1_entity} (from '{top1_word}')")
    if meta_entity:
        print(f"[Entity Filter] Max NoAns Entity: {meta_entity} (from '{best_meta_word}', NoAns: {max_noans})")
    else:
        print("[Entity Filter] No valid meta entity found in quiz text.")
        
    valid_entities = set()
    if top1_entity:
        valid_entities.add(top1_entity)
    if meta_entity:
        valid_entities.add(meta_entity)
    filtered_list = []
    for word, score in top_k_list:
        cw = re.sub(r'[^a-zA-Z0-9]', '', word)
        cw = cw.lower()
        etype = dbpedia_dict.get(cw, None)
        if etype is None or etype in valid_entities:
            filtered_list.append((word, score))
        else:
            print(f"  -> Removed noise: {word} (Type: {etype})")
            
    return filtered_list

offsets_ptr = None
indices_ptr = None
w_data_ptr = None

for l in range(len(meta)):
    reading=True
    try:
        # 1. Offsets配列のメモリマッピング
        _f_off = open("offsets.bin", "rb")
        # 変更: ACCESS_READ を ACCESS_COPY に変えて ctypes の制限を突破する
        _mm_off = mmap.mmap(_f_off.fileno(), 0, access=mmap.ACCESS_COPY)
        offsets = memoryview(_mm_off).cast('I')

        # 2. Indices配列のメモリマッピング
        _f_ind = open("indices.bin", "rb")
        _mm_ind = mmap.mmap(_f_ind.fileno(), 0, access=mmap.ACCESS_COPY)
        indices = memoryview(_mm_ind).cast('I')

        # 3. Weights配列のメモリマッピング
        _f_w = open("w_data.bin", "rb")
        _mm_w = mmap.mmap(_f_w.fileno(), 0, access=mmap.ACCESS_COPY)
        w_data = memoryview(_mm_w).cast('H')

        if CPP_LIB_LOADED:
            IntArrayOff = ctypes.c_uint32 * (len(_mm_off) // 4)
            offsets_ptr = ctypes.cast(IntArrayOff.from_buffer(_mm_off), ctypes.POINTER(ctypes.c_uint32))

            IntArrayInd = ctypes.c_uint32 * (len(_mm_ind) // 4)
            indices_ptr = ctypes.cast(IntArrayInd.from_buffer(_mm_ind), ctypes.POINTER(ctypes.c_uint32))

            ShortArrayW = ctypes.c_uint16 * (len(_mm_w) // 2)
            w_data_ptr = ctypes.cast(ShortArrayW.from_buffer(_mm_w), ctypes.POINTER(ctypes.c_uint16))

        print(f"Mmap Loaded! (Edges: {len(indices)})")
       
    except Exception as e:
        print("\n!!! Fatal Error: Binary Mmap load error !!!")
        reading = False
        print("error:", e)
        sys.exit(1) 
        break

    try:
        with open('./train2.txt', 'r', encoding='utf-8') as f:
            for line in f:
                # Word@ID の形式。単語自体に '@' が含まれる事態に備え、右(Right)から1回だけ分割
                parts = line.rstrip('\n').rsplit('@', 1)
                if len(parts) == 2:
                    train[sys.intern(parts[0])] = int(parts[1])
    except Exception as e:
        print("train2 load error:", e)
        reading = False
        break

    try:
        with open('./train_num2.txt', 'r', encoding='utf-8') as f:
            for line in f:
                # ID@Word の形式。IDは必ず数字なので、左から1回だけ分割
                parts = line.rstrip('\n').split('@', 1)
                if len(parts) == 2:
                    train_num[int(parts[0])] = sys.intern(parts[1])
    except Exception as e:
        print("train_num2 load error:", e)
        reading = False
        break

    try:
        with open('./NoAns2.txt', 'r', encoding='utf-8') as f:
            for line in f:
                # Word@Count の形式。右から1回だけ分割
                parts = line.rstrip('\n').rsplit('@', 1)
                if len(parts) == 2:
                    try:
                        NoAns[sys.intern(parts[0])] = int(parts[1])
                    except ValueError:
                        continue
    except Exception as e:
        print("NoAns2 load error:", e)
        reading = False
        break

    try:
        with open('./counter2.txt') as f:
            for line in f:
                line=line.replace('\n',"")
                counter=int(line)
    except Exception as e:
        print("counter2 load error:", e)
        reading=False
        break

    train_num[54233]="@"#@が連続しているとget_keyやget_valは間違える
    
    if reading == True:
        load_diff_weights()
        
    if reading == True:
        dbpedia_types_dict = load_dbpedia_types("dbpedia_types.txt")

    if reading==True:
        print("reading_ok")
        break

@lru_cache(maxsize=100000)
def get_weight_fast(parent_word, child_word, raw=False):
    global train, offsets, indices, w_data, NoAns, delta_weights
    
    p_id = train.get(parent_word)
    c_id = train.get(child_word)
    
    if p_id is None or c_id is None:
        return 0
        
    raw_weight = 0
    # 既存の静的データからの重み取得
    if p_id + 1 < len(offsets):
        start_index = offsets[p_id]
        end_index = offsets[p_id + 1]
        idx = bisect_left(indices, c_id, lo=start_index, hi=end_index)
        
        if idx < end_index and indices[idx] == c_id:
            raw_weight = w_data[idx]
            
    # ==== 追加: 動的に学習した重み（+4など）を加算 ====
    raw_weight += delta_weights.get((p_id, c_id), 0)
    
    if raw_weight == 0:
        return 0
        
    # is_include 等から呼ばれた場合は、生の重みを返す
    if raw:
        return raw_weight
        
    # --- 対数(log)を使った安全なIDF計算 ---
    freq = max(1.0, float(NoAns.get(str(child_word), 1)))
    need = math.log10(float(TABOO) / freq) + 1.0
    need = max(1.0, need)
    
    return raw_weight * need

def is_include(s, t):
    global train, offsets, indices, w_data, NoAns, TABOO

    if s not in NoAns or t not in NoAns:
        return False
    if (NoAns[s] > TABOO and s.lower() not in ("water", "1")) or (NoAns[t] > TABOO and t.lower() not in ("water", "1")):
        return False
        
    w_st = get_weight_fast(s, t,raw=True)
    w_ts = get_weight_fast(t, s,raw=True)

    if w_st == 0 or w_ts == 0:
        return False
        
    if w_st > 5 or w_ts > 5:
        if len(s) >= len(t):
            return (t.upper() in s.upper())
        else:
            return (s.upper() in t.upper())

    return False

def calc_vocab(s):
    items = s.split(',')
    if len(items) >= 3 or len(items) < 2:
        return "", ""
    return str(items[0]), str(items[1])

def collect_children_from_sentence(s, depth=1):
    global train, train_num, offsets, indices, NoAns, TABOO, STOP_WORDS
   
    if depth < 1:
        return []
        
    def is_valid_word(w):
        w_lower = w.lower()
        if w_lower in STOP_WORDS:
            return False
           
        if w_lower not in ("water", "1"):
            if w not in NoAns:
                return False
            if NoAns[w] > TABOO:
                return False
               
        if w_lower == "oconahua":
            return False
        return True

    current_counts = Counter()
    
    cumulative_counts = Counter()
   
    clean_text = re.sub(r'[^a-zA-Z0-9\s]', ' ', s)
    words = clean_text.split()
    for word in words:
        if is_valid_word(word) and word in train:
            current_counts[train[word]] += 1
    for d in range(depth):
        next_counts = Counter()
       
        for p_id, count in current_counts.items():
            if p_id + 1 >= len(offsets):
                continue
               
            start = offsets[p_id]
            end = offsets[p_id + 1]
           
            children = indices[start:end]
            for c_id in children:
                next_counts[c_id] += count
               
        filtered_next_counts = Counter()
        for c_id, count in next_counts.items():
            if c_id in train_num:
                word_str = train_num[c_id]
                if is_valid_word(word_str):
                    filtered_next_counts[c_id] = count
                    
        current_counts = filtered_next_counts
        
        for c_id, count in current_counts.items():
            cumulative_counts[c_id] += count
            
    result_list = []
    
    for c_id, count in cumulative_counts.items():
        child_word = train_num[c_id]
        safe_count = min(count, 50)
        result_list.extend([child_word] * safe_count)
       
    return result_list

def check_exists(x):
    global train, offsets, indices
    
    try:
        parent_str, child_str = x.split(',', 1)
    except ValueError:
        return False
    if parent_str not in train or child_str not in train:
        return False
        
    p_id = train[parent_str]
    c_id = train[child_str]
    
    if p_id + 1 >= len(offsets):
        return False
    start = offsets[p_id]
    end = offsets[p_id + 1]
    
    for i in range(start, end):
        if indices[i] == c_id:
            return True
    return False

def get_children_of_word(s: str) -> list:
    global train, train_num, offsets, indices
    
    result_list = []
    
    if s not in train:
        return result_list
        
    p_id = train[s]
    
    if p_id + 1 >= len(offsets):
        return result_list
        
    start = offsets[p_id]
    end = offsets[p_id + 1]
    
    for i in range(start, end):
        c_id = indices[i]
        if c_id in train_num:
            result_list.append(train_num[c_id])

    sorted_list = sorted(result_list, key=str.lower)
            
    return sorted_list


def wordev(a, b):
    cn_a = get_children_of_word(str(a))
    cn_b = get_children_of_word(str(b))
    
    if not cn_a or not cn_b:
        return 0.0

    score = 0.0
    valid_comparisons = 0

    for child in cn_a:
        if child not in NoAns or NoAns[str(child)] > TABOO:
            continue
            
        weight = get_weight_fast(str(b), str(child))
        
        if weight != 0:
            score += weight
            valid_comparisons += 1
    for child in cn_b:
        if child not in NoAns or NoAns[str(child)] > TABOO:
            continue
            
        weight = get_weight_fast(str(a), str(child))
        
        if weight != 0:
            score += weight
            valid_comparisons += 1

    if valid_comparisons > 0:
        return score / valid_comparisons
    else:
        return 0.0

#print("Apple,Banana:"+str(wordev("Apple","Banana")))
#print("Apple,fruit:"+str(wordev("Apple","fruit")))
#print("Banana,fruit:"+str(wordev("Banana","fruit")))
#print("Apple,car:"+str(wordev("Apple","car")))
#print("Banana,car:"+str(wordev("Banana","car")))
#print("Array(DataStructure),array:"+str(wordev("Array(DataStructure)","array")))
#print("Anglo,AngloSaxons:"+str(wordev("Anglo","AngloSaxons")))
#print("Saxon,AngloSaxons:"+str(wordev("Saxon","AngloSaxons")))
#print("Anglo,Anglo-Saxons:"+str(wordev("Anglo","Anglo-Saxons")))
#print("Saxon,Anglo-Saxons:"+str(wordev("Saxon","Anglo-Saxons")))
#print("Anglo,England:"+str(wordev("Anglo","England")))
#print("Saxon,England:"+str(wordev("Saxon","England")))
#print(get_children_of_word("Apollo 11"))
#print(get_children_of_word("Apollo11"))
#print(get_children_of_word("Apollo 13"))
#print(get_children_of_word("Apollo13"))

ok=0
ng=0
mode=""

print("mode?(1:keyboard,2:txt,3:testcase,4:generator,5:learning)=",end="")

mode=input()
#mode="3"

if mode=="3" or mode=="4":
    PROBLEM=217
else:
    PROBLEM=1

def remove_duplicates_sorted(lst):
    if not lst:
        return []
    relt = [lst[0]]
    for i in range(1, len(lst)):
        if lst[i] != lst[i-1]:
            relt.append(lst[i])
    return relt

def get_top_3_synonyms(word):
    synonyms = []
    seen = set()
    clean_word = word.lower()
    
    seen.add(clean_word)

    synsets = wn.synsets(word)
    
    for syn in synsets:
        for lemma in syn.lemmas():
            synonym = lemma.name().lower().replace('_', ' ')
            
            if synonym not in seen:
                synonyms.append(synonym)
                seen.add(synonym)
                
                if len(synonyms) >= 3:
                    return synonyms

    return synonyms

def get_one_synonym(word,quiz_xxx):
    synsets = wn.synsets(word)
    
    clean_word = word.lower()

    for syn in synsets:
        for lemma in syn.lemmas():
            synonym = lemma.name().lower().replace('_', ' ')
            
            if synonym != clean_word:
                if str(synonym) not in quiz_xxx:
                    return synonym
                
    return None

def is_5W1H(t, s):
    # t: クイズ文の単語リスト (quiz2)
    # s: 正解候補単語 (xxx や train_num[xx+1] など)

    # 1. チェックすべき疑問詞のセットを定義
    q_words_target = {"who", "where", "when", "which", "what", "why", "how"}
    
    # 2. クイズ文(t)の中に、どの疑問詞が含まれているかを抽出する
    found_q_words = set()
    for word in t:
        w_lower = str(word).lower()
        if w_lower in q_words_target:
            found_q_words.add(w_lower)
            
    # 3. 5W1Hがクイズ文になければ即return 1（足切りしない）
    if len(found_q_words) == 0:
        return 1
        
    # 4. クイズ文に「含まれていた疑問詞」に対してのみ、候補sとの重みを確認する
    total_weight = 0
    for qw in found_q_words:
        # 大文字始まり（Who）と小文字（who）の両方のスコアを足す
        total_weight += get_weight_fast(str(s), qw)
        total_weight += get_weight_fast(str(s), qw.capitalize())
        
    # 5. クイズで聞かれている疑問詞との関連度が全く無ければ 0 を返す（足切り）
    if total_weight < 1:
        return 0
        
    return 1

def reinforce_learning(quiz_text, truth_word):
    global counter, train, train_num, NoAns, delta_weights
    
    # 1. 記号の除去（大文字を消さないように a-zA-Z としています）
    clean_text = re.sub(r'[^a-zA-Z0-9\s]', ' ', quiz_text)
    raw_words = clean_text.split()
    
    words_to_learn = []
    
    for w in raw_words:
        w_lower = w.lower()
        
        # --- preprocess_text のフィルター機能をここで再現 ---
        if w_lower == "oconahua":
            continue
            
        #if w_lower not in ("water", "1"):
            # 頻度(TABOO)チェック。大文字・小文字どちらかで超えていたら弾く
            #if NoAns.get(w, 0) > TABOO or NoAns.get(w_lower, 0) > TABOO:
                #continue
        # ----------------------------------------------------
        
        # フィルターを生き残った単語だけ、オリジナル(大文字維持)と小文字の両方を登録
        words_to_learn.append(w)
        if w != w_lower:
            words_to_learn.append(w_lower)

    words_to_learn.append(truth_word)
    if truth_word != truth_word.lower():
        words_to_learn.append(truth_word.lower())

    unique_words_to_register = list(set(words_to_learn))

    # --- 以下、辞書登録と重み更新の処理は全く同じです ---
    for w in unique_words_to_register:
        if w not in train:
            train[w] = counter
            train_num[counter] = w
            NoAns[w] = 1 
            
            with open('train2.txt', 'a', encoding='utf-8') as f:
                f.write(f"{w}@{counter}\n")
            with open('train_num2.txt', 'a', encoding='utf-8') as f:
                f.write(f"{counter}@{w}\n")
            
            counter += 1
            with open('counter2.txt', 'w', encoding='utf-8') as f:
                f.write(str(counter) + "\n")
        else:
            if str(w) in NoAns:
                NoAns[str(w)]+=1
            else:
                NoAns[str(w)]=1

    word_counts = Counter(words_to_learn)
    p_id = train[truth_word]
    diff_lines = []

    noans_tmp = "NoAns2.txt.tmp"
    with open(noans_tmp, "w", encoding="utf-8") as f:
        for word, count in NoAns.items():
            f.write(f"{word}@{count}\n")
    os.replace(noans_tmp, "NoAns2.txt")
    
    for w, count in word_counts.items():
        c_id = train[w]
        if p_id == c_id:
            continue
            
        weight_to_add = 4 * count
        
        delta_weights[(p_id, c_id)] = delta_weights.get((p_id, c_id), 0) + weight_to_add
        delta_weights[(c_id, p_id)] = delta_weights.get((c_id, p_id), 0) + weight_to_add
        
        diff_lines.append(f"{p_id},{c_id},+{weight_to_add}\n")
        diff_lines.append(f"{c_id},{p_id},+{weight_to_add}\n")
        
    if diff_lines:
        with open('datakun3_diff.txt', 'a', encoding='utf-8') as f:
            f.writelines(diff_lines)
    get_weight_fast.cache_clear()         
    print(f">> [Reinforcement] Learnt from WA. Updated weights for '{truth_word}'.")


def get_train_id_robust(word):
    if not word: return -1
    if word in train: return train[word]
    if word.capitalize() in train: return train[word.capitalize()]
    if word.lower() in train: return train[word.lower()]
    no_bracket = re.sub(r'\(.*?\)', '', word).strip()
    if no_bracket and no_bracket in train: return train[no_bracket]
    clean = re.sub(r'[^A-Za-z0-9]', '', word)
    if clean and clean in train: return train[clean]
    if clean.capitalize() in train: return train[clean.capitalize()]
    if clean.lower() in train: return train[clean.lower()]
    
    return -1

def quiz_solve(loop,o,add,q, truth_word=None):

    global ok, ng, step1_backup
    
    quiz=""

    if mode=="3":
        with open('./testcase/quiz'+str(loop+1)+'.txt') as f:
            for line in f:
                quiz=quiz+line
    elif mode=="2":
        with open('./quiz.txt') as f:
            for line in f:
                quiz=quiz+line
    elif mode=="1" or mode=="4" or mode=="5":
        quiz=q
    if len(quiz)==0:
        sys.exit()

    quiz_ja=""

    try:
        if is_ja(quiz) == False:
            # src -> source, dest -> target に変わります
            # .text は不要です
            quiz_ja = GoogleTranslator(source='en', target='ja').translate(quiz)
        else:
            quiz_ja=quiz
            quiz = GoogleTranslator(source='ja', target='en').translate(quiz_ja)

    except Exception:
        pass

    quiz3=""
    
    for k in range(len(quiz)):   
        if is_sp(quiz[k]) > 0:
            quiz3+=" "+quiz[k]+" "
        else:
            quiz3+=quiz[k]
    quiz = filter_quiz_text(quiz3)
    is_step2 = False
    if len(add) > 0:
        if "@STEP2@:" in add:
            quiz = add.split("@STEP2@:")[-1].strip()
            is_step2 = True
        else:
            quiz += add + " "
    quiz2 = quiz.split()

    quiz_xxx=[]

    for i in range(len(quiz2)):
        quiz_xxx.append(str(quiz2[i]).lower())

    #for i in range(len(quiz2)):
        #quiz2[i]=str(quiz2[i]).lower()
    
    if o==True:
        print("Quiz_ja:\n"+quiz_ja)
        print("\n")
        print("Quiz_en:\n"+quiz3)
        print("\n")
        print("Cut_en:\n"+quiz)
        print("\n")
    sumsum=0
    maxsum=0
    ans=""
    dic2 = dict()

    hint=""
    maxhit=1

    rtt = collect_children_from_sentence(quiz,depth=1)

    rtt2 = []


    for cq in range(len(rtt)):
        if str(rtt[cq])=="Oconahua":
            continue
        if str(rtt[cq]) in NoAns:
            if NoAns[str(rtt[cq])]<=TABOO or str(rtt[cq]).lower() == "water" or str(rtt[cq]).lower()=="1":
                if str(rtt[cq]) in train:
                    rtt2.append(train[str(rtt[cq])])
                    #print(str(rtt[cq])+":"+str(zi)+":"+str(train_num[zi]))

    for xxx in range(len(quiz2)):
        hit=0
        if len(quiz2[xxx])>1:
            for x in range(len(quiz2)):
                if quiz2[xxx] in quiz2[x]:
                    if quiz2[xxx] in NoAns:
                        if NoAns[quiz2[xxx]] <= TABOO or str(quiz2[xxx]).lower() == "water" or str(quiz2[xxx]).lower()=="1":
                            hit+=1            
        if hit>maxhit:
            maxhit=hit
            hint=quiz2[xxx]
    #print("hint="+str(hint)+",maxhit="+str(maxhit))

    include=dict()

    printed = [False] * 15

    ngram = dict()

    for k1 in range(len(quiz2)):
        if k1+2 < len(quiz2):
            kt=str(quiz2[k1])+str(quiz2[k1+1])+str(quiz2[k1+2])
            ngram[str(kt).lower()]=1

    for k1 in range(len(quiz2)):
        if k1+1 < len(quiz2):
            kt=str(quiz2[k1])+str(quiz2[k1+1])
            ngram[str(kt).lower()]=1
    
    rtt2.sort()

    uniq = dict()

    for ix in range(len(rtt2)):
        if rtt2[ix] not in uniq:
            uniq[rtt2[ix]]=1.0
        else:
            uniq[rtt2[ix]]+=2.0

    rtt2=remove_duplicates_sorted(rtt2)

    quizs=quiz.lower().split()

    if mode == "1":
        print("Format? (free/select) = ", end="")
        q_format = input().strip().lower()
 
        if q_format == "select":
            rtt2.clear()
            uniq.clear()
            print("How many choices? = ", end="")
            try:
                k = int(input().strip())
            except ValueError:
                k = 0
            for i in range(k):
                label = chr(ord('A') + i)
                print(f"Choice {label} = ", end="")
                opt_str = input().strip()

                if is_ja(opt_str) or not opt_str.isascii():
                    try:
                        opt_str = GoogleTranslator(source='ja', target='en').translate(opt_str)
                    except Exception:
                        pass
                cand_idxy = get_train_id_robust(opt_str)
                if cand_idxy == -1:
                    print(f"  [Warning] '{opt_str}' not found in train")
                    continue

                rtt2.append(cand_idxy)

            for ix in range(len(rtt2)):
                if rtt2[ix] not in uniq:
                    uniq[rtt2[ix]]=1.0
                else:
                    uniq[rtt2[ix]]+=2.0

    skip_calc = False
    if mode == "1" and locals().get('q_format') == "select":
        skip_calc = True
        tq=quiz3
        tq2=fix_expression(tq)
        mo1,mo2=calculator(tq2)
        if mo1>=2:
            skip_calc = False
    # === Python側のリストをC++用の配列にまとめる ===
    is_select_mode = (mode == "1" and locals().get('q_format') == "select")
    
    cand_list, cand_ids_list, syn_strs_list = [], [], []
    uniq_vals_list, wq_hints_list, ngram_flags_list, new_word_flags_list = [], [], [], []
    
    for cand_id in rtt2:
        xx = cand_id - 1
        if (xx + 1) not in train_num or len(train_num[xx+1]) == 0: continue
        target = str(train_num[xx+1])
        if NoAns.get(target, 0) > TABOO and target.lower() not in ("water", "1"): continue
        if target == "Oconahua": continue
        
        cand_list.append(target)
        cand_ids_list.append(xx+1)
        wq_hints_list.append(float(get_weight_fast(target, str(hint))))
        uniq_vals_list.append(float(uniq.get(xx+1, 1.0)))
        ngram_flags_list.append(1 if target.lower() in ngram else 0)
        new_word_flags_list.append(1 if is_new_word_in_quiz_ignore_case(quizs, target) else 0)
        
        syn = get_one_synonym(target, quiz_xxx)
        syn_strs_list.append(str(syn) if syn else "")

    cand_size = len(cand_list)
    
    quiz_strs_list = [str(x) for x in quiz2]
    quiz_ids_list = [train.get(str(x), -1) for x in quiz2]
    quiz_noans_list = [NoAns.get(str(x), -1) for x in quiz2]
    quiz_size = len(quiz2)

    # === C++による超高速2重ループの実行 ===
    if CPP_LIB_LOADED and cand_size > 0 and quiz_size > 0:
        # 強化学習の重みをC++に同期
        if len(delta_weights) > 0:
            d_keys, d_vals = [], []
            for (p, c), w in delta_weights.items():
                d_keys.append((p << 32) | c)
                d_vals.append(w)
            cpp_lib.init_deltas(len(d_keys), (ctypes.c_uint64 * len(d_keys))(*d_keys), (ctypes.c_int32 * len(d_vals))(*d_vals))

        # ctypes配列の作成
        c_cand_ids = (ctypes.c_int32 * cand_size)(*cand_ids_list)
        c_cand_strs = (ctypes.c_char_p * cand_size)(*[s.encode('utf-8') for s in cand_list])
        c_syn_strs = (ctypes.c_char_p * cand_size)(*[s.encode('utf-8') for s in syn_strs_list])
        c_uniq = (ctypes.c_double * cand_size)(*uniq_vals_list)
        c_wq_hints = (ctypes.c_double * cand_size)(*wq_hints_list)
        c_ngram = (ctypes.c_int32 * cand_size)(*ngram_flags_list)
        c_new = (ctypes.c_int32 * cand_size)(*new_word_flags_list)
        
        c_quiz_strs = (ctypes.c_char_p * quiz_size)(*[s.encode('utf-8') for s in quiz_strs_list])
        c_quiz_ids = (ctypes.c_int32 * quiz_size)(*quiz_ids_list)
        c_quiz_noans = (ctypes.c_int32 * quiz_size)(*quiz_noans_list)
        
        out_scores = (ctypes.c_double * cand_size)()
        out_include = (ctypes.c_int32 * cand_size)()
        out_go_syn = (ctypes.c_int32 * cand_size)()

        # 2重ループ実行 (Pythonはここで待機)
        cpp_lib.run_quiz_loop(
            cand_size, c_cand_ids, c_cand_strs, c_syn_strs, c_uniq, c_wq_hints, c_ngram, c_new,
            quiz_size, c_quiz_ids, c_quiz_strs, c_quiz_noans,
            offsets_ptr, indices_ptr, w_data_ptr,
            TABOO, maxhit, 1 if is_select_mode else 0,
            out_scores, out_include, out_go_syn
        )

        # C++から結果を受け取って dic2 に格納
        for i in range(cand_size):
            target = cand_list[i]
            score = out_scores[i]
            
            if out_include[i] == 1:
                include[target] = True
                
            if out_go_syn[i] == 0:
                dic2[target] = round(score, 2)
            else:
                dic2[syn_strs_list[i]] = round(score, 2)
                
            if score > maxsum:
                maxsum = score
                ans = target
                
    print("complete")
    calc_flag = 0
    if not skip_calc and not is_step2:
        tmp_quiz=quiz3
        tmp_quiz2=fix_expression(tmp_quiz)
        i1,i2=calculator(tmp_quiz2)
        ism = (mode == "1" and locals().get('q_format') == "select")
        def match_choice(val):
            s_val = str(val)
            if not ism: return s_val
            if s_val in dic2: return s_val
            for k in dic2.keys():
                try:
                    if abs(float(s_val) - float(k)) < 1e-9: return k
                except: pass
            return None
        if i1>=2:
            sco=0.0
            if float(i1/len(tmp_quiz2))<0.1:
                sco=float(pow(2.0,i1*10/len(tmp_quiz2)))
            else:
                sco=float(pow(2.0,i1*100/len(tmp_quiz2)))
            m_val = match_choice(i2)
            if m_val:
                dic2[m_val]=round(sco,2)
                if sco>maxsum:
                    maxsum=round(sco,2)
                    ans=str(i2)
                    calc_flag = 1
        if calc_flag==0:
            math_ans = wps_tf.solve(quiz3, check_is_math=True)
            if math_ans is not None:
                m_val = match_choice(math_ans)
                if m_val:
                    calc_flag = 2
                    ans = str(m_val)
                    dic2[ans] = 9999.0
                    if 9999.0 > maxsum:
                        maxsum = 9999.0
    if calc_flag == 0:
        print("Query_Type:Quiz")
        if str(loop + 1) not in query_type_dict:
            query_type_dict[str(loop + 1)] = "Quiz"
    elif calc_flag == 1:
        print("Query_Type:Calc")
        if str(loop + 1) not in query_type_dict:
            query_type_dict[str(loop + 1)] = "Calc"
    elif calc_flag == 2:
        print("Query_Type:Math")
        if str(loop + 1) not in query_type_dict:
            query_type_dict[str(loop + 1)] = "Math"
    divd2 = 0.0
    for kd in range(len(quiz2)):
        if str(quiz2[kd]) in NoAns:
            if NoAns[str(quiz2[kd])] <= TABOO:
                divd2 += 1.0
            elif str(quiz2[kd]).lower() == "water" or str(quiz2[kd]).lower() == "1":
                divd2 += 1.0
        else:
            if str(quiz2[kd]) not in train:
                divd2 += 1.0
    if divd2 < 0.1:
        divd2 = 1.0

    # 2. dic2 に入っている全候補の take (ヒット回数) を事前計算
    take_all = dict()
    for target_word in dic2.keys():
        take_all[target_word] = 0.0
        for xyy in quiz2:
            if str(xyy) in NoAns:
                if NoAns[str(xyy)] > TABOO and str(xyy).lower() not in ("water", "1"):
                    continue
            else:
                continue
            
            if get_weight_fast(target_word, str(xyy)) != 0:
                take_all[target_word] += 1.0

    hybrid_list = []
    for word, raw_score in dic2.items():
        wl=wilson_lower(take_all[word], divd2, z=1.0)
        if wl < 0.01 and calc_flag==1:
            wl=3.0
        if calc_flag > 0 and str(word) == str(ans):
            h_score = 9999.0
        else:
            h_score = math.log2(max(1.0, raw_score)) * wl
        hybrid_list.append((word, h_score))
    g = sorted(hybrid_list, key=lambda x: x[1], reverse=True)[:pick]
    #g = filter_top_k_by_entity(g, dbpedia_types_dict, quiz, NoAns)
    if len(g) == 0:
        if is_step2 and 'step1_backup' in globals():
            ans, sz, ans_type[loop] = step1_backup
            print(f"\n[Step2 Empty Fallback] Reverting to Step1: {ans}")
        else:
            ans = "Unknown"
            ans_type[loop] = "Unknown"
        print("Answer_ja:未知")
        print("Answer_en:Unknown")
        if mode == "3":
            trut=""
            ans="Unknown"
            with open('./testcase/ans'+str(loop+1)+'.txt') as f:
                for line in f:
                    trut=trut+line
            if str(trut).lower()==str(ans).lower():
                ok+=1
                print("State:AC")
            else:
                AC_ex.append(str(trut))
                WA_ex.append(str(ans))
                WA.append(loop+1)
                ng+=1
                print("State:WA")
                print("Truth:"+str(trut))
                #reinforce_learning(quiz, str(trut))
        return 0,"end"
    x_all, y_all = zip(*g)
    if str(x_all[0]) in include and mode != "5" and not is_step2:
        return -1,str(x_all[0])
    print("\n")
    #print("BoW_Top5:",end="")
    #print(g[:5])
    
    # ==== 変更点: Wikipediaデータ取得を先に実行し、Cross-encoder用テキストを準備 ====
    candidate_texts = []
    valid_candidates = []
    
    for cxt in range(len(x_all)):
        word = str(x_all[cxt])
        wiki_text = get_wikipedia_intro(word)
            
        if wiki_text is None:
            wiki_text = ""
            
        candidate_texts.append(wiki_text)
        valid_candidates.append(word)
        
    # ==== 変更点: Cross-encoderによる精密評価 ====
    # 質問文と、Wikipediaテキスト（空なら単語自体）をペアにして推論
    # （※テキストが長すぎるとメモリ・処理を食うため、先頭1000文字程度に制限）
    pairs = []
    for i in range(len(valid_candidates)):
        text_for_cross = candidate_texts[i][:1000] if candidate_texts[i] else valid_candidates[i]
        pairs.append([quiz, text_for_cross])
        
    cross_scores = model.predict(pairs)
    
    cross_rank = dict()
    for i in range(len(valid_candidates)):
        cross_rank[valid_candidates[i]] = float(cross_scores[i])
        
    tokenized_corpus = [preprocess_text(doc) for doc in candidate_texts]
    tokenized_query = preprocess_text(quiz)
    try:
        bm25 = BM25Okapi(tokenized_corpus)
        bm25_scores = bm25.get_scores(tokenized_query)
    except ZeroDivisionError:
        bm25_scores = [0.0] * len(candidate_texts)
    except Exception:
        bm25_scores = [0.0] * len(candidate_texts)
        
    jaccard_rank = dict()
    order_rank = dict()
    bm25_rank = dict()
        
    for i in range(len(x_all)):
        word = valid_candidates[i]
        text = candidate_texts[i]
            
        cok = calculate_jaccard(str(quiz), str(text))
        jaccard_rank[word] = cok
            
        bok = calculate_order_score(str(quiz), str(text))
        order_rank[word] = bok
        bm25_rank[word] = bm25_scores[i]
            
    rt = sorted(jaccard_rank.items(), key=lambda x: x[1], reverse=True)[:pick]
    rt2 = sorted(order_rank.items(), key=lambda x: x[1], reverse=True)[:pick]
    rt3 = sorted(bm25_rank.items(), key=lambda x: x[1], reverse=True)[:pick]
    
    # ==== 変更点: Cross_Top5 を用意 ====
    rt4 = sorted(cross_rank.items(), key=lambda x: x[1], reverse=True)[:pick]    

    # ループで整形して表示
    metrics = [
    ("BoW_Top5", g),
    ("Jaccard_Top5", rt),
    ("Order_Top5", rt2),
    ("BM25_Top5", rt3),
    ("Cross_Top5", rt4) # ラベル変更
    ]
    for label, data in metrics:
        formatted_items = [f"('{name}', {score:.4g})" for name, score in data[:5]]
        print(f"{label}:[{', '.join(formatted_items)}]")
    print("\n")

    if mode == "5" and truth_word is not None:
        cand_words = list(x_all)
        
        # 答えの文字列から記号を消して小文字にした「比較用文字列」を作る
        clean_truth = re.sub(r'[^A-Za-z0-9]', '', truth_word).lower()
        if not clean_truth:
            return 2, "invalid_truth"
            
        cand_ids = [get_train_id_robust(w) for w in cand_words]
        
        bow_scores = list(y_all)
        jac_scores = [jaccard_rank.get(w, 0.0) for w in cand_words]
        ord_scores = [order_rank.get(w, 0.0) for w in cand_words]
        bm25_scores = [bm25_rank.get(w, 0.0) for w in cand_words]
        cross_scores = [cross_rank.get(w, 0.0) for w in cand_words]
        
        def minmax(lst):
            if not lst: return []
            mi, ma = min(lst), max(lst)
            if ma == mi: return [0.0] * len(lst)
            return [(v - mi) / (ma - mi) for v in lst]
            
        n_bow = minmax(bow_scores)
        n_jac = minmax(jac_scores)
        n_ord = minmax(ord_scores)
        n_bm25 = minmax(bm25_scores)
        n_cross = minmax(cross_scores)
        
        # 1問終わるごとにファイルを開いて追記
        with open("stacking_training_data.csv", "a", encoding="utf-8") as f:
            for i in range(len(cand_words)):
                c_id = cand_ids[i]
                c_word = cand_words[i]
                if c_id == -1: continue 
                
                # ==== 変更点: IDではなく「文字列の包含関係」で正解(1)かハズレ(0)かを判定 ====
                clean_cand = re.sub(r'[^A-Za-z0-9]', '', c_word).lower()
                
                is_correct = 0
                if clean_truth in clean_cand or clean_cand in clean_truth:
                    is_correct = 1
                # ====================================================================

                # IDの代わりに is_correct (0 or 1) を書き込む
                f.write(f"{is_correct},{c_id},{n_bow[i]:.5f},{n_jac[i]:.5f},{n_ord[i]:.5f},{n_bm25[i]:.5f},{n_cross[i]:.5f}\n")
        
        print(f"[{loop}] Saved features for Truth: {truth_word}")
        return 0, "end"
    
    take=dict()
    for fg in range(len(x_all)):
        target_word = str(x_all[fg])
        if target_word in train:
            target_id = train[target_word]
        else:
            target_id = -1 
            
        ht = 1.0
        wqa = get_weight_fast(target_word, str(hint))
        
        if target_id != -1:
            if wqa != 0:
                ht = float(pow(2, maxhit-1))
                # uniq配列の参照も正しいIDで！
                if target_id in uniq:
                    ht *= uniq[target_id]
            else:
                if target_id in uniq:
                    ht = uniq[target_id]
        ctt=-1
        for xyy in quiz2:
            if str(xyy) in NoAns:
                if NoAns[str(xyy)] > TABOO and str(xyy).lower() not in ("water", "1"):
                    continue
            else:
                continue
            tmpz=str(x_all[fg])+","+str(xyy)
            ctt+=1
            wqi = get_weight_fast(str(x_all[fg]), str(xyy))
            if wqi==0:
                ht/=1.2
            if wqi!=0:
                wt=1.0
                if ctt < 5:
                    wt=3.0
                ht*=wt*wqi
                hr=True
                if str(xyy) in NoAns:
                    if NoAns[str(xyy)] > TABOO:
                        if str(xyy).lower() != "water" and str(xyy).lower() != "1":
                            ht/=(wt*wqi)
                            hr=False                
                    if NoAns[str(xyy)] <= TABOO and is_english_word(str(xyy)) == 1 and str(xyy).capitalize()==str(xyy):
                        ht*=3.0
                if hr==True and (str(xyy) in NoAns):
                    if (NoAns[str(xyy)] <= TABOO) or (str(xyy).lower()=="water") or (str(xyy).lower()=="1"):
                        if str(x_all[fg]) in take:
                            take[str(x_all[fg])]+=1.0
                        else:
                            take[str(x_all[fg])]=1.0
                if (str(x_all[fg]) in NoAns) and (str(xyy) in NoAns):
                    if NoAns[str(xyy)] <= TABOO or str(xyy).lower()=="water" or str(xyy).lower()=="1":
                        print(str(tmpz)+",score="+str(ht)+",NoAns1="+str(NoAns[str(x_all[fg])])+",NoAns2="+str(NoAns[str(xyy)]))
                elif str(xyy) in NoAns:
                    if NoAns[str(xyy)] <= TABOO or str(xyy).lower()=="water" or str(xyy).lower()=="1":
                        print(str(tmpz)+",score="+str(ht)+",NoAns2="+str(NoAns[str(xyy)]))
                elif str(x_all[fg]) in NoAns:
                    print(str(tmpz)+",score="+str(ht)+",NoAns1="+str(NoAns[str(x_all[fg])]))
                else:
                    print(str(tmpz)+",score="+str(ht))
    ans_ja=""
    divd=0.0
    sz=0.0
    for kd in range(len(quiz2)):
        if str(quiz2[kd]) in NoAns:
            if NoAns[str(quiz2[kd])] <= TABOO:
                divd+=1.0
            elif str(quiz2[kd]).lower()=="water" or str(quiz2[kd]).lower()=="1":
                divd+=1.0
        else:
            if str(quiz2[kd]) not in train:
                divd+=1.0
    if divd < 0.1:
        divd=1.0
    conf=dict()
    for kj in range(len(x_all)):
        if str(x_all[kj]) in take:
            conf[str(x_all[kj])]=wilson_lower(take[str(x_all[kj])], divd, z=1.0)
        else:
            conf[str(x_all[kj])]=0.0
    maxconf=0.0
    for kn in range(len(x_all)):
        maxconf=max(maxconf,conf[str(x_all[kn])])
    alp=dict()
    RRF_A=[]
    for ij in range(len(x_all)):
        alp[str(x_all[ij])]=y_all[ij]
    if calc_flag==0:
        nn = MinimalStackingNN("nn_weights.txt")
        if maxconf < 0.3:
            weights_to_use = [1.0, 1.0, 1.0, 1.0, 1.0] # Flat
            rrf_state = "Flat"
        else:
            weights_to_use = [10.0, 0.1, 0.1, 0.1, 0.1] # BoW=10.0
            rrf_state = "BoW"
            
        final_results = apply_rrf([g, rt, rt2, rt3, rt4], weights=weights_to_use, k=60)
        def minmax(lst):
            if not lst: return []
            mi, ma = min(lst), max(lst)
            if ma == mi: return [0.0] * len(lst)
            return [(v - mi) / (ma - mi) for v in lst]

        cand_words = list(x_all)
        n_bow = minmax(list(y_all))
        n_jac = minmax([jaccard_rank.get(w, 0.0) for w in cand_words])
        n_ord = minmax([order_rank.get(w, 0.0) for w in cand_words])
        n_bm25 = minmax([bm25_rank.get(w, 0.0) for w in cand_words])
        n_cross = minmax([cross_rank.get(w, 0.0) for w in cand_words])

        nn_results = []
        for i, w in enumerate(cand_words):
            score = nn.predict([n_bow[i], n_jac[i], n_ord[i], n_bm25[i], n_cross[i]])
            nn_results.append((w, float(score)))            
        nn_results.sort(key=lambda x: x[1], reverse=True)
        print("\nFinal RRF Ranking:")
        for rank, (word, score) in enumerate(final_results[:5], 1): 
            print(f"{rank}. {word} (Score: {score:.5f})")
            if len(RRF_A) <= 4 and (mode =="2" or mode == "5"):
                RRF_A.append(str(word))
        print("\nFinal NN Ranking:")
        for rank, (word, score) in enumerate(nn_results[:5], 1):
            print(f"{rank}. {word} (NN Score: {score:.5f})")
            if len(RRF_A) <= 4 and (mode =="1" or mode == "3" or mode == "4"):
                RRF_A.append(str(word))
        if mode in ["2", "5"]:
            if final_results:
                ans = final_results[0][0]
                ans_type[loop] = f"RRF({rrf_state})"
            else:
                ans = "Unknown"
                ans_type[loop] = "Unknown"
        else:
            if nn_results:
                top_nn_word, top_nn_score = nn_results[0]
                if top_nn_score >= 0.5:
                    ans = top_nn_word
                    ans_type[loop] = f"StackingNN({rrf_state})"
                else:
                    ans = nn_results[0][0]
                    ans_type[loop] = "Greedy"
            else:
                ans = "Unknown"
                ans_type[loop] = "Unknown"
        if y_all[0] < 0.2:
            ans = "Unknown"
            ans_type[loop] = "Unknown"
    else:
        ans_type[loop]="Calc=10.0"
    if str(ans) in take:
        sz = wilson_lower(take[str(ans)], divd, z=1.0)
    else:
        sz = 0.0
    if calc_flag > 0:
        sz = 1.0

    if sz < 0.05 and not is_step2 and mode in ["1", "2", "3", "4"] and len(x_all) > 0:
        step1_backup = (ans, sz, ans_type.get(loop, "Unknown"))
        
        top1_cand = str(x_all[0])
        unrelated_words = [
            str(word)
            for word in quiz2
            if get_weight_fast(top1_cand, str(word), raw=True) == 0
        ]
        step2_words = list(dict.fromkeys([top1_cand] + unrelated_words))
        step2_query = "@STEP2@:" + " ".join(step2_words)
        
        print(f"\n[1st Step Ans: {ans} (Confidence:{sz:.3f} < F)] -> Triggering 2-step search!")
        print(f"[Step2 Query] {' '.join(step2_words)}")
        return -2, step2_query

    if is_step2 and 'step1_backup' in globals():
        s1_ans, s1_sz, s1_type = step1_backup
        if sz <= s1_sz or ans == "Unknown":
            print(f"\n[Step2 Fallback] Step2({ans}, sz={sz:.3f}) <= Step1({s1_ans}, sz={s1_sz:.3f}). Reverting to Step1!")
            ans = s1_ans
            sz = s1_sz
            ans_type[loop] = s1_type
        else:
            ans_type[loop] = "Step2_" + str(ans_type.get(loop, ""))
    try:
        translated = GoogleTranslator(source='en', target='ja').translate(str(ans))
        if translated is not None:
            ans_ja = translated
        else:
            ans_ja = str(ans)
    except Exception:
        ans_ja = str(ans)
    print("\n")    
    print("Answer_ja:"+ans_ja)    
    print("Answer_en:"+str(ans))
    if mode == "3":
        truth=""
        with open('./testcase/ans'+str(loop+1)+'.txt') as f:
            for line in f:
                truth=truth+line
        if str(truth).lower()==str(ans).lower():
            ok+=1
            print("State:AC")
        else:
            AC_ex.append(str(truth))
            WA_ex.append(str(ans))
            WA.append(loop+1)
            ng+=1
            print("State:WA")
            print("Truth:"+str(truth))
            #reinforce_learning(quiz, str(truth))
    print("Confidence:"+'{:.3f}'.format(sz))
    if sz < 0.3:
        print("Eval:F") 
    else:
        if sz < 0.45:
            print("Eval:C")
        else:
            if sz < 0.6:
                print("Eval:A")
            else:
                print("Eval:S")                
    print("Words:"+str(counter))
    mem = psutil.virtual_memory()
    total_gb = mem.total / (1024**3)
    print("Mem:"+str(mem.percent)+"%"+"/"+str(round(total_gb,2))+"GB")
    print("Docs:"+str(len(meta)))
    print("Params:"+str(len(w_data)+len(delta_weights)))
    query1=quiz.split()
    query2=""
    zz=len(x_all)
    if len(x_all) > 5:
        zz=5
    for mk in range(zz):
        query2+=str(x_all[mk])+" " 
    try:
        results = googlesearch.search(query2, num_results=5)
        for url in results:
            if "wikipedia" in url:
                s_en=str(get_ansi(url))
                s_ja = GoogleTranslator(source='en', target='ja').translate(str(get_ansi(url)))
                print("GoogleAnswer_ja:"+str(s_ja))
                print("GoogleAnswer_en:"+str(s_en))
                break
    except Exception:
        pass
    if mode == "2":
        if len(RRF_A) != 5:
            return 0, "end"
        yy_all = []
        for ij in range(len(RRF_A)):
            yy_all.append(alp.get(str(RRF_A[ij]), 0.0001))
        y_log = [-y for y in yy_all[:5]]
        colors = ['green'] + ['red'] * (len(RRF_A[:5]) - 1)
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.set_facecolor('#E6F0F9')
        fig.patch.set_facecolor('#E6F0F9')
        y_pos = list(range(len(RRF_A[:5])))
        for i, y in enumerate(y_pos):
            ax.barh(y, width=abs(min(y_log)) * 1.15, left=min(y_log) * 1.15, height=0.82, color='#DDEAF6', edgecolor='#C8D7E6', linewidth=1, zorder=0)
        ax.barh(y_pos, y_log, color=colors, height=0.35, zorder=2)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(RRF_A[:5], fontweight='bold')
        ax.invert_yaxis()
        ax.yaxis.tick_right()
        ax.tick_params(axis='y', length=0)
        ax.axvline(0, color='black', linewidth=1.2, zorder=3)
        ax.get_xaxis().set_visible(False)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_xlim(min(y_log) * 1.25, 0.5)
        for label in ax.get_yticklabels():
            if label.get_text() == str(RRF_A[0]):
                label.set_fontsize(24)
            else:
                label.set_fontsize(16)

        plt.tight_layout()
        plt.show()
    
    if mode=="4":
        x_all_list.clear()
        limit = min(5, len(RRF_A))
        for ik in range(limit):
            x_all_list.append(str(RRF_A[ik]))
        random.shuffle(x_all_list)
            
    return 0,"end"

if mode=="2":
    o=True
    add=""
    q=""
    while True:
        a,b=quiz_solve(0,o,add,q)
        if a==0:
            break
        else:
            print("ReThinking...")
            o=False
            add+=" "+str(b)

elif mode=="3":

    for l in range(PROBLEM):
        print("------------------------------------------------------------------")
        print(str("Problem:")+str(l+1)+"/"+str(PROBLEM))
        o=True
        add=""
        q=""
        while True:
            a,b=quiz_solve(l,o,add,q)
            if a==0:
                break
            else:
                print("ReThinking...")
                o=False
                add+=" "+str(b)
elif mode=="1":
    o=True
    add=""
    qz=""
    while True:
        q=""
        if o==True:
            print("------------------------------------------------------------------")
            print("Input_Quiz:")
            while True:
                q2 = input()
                if "@@@" in q2:
                    q2 = q2.replace("@@@", "")
                    q+=q2+" "
                    break
                q+=q2+" "        
        q = q.replace("@@@", "")
        if o == False:
            q=qz
        qz=q
        if add=="":
            start_time = time.time()
        a,b=quiz_solve(0,o,add,q)
        if a!=0:
            print("ReThinking...")
            o=False
            add+=" "+str(b)
        else:
            o=True
            add=""
            end_time = time.time()
            elapsed_time = end_time - start_time
            print(f"CalcTime: {elapsed_time:.0f} sec")
            
elif mode=="4":
    o=True
    add=""
    nxt=""
    roo=random.randint(0, PROBLEM-1)
    with open('./testcase/quiz'+str(roo+1)+'.txt') as f:
        for line in f:
            nxt=nxt+line
    q0=""
    for k in range(len(nxt)):   
        if is_sp(nxt[k]) > 0:
            q0+=" "+nxt[k]+" "
        else:
            q0+=nxt[k]
    cnt2=0
    while True:
        if o==True:
            print("------------------------------------------------------------------")
            q=""
            print("Input_Quiz:")
            if cnt2 > 0 and len(x_all_list) > 0:
                for ik in range(len(x_all_list)):
                    wiki_text = get_wikipedia_intro(str(x_all_list[ik]))
                    if wiki_text is None:
                        wiki_text = ""
                    else:
                        sentences = sent_tokenize(wiki_text)
                        wiki_text = " ".join(sentences[:2])
                        q=wiki_text
                        print("Theme:"+str(x_all_list[ik]))
                        break
            else:
                q=q0
                cnt2=1
            print(q)
        a,b=quiz_solve(0,o,add,q)
        if a!=0:
            print("ReThinking...")
            o=False
            add+=" "+str(b)
        else:
            o=True
            add=""

elif mode == "5":
    print("------------------------------------------------------------------")
    print("Starting Mode 5: Extracting features from valid_qas.txt")
    
    qas = []
    try:
        with open("valid_qas.txt", "r", encoding="utf-8") as f:
            for line in f:
                parts = line.rstrip('\n').split('\t')
                if len(parts) == 2:
                    qas.append((parts[0], parts[1]))
    except FileNotFoundError:
        print("Error: valid_qas.txt not found.")
        sys.exit(1)
        
    start_idx = 0
    if os.path.exists("resume_index.txt"):
        with open("resume_index.txt", "r", encoding="utf-8") as f:
            content = f.read().strip()
            if content.isdigit():
                start_idx = int(content)
                
    print(f"Total questions: {len(qas)}. Starting from index: {start_idx}")
    if start_idx == 0 and not os.path.exists("stacking_training_data.csv"):
        with open("stacking_training_data.csv", "w", encoding="utf-8") as f:
            f.write("is_correct,candidate_id,bow_norm,jaccard_norm,order_norm,bm25_norm,cross_norm\n")

    for idx in range(start_idx, len(qas)):
        q_text, ans_text = qas[idx]
        print(f"\n--- Processing [{idx}/{len(qas)}] ---")
        a, b = quiz_solve(idx, True, "", q_text, truth_word=ans_text)
        with open("resume_index.txt", "w", encoding="utf-8") as f:
            f.write(str(idx + 1))
            
    print("Mode 5 Completed.")


if mode=="3":
    print("------------------------------------------------------------------")
    #with open('NoAns2.txt', 'w', encoding='utf-8') as f:
    #for wd, cou in NoAns.items():
        #f.write(f"{wd}@{cou}\n")
    print(str("AC=")+str(ok)+",WA="+str(ng))
    if len(WA)!=0:
        print("WA_Problem:",end="")
        for i in range(len(WA)-1):
            print(str(WA[i])+",",end="")
        print(str(WA[len(WA)-1]))
        for i in range(len(WA)):
            print("Truth:"+str(AC_ex[i])+",WA:"+str(WA_ex[i])+",AnsType:"+str(ans_type[WA[i]-1]))

if mode == "3":
    for il in range(PROBLEM):
        if str(il + 1) in query_type_dict:
            print("Problem:" + str(il + 1) + "/" + str(PROBLEM) + ":" + query_type_dict[str(il + 1)])
