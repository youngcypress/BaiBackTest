#!/usr/bin/env python3
"""lit_search — 免费文献检索（论文 / 研报 / 公众号），供挖掘循环 Propose 前置假设调研。

纯标准库、零第三方依赖。三个免费公开源 + 一个文章直读：

  papers   arXiv API + OpenAlex（英文论文，题录+摘要）
  reports  东财研报接口（元数据+详情页/PDF 链接；关键词在本地对标题过滤）
  wechat   微信公众号搜索（需本机 wechat-toolkit 的 search_wechat.js，走搜狗）
  read     直读任意文章 URL（公众号 mp.weixin.qq.com 实测可读）

用法:
  python lit_search.py papers "limit up momentum" -n 5
  python lit_search.py reports "红利 动量" -n 5 --qtype 2 --days 180
  python lit_search.py reports --stock 600519 -n 5          # 按个股查研报
  python lit_search.py wechat "量化因子" -n 3               # 需要 wechat-toolkit
  python lit_search.py read "https://mp.weixin.qq.com/s/..."

输出默认人类可读，--json 输出机器可读（喂给 agent 的 concise_knowledge）。
"""

import argparse
import glob
import html
import json
import os
import re
import subprocess
import sys
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import date, timedelta

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/120.0 Safari/537.36")


def http_get(url, timeout=20):
    req = urllib.request.Request(url, headers={"User-Agent": UA,
                                               "Accept-Language": "zh-CN,zh;q=0.9"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        charset = r.headers.get_content_charset() or "utf-8"
        return r.read().decode(charset, errors="replace")


# ---------- 论文 ----------

_STOP = {"up", "of", "the", "a", "an", "in", "on", "for", "and", "to",
         "with", "by", "is", "are"}


def fetch_arxiv(query, n, restrict_cat=True):
    # 逐词 AND（去停用词）；0 命中时逐个丢尾词放宽，直到有结果或只剩 1 词。
    # 默认限定 q-fin 类别，防止 momentum/limit 命中天体物理等同词异义论文。
    tokens = [t for t in query.split() if t.casefold() not in _STOP] or query.split()
    ns = {"a": "http://www.w3.org/2005/Atom"}
    out = []
    while tokens:
        expr = " AND ".join(f'all:"{t}"' for t in tokens)
        if restrict_cat:
            expr = f"({expr}) AND cat:q-fin.*"
        q = urllib.parse.urlencode({"search_query": expr, "start": 0,
                                    "max_results": n})
        xml = http_get(f"https://export.arxiv.org/api/query?{q}")
        for e in ET.fromstring(xml).findall("a:entry", ns):
            out.append({
                "source": "arxiv",
                "title": re.sub(r"\s+", " ", e.findtext("a:title", "", ns)).strip(),
                "date": (e.findtext("a:published", "", ns) or "")[:10],
                "url": (e.findtext("a:id", "", ns) or "").strip(),
                "abstract": re.sub(r"\s+", " ",
                                   e.findtext("a:summary", "", ns)).strip()[:400],
            })
        if out or len(tokens) == 1:
            break
        tokens = tokens[:-1]
    return out


def fetch_openalex(query, n):
    q = urllib.parse.urlencode({"search": query, "per-page": n})
    data = json.loads(http_get(f"https://api.openalex.org/works?{q}"))
    out = []
    for w in data.get("results", []):
        loc = w.get("primary_location") or {}
        src = ((loc.get("source") or {}).get("display_name")) or ""
        authors = [a["author"]["display_name"]
                   for a in (w.get("authorships") or [])[:3]]
        out.append({
            "source": "openalex",
            "title": w.get("title") or "",
            "date": str(w.get("publication_year") or ""),
            "url": w.get("doi") or w.get("id") or "",
            "venue": src,
            "authors": authors,
            "abstract": "",  # OpenAlex inverted index 还原成本高，题录够用
        })
    return out


def cmd_papers(args):
    items, seen = [], set()
    jobs = (("arxiv", lambda: fetch_arxiv(args.query, args.n,
                                          restrict_cat=not args.allcat)),
            ("openalex", lambda: fetch_openalex(args.query, args.n)))
    for name, fn in jobs:
        try:
            for it in fn():
                key = it["title"].lower()
                if key not in seen:
                    seen.add(key)
                    items.append(it)
        except Exception as e:
            print(f"[warn] {name}: {e}", file=sys.stderr)
    return items[: args.n]


# ---------- 研报（东财） ----------

def fetch_report_page(qtype, page, begin, end, stock=""):
    params = {"cb": "cb", "pageSize": 100, "pageNo": page, "qType": qtype,
              "beginTime": begin, "endTime": end, "code": stock or "*",
              "orgCode": "", "rating": "", "ratingChange": "", "industry": "",
              "industryCode": "*", "fields": "", "rcode": "", "p": page,
              "pageNum": page}
    raw = http_get("http://reportapi.eastmoney.com/report/list?" +
                   urllib.parse.urlencode(params))
    body = raw[raw.find("(") + 1: raw.rfind(")")]  # 剥 JSONP
    return json.loads(body)


def cmd_reports(args):
    begin = (date.today() - timedelta(days=args.days)).isoformat()
    end = date.today().isoformat()
    qtype = 0 if args.stock else args.qtype  # 个股研报才认 code 过滤
    tokens = [t for t in args.query.split() if t]
    if tokens:
        tokens_l = [t.casefold() for t in tokens]
    matches, page, scanned = [], 1, 0
    while page <= args.pages and len(matches) < args.n:
        try:
            data = fetch_report_page(qtype, page, begin, end, args.stock)
        except Exception as e:
            print(f"[warn] page {page}: {e}", file=sys.stderr)
            break
        rows = data.get("data") or []
        if not rows:
            break
        scanned += len(rows)
        for r in rows:
            title = r.get("title") or ""
            if tokens:  # 本地标题过滤：任一 token 命中即收
                if not any(t in title.casefold() for t in tokens_l):
                    continue
            matches.append({
                "source": "eastmoney",
                "title": title,
                "date": (r.get("publishDate") or "")[:10],
                "org": r.get("orgSName") or "",
                "stock": (r.get("stockName") or "") + " " + (r.get("stockCode") or ""),
                "url": f"https://data.eastmoney.com/report/info/{r.get('infoCode')}.html",
                "pdf": f"https://pdf.dfcfw.com/pdf/H3_{r.get('infoCode')}_1.pdf",
            })
        page += 1
    if tokens:
        print(f"[info] 扫描 {scanned} 篇（近 {args.days} 天, qType={qtype}），"
              f"标题命中 {len(matches)} 篇", file=sys.stderr)
    return matches[: args.n]


# ---------- 公众号 ----------

def find_wechat_script():
    p = os.environ.get("WECHAT_SEARCH_JS", "")
    if p and os.path.exists(p):
        return p
    cands = glob.glob(os.path.expanduser(
        "~/.claude/skills/wechat-toolkit/scripts/search/search_wechat.js"))
    return cands[0] if cands else ""


def cmd_wechat(args):
    script = find_wechat_script()
    if not script:
        sys.exit("[error] 未找到 search_wechat.js：设置环境变量 WECHAT_SEARCH_JS 指向它"
                 "（wechat-toolkit skill 的 scripts/search/search_wechat.js）")
    cmd = ["node", script, args.query, "-n", str(args.n)]
    if args.full:
        cmd.append("-c")  # 抓正文
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                          errors="replace", timeout=120)
    if proc.returncode != 0:
        sys.exit(f"[error] search_wechat.js 失败: {proc.stderr.strip()[:500]}")
    data = json.loads(proc.stdout)
    if not data.get("articles"):
        print("[warn] 0 结果——搜狗微信常限流/换反爬，改用 `read <文章URL>`"
              "（直读公众号基本不拦），或稍后重试", file=sys.stderr)
    out = []
    for a in data.get("articles", []):
        item = {"source": "wechat",
                "title": a.get("title") or "",
                "date": a.get("publish_time") or a.get("date") or "",
                "account": a.get("account") or a.get("source") or "",
                "url": a.get("realUrl") or a.get("url") or "",
                "abstract": (a.get("summary") or a.get("abstract") or "")[:300]}
        if a.get("content"):
            item["content"] = a["content"][:3000]
        out.append(item)
    return out


# ---------- 直读文章 ----------

def strip_html(fragment):
    fragment = re.sub(r"<(script|style).*?</\1>", "", fragment, flags=re.S | re.I)
    fragment = re.sub(r"<br\s*/?>|</p>|</section>|</h[1-6]>|</div>", "\n",
                      fragment, flags=re.I)
    fragment = re.sub(r"<[^>]+>", "", fragment)
    text = html.unescape(fragment)
    text = re.sub(r"[ \t ]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n", text)
    return text.strip()


def cmd_read(args):
    raw = http_get(args.url, timeout=30)
    # 公众号正文容器优先，取不到再整页降级
    m = re.search(r'id="js_content"[^>]*>(.*?)(?:<script|<div class="function_mod)',
                  raw, re.S)
    text = strip_html(m.group(1)) if m else strip_html(raw)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"[ok] {len(text)} 字 → {args.out}")
    else:
        print(text)


# ---------- 汇总 ----------

def main():
    ap = argparse.ArgumentParser(description="免费文献检索：论文/研报/公众号")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("papers", help="arXiv + OpenAlex 论文检索")
    p.add_argument("query")
    p.add_argument("-n", type=int, default=5)
    p.add_argument("--allcat", action="store_true",
                   help="不限定 q-fin 类别（默认限定，防同词异义）")
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_papers)

    p = sub.add_parser("reports", help="东财研报检索（关键词本地过滤标题）")
    p.add_argument("query", nargs="?", default="")
    p.add_argument("-n", type=int, default=5)
    p.add_argument("--qtype", type=int, default=2, choices=[0, 1, 2],
                   help="0=个股 1=行业 2=策略/宏观，默认2")
    p.add_argument("--days", type=int, default=180, help="回看天数，默认180")
    p.add_argument("--pages", type=int, default=5, help="最多扫描页数(每页100)")
    p.add_argument("--stock", default="", help="按个股代码精确查（如 600519）")
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_reports)

    p = sub.add_parser("wechat", help="公众号搜索（搜狗，需 wechat-toolkit）")
    p.add_argument("query")
    p.add_argument("-n", type=int, default=5)
    p.add_argument("--full", action="store_true", help="同时抓正文")
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_wechat)

    p = sub.add_parser("read", help="直读文章 URL（公众号实测可读）")
    p.add_argument("url")
    p.add_argument("-o", "--out", default="", help="写入文件而非 stdout")
    p.set_defaults(fn=cmd_read)

    args = ap.parse_args()
    if args.cmd == "read":
        args.fn(args)
        return
    items = args.fn(args)
    if getattr(args, "json", False):
        print(json.dumps(items, ensure_ascii=False, indent=2))
        return
    if not items:
        print("(无结果)")
        return
    for i, it in enumerate(items, 1):
        print(f"\n[{i}] {it.get('title','')}")
        meta = " / ".join(x for x in [it.get("date"), it.get("org"),
                                      it.get("venue"), it.get("account"),
                                      it.get("source")] if x)
        print(f"    {meta}")
        if it.get("url"):
            print(f"    {it['url']}")
        if it.get("abstract"):
            print(f"    {it['abstract'][:180]}")


if __name__ == "__main__":
    main()
