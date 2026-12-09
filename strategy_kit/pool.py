"""产品池：股票池 / 指数成分(PIT) / ETF 池 / 基金池。路径由调用方传入。"""
import sqlite3

import pandas as pd

# index_info.parquet 按路径缓存（2M 行，只读一次）
_INDEX_CACHE: dict[str, pd.DataFrame] = {}


def stock_pool(stock_info_csv) -> list[str]:
    """stock_info.csv 里全部 .SZ/.SH/.BJ 代码（去重、保序）。"""
    df = pd.read_csv(stock_info_csv, usecols=['stockid'], dtype=str)
    ids = df['stockid'].dropna().drop_duplicates()
    return [s for s in ids if s.endswith(('.SZ', '.SH', '.BJ'))]


def index_members(index_info_parquet, indexid, date) -> list[str]:
    """PIT 成分：repor_date<=date 的最新截面里的 stockid 列表。"""
    if index_info_parquet not in _INDEX_CACHE:
        _INDEX_CACHE[index_info_parquet] = pd.read_parquet(
            index_info_parquet, columns=['indexid', 'repor_date', 'stockid'])
    ii = _INDEX_CACHE[index_info_parquet]
    d = str(date).replace('-', '')[:8]
    sub = ii[(ii['indexid'].astype(str) == indexid)
             & (ii['repor_date'].astype(str) <= d)]
    if sub.empty:
        return []
    latest = sub['repor_date'].astype(str).max()
    return sub[sub['repor_date'].astype(str) == latest]['stockid'].unique().tolist()


def etf_pool(db_path) -> list[str]:
    """etf_volume 表 distinct fundid。"""
    con = sqlite3.connect(f'file:{db_path}?mode=ro', uri=True)
    ids = [r[0] for r in con.execute('SELECT DISTINCT fundid FROM etf_volume')]
    con.close()
    return ids


def fund_pool(fund_db_path, where: str = "投研一级分类='主动权益'") -> list[str]:
    """fund.db fund_info 按 where 过滤的 fund_id 列表。

    库中实际列名为 fund_type（对外文档写 投研一级分类），此处自动翻译。
    """
    where = where.replace('投研一级分类', 'fund_type')
    con = sqlite3.connect(f'file:{fund_db_path}?mode=ro', uri=True)
    ids = [r[0] for r in
           con.execute(f'SELECT fund_id FROM fund_info WHERE {where}')]
    con.close()
    return ids
