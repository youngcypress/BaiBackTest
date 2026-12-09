"""日线面板：sqlite 长表 → 日期×代码 宽表（复权价）。

路径全部由调用方传入，本模块零绝对路径、零数据源假设。
宽表按 (db, table, 三列名) 做模块级缓存，重复 load 不再读库。
"""
import sqlite3

import pandas as pd

# 模块级缓存：(db_path, table, code_col, date_col, value_col) -> 宽表
_CACHE: dict[tuple, pd.DataFrame] = {}


def _norm_date(d) -> str | None:
    """日期参数统一成 sqlite 里的 'YYYYMMDD' 字符串。"""
    if d is None:
        return None
    if hasattr(d, 'strftime'):
        return d.strftime('%Y%m%d')
    return str(d).replace('-', '')[:8]


class DailyPanel:
    """单表日线面板：load() 返回 index=日期(datetime)、columns=代码 的宽表。"""

    def __init__(self, db_path, table, code_col, date_col, value_col):
        self.db_path = db_path
        self.table = table
        self.code_col = code_col
        self.date_col = date_col
        self.value_col = value_col

    def _full(self) -> pd.DataFrame:
        """读整表 pivot 成宽表（float32 省内存），按 (db,table,cols) 缓存。"""
        key = (self.db_path, self.table, self.code_col, self.date_col, self.value_col)
        if key not in _CACHE:
            con = sqlite3.connect(f'file:{self.db_path}?mode=ro', uri=True)
            df = pd.read_sql(
                f'SELECT {self.code_col} AS c, {self.date_col} AS d, '
                f'{self.value_col} AS v FROM {self.table}', con)
            con.close()
            # 脏数据兜底：value 列可能混入错误字符串（如 CWSDService 报错行）
            df['v'] = pd.to_numeric(df['v'], errors='coerce')
            wide = (df.pivot(index='d', columns='c', values='v')
                    .sort_index().astype('float32'))
            wide.index = pd.to_datetime(wide.index, format='%Y%m%d')
            _CACHE[key] = wide
        return _CACHE[key]

    def load(self, codes=None, start=None, end=None) -> pd.DataFrame:
        """返回 date×code 宽表；codes/start/end 均可选，在缓存上内存过滤。"""
        wide = self._full()
        if codes is not None:
            want = set(codes)
            wide = wide[[c for c in wide.columns if c in want]]
        start, end = _norm_date(start), _norm_date(end)
        if start:
            wide = wide.loc[pd.Timestamp(start):]
        if end:
            wide = wide.loc[:pd.Timestamp(end)]
        return wide


def stock_daily(db_path) -> DailyPanel:
    """stock_adj_close: stockid / trade_date / value（后复权价）。"""
    return DailyPanel(db_path, 'stock_adj_close', 'stockid', 'trade_date', 'value')


def etf_daily(db_path) -> DailyPanel:
    """etf_volume: fundid / trade_date / adj_close。"""
    return DailyPanel(db_path, 'etf_volume', 'fundid', 'trade_date', 'adj_close')


def fund_nav_daily(db_path) -> DailyPanel:
    """fund_nav: fundid / trade_date / nav_adj（已确认的列名）。"""
    return DailyPanel(db_path, 'fund_nav', 'fundid', 'trade_date', 'nav_adj')
