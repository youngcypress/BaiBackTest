"""实盘模拟账本：目标权重 → 收盘价全额成交 → 盯市 → 落盘。

落盘结构（root 由调用方传入）：
  root/<strategy_id>/state.json    spec + 现金 + 持仓 qty + 目标权重
  root/<strategy_id>/ledger.parquet(date, code, qty, price, mv, cash, total)
"""
import json
import os

import pandas as pd

LEDGER_COLS = ['date', 'code', 'qty', 'price', 'mv', 'cash', 'total']


class PaperBook:
    def __init__(self, root, strategy_id, state: dict, ledger: pd.DataFrame):
        self.root = root
        self.strategy_id = strategy_id
        self.state = state
        self.ledger = ledger
        self._target: dict[str, float] = {}

    # ---------- 路径 ----------
    @property
    def _dir(self) -> str:
        return os.path.join(self.root, self.strategy_id)

    @property
    def _state_path(self) -> str:
        return os.path.join(self._dir, 'state.json')

    @property
    def _ledger_path(self) -> str:
        return os.path.join(self._dir, 'ledger.parquet')

    def _save(self) -> None:
        with open(self._state_path, 'w', encoding='utf-8') as f:
            json.dump(self.state, f, ensure_ascii=False, indent=2)

    def _save_ledger(self) -> None:
        self.ledger.to_parquet(self._ledger_path, index=False)

    # ---------- 构造 ----------
    @classmethod
    def create(cls, root, strategy_id, spec: dict,
               initial_cash: float = 1_000_000.0) -> 'PaperBook':
        os.makedirs(os.path.join(root, strategy_id), exist_ok=True)
        state = {'strategy_id': strategy_id, 'spec': dict(spec),
                 'initial_cash': float(initial_cash),
                 'cash': float(initial_cash), 'positions': {}}
        book = cls(root, strategy_id, state,
                   pd.DataFrame(columns=LEDGER_COLS))
        book._save()
        book._save_ledger()
        return book

    @classmethod
    def open(cls, root, strategy_id) -> 'PaperBook':
        with open(os.path.join(root, strategy_id, 'state.json'),
                  encoding='utf-8') as f:
            state = json.load(f)
        path = os.path.join(root, strategy_id, 'ledger.parquet')
        ledger = pd.read_parquet(path) if os.path.exists(path) else \
            pd.DataFrame(columns=LEDGER_COLS)
        book = cls(root, strategy_id, state, ledger)
        book._target = state.get('target_weights', {})
        return book

    # ---------- 交易 ----------
    def set_target(self, date, weights: dict[str, float]) -> None:
        """记录目标权重（和为 1，由策略侧保证）。"""
        self._target = dict(weights)
        self.state['target_date'] = str(date)
        self.state['target_weights'] = self._target
        self._save()

    def rebalance(self, date, prices: dict[str, float]) -> list[dict]:
        """按目标权重以收盘价成交（整股向下取整），返回订单并落盘。

        卖出先执行并即时扣费；买入费用从卖出后现金里出，
        现金不足时买入等比缩量，保证现金不为负（双边费用均出自现金）。
        """
        pos = self.state['positions']
        cash = float(self.state['cash'])
        f = float(self.state.get('spec', {}).get('cost_bps', 0.0)) / 1e4
        total = cash + sum(pos[c] * prices[c] for c in pos)
        budget = total / (1 + f)

        codes = set(self._target) | set(pos)
        orders = []
        for c in sorted(codes):
            want = int(budget * self._target.get(c, 0.0) / prices[c])  # 整股
            delta = want - pos.get(c, 0)
            if delta:
                orders.append({'code': c, 'side': 'sell' if delta < 0 else 'buy',
                               'qty': abs(delta), 'price': float(prices[c]),
                               'amount': abs(delta) * float(prices[c])})
        orders.sort(key=lambda o: 0 if o['side'] == 'sell' else 1)

        buys = []
        for o in orders:
            if o['side'] == 'sell':
                cash += o['amount'] * (1 - f)
                pos[o['code']] = pos.get(o['code'], 0) - o['qty']
            else:
                buys.append(o)
        # 买入含费总额超出卖出后现金 → 等比缩量（全仓换股的典型场景）
        buy_sum = sum(o['amount'] for o in buys)
        if buys and buy_sum * (1 + f) > cash:
            scale = cash / (buy_sum * (1 + f))
            for o in buys:
                o['qty'] = int(o['qty'] * scale)
                o['amount'] = o['qty'] * o['price']
        for o in buys:
            if not o['qty']:
                continue
            cash -= o['amount'] * (1 + f)
            pos[o['code']] = pos.get(o['code'], 0) + o['qty']
        orders = [o for o in orders if o['qty']]
        self.state['positions'] = {c: q for c, q in pos.items() if q}
        self.state['cash'] = cash
        self._append_ledger(date, prices)
        self._save()
        return orders

    def mark(self, date, prices: dict[str, float]) -> float:
        """盯市：按现价重估持仓，追加一行账本，返回当日总资产。"""
        self._append_ledger(date, prices)
        self._save()
        return float(self.state['cash']) + sum(
            self.state['positions'][c] * prices[c]
            for c in self.state['positions'])

    # ---------- 汇报 ----------
    def _append_ledger(self, date, prices) -> None:
        pos = self.state['positions']
        cash = float(self.state['cash'])
        total = cash + sum(pos[c] * prices[c] for c in pos)
        rows = [{'date': pd.Timestamp(date), 'code': c, 'qty': pos[c],
                 'price': float(prices[c]), 'mv': pos[c] * float(prices[c]),
                 'cash': cash, 'total': total} for c in sorted(pos)]
        if not rows:
            rows = [{'date': pd.Timestamp(date), 'code': None, 'qty': 0,
                     'price': 0.0, 'mv': 0.0, 'cash': cash, 'total': total}]
        new = pd.DataFrame(rows, columns=LEDGER_COLS)
        self.ledger = (pd.concat([self.ledger, new], ignore_index=True)
                       if len(self.ledger) else new)
        self._save_ledger()

    def report(self) -> dict:
        led = self.ledger
        if len(led):
            nav = led.groupby('date', sort=True)['total'].last()
            nav.index = pd.to_datetime(nav.index)
            total_value = float(nav.iloc[-1])
        else:
            nav = pd.Series(dtype=float)
            total_value = float(self.state['cash'])
        init = float(self.state['initial_cash'])
        return {'nav_series': nav,
                'positions': dict(self.state['positions']),
                'cash': float(self.state['cash']),
                'total_value': total_value,
                'ret_since_inception': total_value / init - 1}
